"""Calibrate gripper aperture thresholds for grasping objects (can, cup, bowl) on one arm.

Examples:
    python scripts/calibrate_gripper.py --arm right --object can  --repeats 5
    python scripts/calibrate_gripper.py --arm right --object cup  --repeats 5
    python scripts/calibrate_gripper.py --arm right --object bowl --repeats 5  # grasp by the rim
    python scripts/calibrate_gripper.py --arm left  --part can_slim --repeats 5

Each calibrated object is kept alongside previously calibrated objects in the arm's
YAML config: `empty|one` is placed below the thinnest object (e.g. bowl rim), and
boundaries between objects allow GripMonitor to report which object is held.
`--single` (enabled by default) skips the two-object case.
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime

from vla_can_grasp.config import OBJECT_TYPES, load_config, update_section
from vla_can_grasp.grip import MIN_SLIP_RATE, CalibrationError, calibration_samples, derive_part_calibration
from vla_can_grasp.hardware import RobotCell
from vla_can_grasp.loop import Teleop, Ticker, stdin_line

PROMPTS = {
    "empty": "Close the gripper on NOTHING: squeeze the leader fully shut.",
    "one": "Put ONE {part} in the gripper, close on it, squeeze the leader past it.",
    "two": "Put TWO {part} objects in the gripper, close on them, squeeze the leader past them.",
}
EMPTY_MAX_COMMAND = 0.5


def say(msg: str) -> None:
    sys.stdout.write("\r\033[K" + msg + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--arm", choices=["left", "right"], default="right")
    p.add_argument("--config", help="explicit YAML config path (overrides --arm)")
    p.add_argument("--object", dest="target_object", choices=list(OBJECT_TYPES),
                   help="target object preset: can, cup, or bowl (sets --part)")
    p.add_argument("--part", help="custom object type name (overrides --object; default: can)")
    p.add_argument("--empty", action="store_true", help="re-measure 'closed on nothing' too")
    p.add_argument("--single", action="store_true", default=True, help="skip two-object case (default: True)")
    p.add_argument("--with-two", action="store_true", help="also measure two objects at once")
    p.add_argument("--repeats", type=int, default=5, choices=range(1, 11), metavar="N")
    args = p.parse_args()

    args.part = args.part or args.target_object or "can"
    single = not args.with_two
    if not re.fullmatch(r"[a-z][a-z0-9_]*", args.part):
        sys.exit(f"--part {args.part!r}: use lower_snake_case")
    if not sys.stdin.isatty():
        sys.exit("Needs an interactive terminal.")

    cfg = load_config(args.config, arm=args.arm)
    old_empty, parts = calibration_samples(cfg.grip.calibration, legacy_name="can")
    old_empty = [r for r in old_empty if sum(r["command"]) / len(r["command"]) <= EMPTY_MAX_COMMAND]

    cases = (["empty"] if args.empty or not old_empty else []) + (["one"] if single else ["one", "two"])
    plan = [(c, r) for c in cases for r in range(args.repeats)]
    samples: dict[str, list] = {c: [] for c in cases}
    step, phase, buf, result = 0, "wait", None, None

    with RobotCell(cfg, cameras=False) as cell:
        g = cell.robot.calibration["gripper"]
        count_size = 100.0 / (g.range_max - g.range_min)
        teleop, ticker = Teleop(cell), Ticker(cfg.fps)

        def prompt() -> None:
            case, r = plan[step]
            extra = " Open and re-seat first." if r > 0 else ""
            text = PROMPTS[case].format(part=args.part)
            say(f"\n[{step + 1}/{len(plan)}] {case} #{r + 1}: {text}{extra} Hold still, press Enter.")

        prompt()
        while True:
            t = teleop.step()
            ap, cmd, load = t.obs["gripper.pos"], t.sent["gripper.pos"], t.obs["gripper.load"]
            if phase in ("wait", "sample"):
                sync = "" if t.synced else " SYNCING"
                sys.stdout.write(
                    f"\r\033[K[{cfg.arm.side}] aperture {ap:6.2f}  cmd {cmd:6.2f}  load {load:6.0f}  {ticker.rate:4.1f} Hz{sync}"
                )
                sys.stdout.flush()
            line = stdin_line()
            if line is not None and line.strip().lower() == "q":
                say("Aborted; nothing written.")
                return

            if phase == "wait" and line is not None:
                if not t.synced:
                    say("Still syncing to leader; wait for it.")
                else:
                    phase, buf = "sample", {"aperture": [], "command": [], "load": []}
            elif phase == "sample":
                buf["aperture"].append(round(ap, 3))
                buf["command"].append(round(cmd, 3))
                buf["load"].append(load)
                if len(buf["aperture"]) >= cfg.fps:
                    case, _ = plan[step]
                    spread = max(buf["aperture"]) - min(buf["aperture"])
                    mean_cmd = sum(buf["command"]) / len(buf["command"])
                    if spread > cfg.grip.settle_eps or t.report.watchdog_tripped:
                        say(f"Moved during sampling (spread {spread:.2f}); hold still and press Enter again.")
                    elif case == "empty" and mean_cmd > EMPTY_MAX_COMMAND:
                        say(f"Leader not fully closed (cmd {mean_cmd:.2f} > {EMPTY_MAX_COMMAND}); squeeze shut.")
                    else:
                        samples[case].append(buf)
                        mean = sum(buf["aperture"]) / len(buf["aperture"])
                        say(f"  {case}: mean {mean:.2f}, spread {spread:.2f}")
                        step += 1
                    phase = "wait"
                    if step == len(plan):
                        empty = samples.get("empty") or old_empty
                        parts[args.part] = {c: samples[c] for c in ("one", "two") if c in samples}
                        result = _analyse(empty, parts, cfg, count_size)
                        if result is None:
                            return
                        say(f"\nWrite calibration to {cfg.path}? [Y/n] (press Enter to save, or type n + Enter to discard)")
                        sys.stdout.write("> ")
                        sys.stdout.flush()
                        phase = "confirm"
                    elif phase == "wait":
                        prompt()
            elif phase == "confirm" and line is not None:
                if line.strip().lower() in ("n", "no", "нет", "т"):
                    say("Discarded.")
                else:
                    result = {"created": datetime.now().isoformat(timespec="seconds"), **result}
                    update_section(cfg.path, "gripper_calibration", result)
                    say(f"Saved calibration to {cfg.path}.")
                say("Bring the arm somewhere safe, then press Enter to exit (torque off).")
                sys.stdout.write("> ")
                sys.stdout.flush()
                phase = "exit"
            elif phase == "exit" and line is not None:
                return
            ticker.wait()


def _analyse(empty, parts, cfg, count_size):
    try:
        res = derive_part_calibration(
            empty,
            parts,
            fps=cfg.fps,
            history_ticks=cfg.grip.history_ticks,
            threshold_band=cfg.grip.threshold_band,
            count_size=count_size,
        )
    except CalibrationError as e:
        say(f"Calibration failed: {e}\nNothing written.")
        return None

    say("\n=== Gripper calibration ===")
    say(f"{'case':14s} {'mean':>7s} {'std':>6s} {'min':>7s} {'max':>7s}  |load| mean")
    rows = [("empty", res["clusters"]["empty"])]
    for name, c in res["clusters"]["parts"].items():
        rows += [(f"{name} {k}", c[k]) for k in ("one", "two") if k in c]
    for label, k in rows:
        load = f"{k['abs_load']['mean']:.0f}" if k["abs_load"] else "n/a"
        say(f"{label:14s} {k['mean']:7.2f} {k['std']:6.2f} {k['min']:7.2f} {k['max']:7.2f}  {load}")
    t, sep, gaps = res["thresholds"], res["separated"], res["gaps"]
    say(f"closed end: gripper.pos {'0' if t['closed_is_low'] else '100'}")
    say(f"slip rate threshold: {t['slip_rate']} units/s (floor {MIN_SLIP_RATE:g})")
    say(f"empty | obj threshold: {t['empty_one']:7.2f}  gap {gaps['empty_one']:6.2f}  "
        f"{'SEPARATED' if sep['empty_one'] else 'OVERLAP (thin rim)'}")
    if t.get("rim_load") is not None:
        say(f"thin-rim |load| threshold: {t['rim_load']:6.1f}  "
            f"({'SEPARATED' if sep.get('rim_load') else 'APPROX (overlapping load)'})")
    if t["one_two"] is not None:
        say(f"one | two   threshold: {t['one_two']:7.2f}  gap {gaps['one_two']:6.2f}  "
            f"{'SEPARATED' if sep['one_two'] else 'NOT SEPARATED'}")
    else:
        say("one | two   threshold: skipped (--single mode)")
    return res


if __name__ == "__main__":
    main()

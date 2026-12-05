"""Record named poses (HOME, PICK_START, TRANSPORT_CAN, ...) to an arm's YAML config.

Two modes:
  - Default (with leader arm): teleoperate the follower and save the COMMANDED
    position (compensates for servo gravity sag).
  - `--teach` (no leader arm required): disables follower torque so you can
    position the arm by hand and press Enter to save its measured joint angles.

Examples:
    python scripts/record_pose.py --arm right HOME PICK_START
    python scripts/record_pose.py --arm right --teach TRANSPORT_CAN TRANSPORT_CUP TRANSPORT_BOWL
    python scripts/record_pose.py --arm left  --teach TRANSPORT_CAN --force
"""

from __future__ import annotations

import argparse
import re
import sys

from vla_can_grasp.config import JOINTS, load_config, update_section
from vla_can_grasp.hardware import RobotCell
from vla_can_grasp.loop import Teleop, Ticker, stdin_line

SHORT = {
    "base_pan": "base",
    "shoulder_pan": "pan",
    "shoulder_lift": "lift",
    "elbow_flex": "elbow",
    "wrist_flex": "wflex",
    "wrist_roll": "roll",
    "gripper": "grip",
}


def _outside_limits(pos: dict[str, float], limits: dict[str, tuple[float, float]]) -> list[str]:
    bad: list[str] = []
    for j, v in pos.items():
        if j in limits:
            lo, hi = limits[j]
            if v < lo or v > hi:
                bad.append(f"{SHORT[j]}={v:.1f} not in [{lo:.1f},{hi:.1f}]")
    return bad


def _run_teach(cfg, names: list[str]) -> None:
    with RobotCell(cfg, leader=False, cameras=False) as cell:
        cell.robot.bus.disable_torque()
        ticker = Ticker(min(cfg.fps, 20.0))
        todo = list(names)
        print(
            f"[{cfg.arm.side}] TEACH mode (torque OFF, no leader arm). "
            f"Move the follower by hand to {todo[0]}, then press Enter (s + Enter skips)."
        )
        while True:
            obs = cell.get_observation()
            pos = {j: obs[f"{j}.pos"] for j in JOINTS}
            bad = _outside_limits(pos, cfg.safety.limits)
            line = "  ".join(f"{SHORT[j]} {v:7.2f}" for j, v in pos.items())
            status = "TEACH (torque OFF)" if not bad else f"OUTSIDE LIMITS: {', '.join(bad)}"
            target = todo[0] if todo else "done"
            sys.stdout.write(f"\r{target:>14s}: {line} | {status} | {ticker.rate:4.1f} Hz   ")
            sys.stdout.flush()

            typed = stdin_line()
            if typed is not None:
                if not todo:
                    break
                if typed.lower() == "s":
                    print(f"\nSkipped {todo.pop(0)}.")
                else:
                    name = todo.pop(0)
                    if bad:
                        print(f"\n[WARN] Saving {name} with joint(s) outside safety limits: {', '.join(bad)}")
                    poses = dict(load_config(cfg.path).poses)
                    poses[name] = {f"{j}.pos": round(v, 3) for j, v in pos.items()}
                    update_section(cfg.path, "poses", poses)
                    print(f"\nSaved {name} to {cfg.path}: {poses[name]}")
                if todo:
                    print(f"Next: move the follower by hand to {todo[0]}, then press Enter.")
                else:
                    print("All done. Press Enter to exit.")
            ticker.wait()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("names", nargs="+", metavar="NAME", help="pose names, e.g. HOME PICK_START TRANSPORT_CAN")
    p.add_argument("--arm", choices=["left", "right"], default="right")
    p.add_argument("--config", help="explicit YAML config path (overrides --arm)")
    p.add_argument("--teach", action="store_true", help="hand-guide follower with torque OFF (no leader arm needed)")
    p.add_argument("--force", action="store_true", help="overwrite existing pose(s)")
    args = p.parse_args()

    for name in args.names:
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", name):
            sys.exit(f"Pose name {name!r}: use UPPER_SNAKE_CASE")
    if len(set(args.names)) != len(args.names):
        sys.exit("Duplicate pose name given")

    cfg = load_config(args.config, arm=args.arm)
    existing = [n for n in args.names if n in cfg.poses]
    if existing and not args.force:
        sys.exit(f"Already recorded in {cfg.path}: {', '.join(existing)}\nPass --force to overwrite.")
    if not sys.stdin.isatty():
        sys.exit("Needs an interactive terminal (Enter to capture).")

    if args.teach:
        _run_teach(cfg, list(args.names))
        return

    with RobotCell(cfg, cameras=False) as cell:
        teleop, ticker = Teleop(cell), Ticker(cfg.fps)
        todo = list(args.names)
        print(f"[{cfg.arm.side}] Teleoperate to {todo[0]}, then press Enter (s + Enter skips).")
        while True:
            t = teleop.step()
            pos = {j: t.sent[f"{j}.pos"] for j in JOINTS}
            sag = max(abs(t.sent[f"{j}.pos"] - t.obs[f"{j}.pos"]) for j in JOINTS if j != "gripper")
            status = (
                "LIVE"
                if t.synced
                else f"SYNCING (gap {teleop.sync.remaining(t.leader):5.1f})"
                if t.leader
                else "LEADER READ FAILED"
            )
            line = "  ".join(f"{SHORT[j]} {v:7.2f}" for j, v in pos.items())
            target = todo[0] if todo else "done"
            sys.stdout.write(f"\r{target:>12s}: {line}  sag {sag:4.1f} | {status} | {ticker.rate:4.1f} Hz ")
            sys.stdout.flush()

            typed = stdin_line()
            if typed is not None:
                if not todo:
                    break
                if typed.lower() == "s":
                    print(f"\nSkipped {todo.pop(0)}.")
                elif not t.synced:
                    print("\nStill syncing to leader; not captured.")
                elif t.report.watchdog_tripped or t.leader is None:
                    print("\nLeader not responding; not captured.")
                else:
                    name = todo.pop(0)
                    poses = dict(load_config(cfg.path).poses)
                    poses[name] = {f"{j}.pos": round(v, 3) for j, v in pos.items()}
                    update_section(cfg.path, "poses", poses)
                    print(f"\nSaved {name} to {cfg.path}: {poses[name]}")
                if todo:
                    print(f"Next: teleoperate to {todo[0]}, then press Enter.")
                else:
                    print("All done. Rest the arm safely, then press Enter to exit (torque off).")
            ticker.wait()


if __name__ == "__main__":
    main()

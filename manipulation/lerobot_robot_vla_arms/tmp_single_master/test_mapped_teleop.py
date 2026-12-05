#!/usr/bin/env python3
"""Temporary test & teleop: 1x incomplete 6-DOF master -> 2x 7-DOF followers (one arm at a time).

Joint mapping:
  - Master `shoulder_pan` (ID 1, rotation) -> Follower `base_pan` (ID 7, +1 base rotation)
  - Follower `shoulder_pan` (ID 1, 1st SO-101 joint) -> LOCKED (torque ON, holds fixed angle!)
  - Master `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper` (IDs 2..6) -> 1:1

Safety:
  - Verifies both 6-DOF master EEPROM and 7-DOF follower EEPROM match their calibration JSONs
  - Pins `Goal_Position = Present_Position` on all 7 follower joints before enabling torque
  - Smoothly synchronizes at 30 deg/s (`SYNCING -> LIVE`) before live tracking
  - Clamps position limits (from follower calibration JSON), velocity, acceleration, and watchdog

Examples:
    # 1. Safe torque-OFF check (move master & follower by hand, verify degrees & mapping):
    ./run.sh tmp-test left --read-only
    ./run.sh tmp-test right --read-only

    # 2. Test left arm, then right arm sequentially from the single 6-DOF master:
    ./run.sh tmp-test both

    # 3. Test one specific arm:
    ./run.sh tmp-test left
    ./run.sh tmp-test right
    ./run.sh tmp-test right --invert-base          # flip base_pan direction relative to master
    ./run.sh tmp-test left --lock-shoulder-pan 0   # lock follower shoulder_pan at calibrated 0.0 deg
    ./run.sh tmp-test left --relative-base         # base_pan tracks master pan deltas from start pose
"""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

TMP_DIR = Path(__file__).resolve().parent
REPO_ROOT = TMP_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lerobot.teleoperators.so_leader import SOLeader, SOLeaderTeleopConfig

from lerobot_robot_vla_arms import ExtendedSOFollower
from lerobot_robot_vla_arms.bench_config import DEFAULT_HF_CALIBRATION_DIR, SafetySpec, resolve_path
from lerobot_robot_vla_arms.motor_spec import find_pids_holding_port
from lerobot_robot_vla_arms.safety import (
    LeaderSync,
    SafetyClamp,
    build_speed_scaled_safety,
    limits_from_calibration_file,
)
from tmp_single_master.make_tmp_configs import (
    DEFAULT_TMP_CFG,
    DEFAULT_TMP_OUT,
    build_single_follower_from_tmp,
    generate_tmp_lerobot_configs,
    load_tmp_yaml,
)

DIRECT_JOINTS = ("shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def build_stock_master(raw: dict) -> SOLeader:
    m = raw.get("master") or {}
    cal_root = resolve_path(raw.get("calibration_dir", str(DEFAULT_HF_CALIBRATION_DIR)))
    cal_arg = (
        None
        if cal_root.resolve() == DEFAULT_HF_CALIBRATION_DIR.resolve()
        else cal_root / "teleoperators" / "so_leader"
    )
    return SOLeader(
        SOLeaderTeleopConfig(
            id=str(m.get("id", "my_leader")),
            calibration_dir=cal_arg,
            port=os.path.realpath(str(m["port"])),
            use_degrees=bool(raw.get("use_degrees", True)),
            num_read_retries=int(m.get("num_read_retries", 2)),
        )
    )


def map_master_to_follower_target(
    master_act: dict[str, float],
    *,
    base_name: str,
    locked_shoulder_pan_deg: float,
    sign: float,
    scale: float,
    offset_deg: float,
    relative_base: bool,
    start_master_pan: float,
    start_follower_base: float,
) -> dict[str, float]:
    m_pan = float(master_act["shoulder_pan.pos"])
    if relative_base:
        base_target = start_follower_base + sign * scale * (m_pan - start_master_pan)
    else:
        base_target = sign * scale * m_pan + offset_deg

    out = {
        f"{base_name}.pos": base_target,
        "shoulder_pan.pos": float(locked_shoulder_pan_deg),
    }
    for j in DIRECT_JOINTS:
        out[f"{j}.pos"] = float(master_act[f"{j}.pos"])
    return out


def _check_ports_not_busy(master_port: str, follower_port: str) -> None:
    busy_msgs: list[str] = []
    for label, port in (("master", master_port), ("follower", follower_port)):
        for pid, cmd in find_pids_holding_port(port):
            busy_msgs.append(
                f"  * {label} port {port} ({os.path.realpath(port)}) is STILL OPEN by PID {pid}: {cmd}"
            )
    if busy_msgs:
        pids = [str(pid) for p in (master_port, follower_port) for pid, _ in find_pids_holding_port(p)]
        unique_pids = " ".join(dict.fromkeys(pids))
        raise SystemExit(
            "[FAIL] Serial port(s) busy (likely suspended in background via Ctrl+Z instead of Ctrl+C):\n"
            + "\n".join(busy_msgs)
            + "\n\nFix (SUPPORT THE ARM BY HAND FIRST — torque will release!):\n"
            + f"  Option 1 (in the terminal where you pressed Ctrl+Z):  fg   (and then press Ctrl+C)\n"
            + f"  Option 2 (from any terminal):  kill -CONT {unique_pids} && kill -INT {unique_pids}"
        )


def _sig_to_keyboard_interrupt(signum, frame):
    raise KeyboardInterrupt


def run_one_side(raw: dict, side: str, args: argparse.Namespace) -> None:
    master_port = str((raw.get("master") or {}).get("port", ""))
    follower_cfg = build_single_follower_from_tmp(raw, side)
    follower_port = follower_cfg.port

    for label, port in (("6-DOF master", master_port), (f"{side} 7-DOF follower", follower_port)):
        if not Path(port).exists():
            raise SystemExit(
                f"[FAIL] Missing {label} port: {port}\nRun `./run.sh tmp-ports --interactive` first."
            )
    if os.path.realpath(master_port) == os.path.realpath(follower_port):
        raise SystemExit(f"[FAIL] Master and {side} follower point to the same serial port ({master_port})!")

    _check_ports_not_busy(master_port, follower_port)

    # Treat Ctrl+Z (SIGTSTP) and SIGTERM as clean Ctrl+C shutdown so ports & torque never stay stuck!
    signal.signal(signal.SIGTERM, _sig_to_keyboard_interrupt)
    if hasattr(signal, "SIGTSTP"):
        signal.signal(signal.SIGTSTP, _sig_to_keyboard_interrupt)

    follower_cfg.port = os.path.realpath(follower_port)
    if args.speed is not None and follower_cfg.base_pan_acceleration is not None:
        # Scale hardware ramp on base_pan proportionally to requested --speed (deg/s)
        follower_cfg.base_pan_acceleration = max(
            15, min(254, round(30 * float(args.speed) / 180.0))
        )
    follower = ExtendedSOFollower(follower_cfg)
    master = build_stock_master(raw)

    arm_yaml = ((raw.get("followers") or {}).get(side) or {})
    invert_base = (
        args.invert_base
        if args.invert_base is not None
        else bool(arm_yaml.get("invert_base_from_master", False))
    )
    sign = -1.0 if invert_base else 1.0
    scale = float(args.base_scale if args.base_scale is not None else arm_yaml.get("base_pan_scale", 1.0))
    offset_deg = float(
        args.base_offset if args.base_offset is not None else arm_yaml.get("base_pan_offset_deg", 0.0)
    )
    lock_cfg = args.lock_shoulder_pan if args.lock_shoulder_pan is not None else arm_yaml.get("lock_shoulder_pan", "hold")

    ctrl = raw.get("control") or {}
    hz = int(args.hz or ctrl.get("fps", 30))
    period = 1.0 / max(1, hz)
    base_name = follower_cfg.base_pan_name

    if args.read_only:
        master.bus.connect()
        follower.bus.connect()
        try:
            master.bus.disable_torque()
            follower.bus.disable_torque()
            m_ok = bool(master.calibration and master.bus.is_calibrated)
            f_ok = bool(follower.calibration and follower.bus.is_calibrated)
            print(f"\n=== READ-ONLY MONITOR ({side.upper()} FOLLOWER + 6-DOF MASTER, TORQUE OFF) ===")
            print(f"  Master   ({master.id}):   {'CALIBRATED' if m_ok else 'UNCALIBRATED/MISMATCH'} @ {master_port}")
            print(f"  Follower ({follower.id}): {'CALIBRATED' if f_ok else 'UNCALIBRATED/MISMATCH'} @ {follower_port}")
            if not (m_ok and f_ok):
                print("  [NOTE] Showing raw encoder counts for uncalibrated bus. Calibrate first before live teleop!")

            start_f = follower.bus.sync_read("Present_Position", normalize=f_ok, num_retry=2)
            start_m = master.bus.sync_read("Present_Position", normalize=m_ok, num_retry=2)
            lock_val = float(start_f["shoulder_pan"]) if str(lock_cfg).lower() == "hold" else float(lock_cfg)

            print("Move master and/or follower by hand. Press Ctrl+C to finish.\n")
            while True:
                t0 = time.perf_counter()
                m_pos = master.bus.sync_read("Present_Position", normalize=m_ok, num_retry=2)
                f_pos = follower.bus.sync_read("Present_Position", normalize=f_ok, num_retry=2)
                mapped_base = (
                    float(start_f[base_name]) + sign * scale * (float(m_pos["shoulder_pan"]) - float(start_m["shoulder_pan"]))
                    if args.relative_base
                    else sign * scale * float(m_pos["shoulder_pan"]) + offset_deg
                )
                print(
                    f"M.pan={m_pos['shoulder_pan']:6.1f} -> F.{base_name}={f_pos[base_name]:6.1f} (cmd {mapped_base:6.1f}) | "
                    f"F.sh_pan={f_pos['shoulder_pan']:6.1f} (LOCK->{lock_val:5.1f}) | "
                    f"lift={f_pos['shoulder_lift']:6.1f} elb={f_pos['elbow_flex']:6.1f} "
                    f"wrF={f_pos['wrist_flex']:6.1f} grp={f_pos['gripper']:5.1f}",
                    end="\r",
                    flush=True,
                )
                time.sleep(max(0.0, 0.05 - (time.perf_counter() - t0)))
        except KeyboardInterrupt:
            print(f"\nStopped read-only monitor for {side}.")
        finally:
            if follower.bus.is_connected:
                follower.bus.disconnect(disable_torque=False)
            if master.bus.is_connected:
                master.bus.disconnect(disable_torque=False)
        return

    # Live clamped mapped teleop
    if not master.calibration or not master.calibration_fpath.is_file():
        raise SystemExit(
            f"[FAIL] Master calibration missing at {master.calibration_fpath}.\n"
            f"Run: `./run.sh tmp-calibrate master`"
        )
    if not follower.calibration or not follower.calibration_fpath.is_file():
        raise SystemExit(
            f"[FAIL] {side} follower calibration missing at {follower.calibration_fpath}.\n"
            f"Run: `./run.sh tmp-calibrate {side}`"
        )

    limits = limits_from_calibration_file(
        follower.calibration_fpath,
        use_degrees=follower_cfg.use_degrees,
        gripper_motors=set(follower_cfg.gripper_motors),
        margins={base_name: 1.0},
    )
    safety_raw = raw.get("safety") or {}
    base_safety = SafetySpec(
        max_velocity={str(k): float(v) for k, v in (safety_raw.get("max_velocity") or {}).items()},
        max_accel={str(k): float(v) for k, v in (safety_raw.get("max_accel") or {}).items()},
        watchdog_ticks=int(safety_raw.get("watchdog_ticks", 5)),
        limits=limits,
    )
    safety_spec = build_speed_scaled_safety(
        base_safety, hz=hz, speed_deg_s=args.speed, limits=limits
    )
    clamp = SafetyClamp(safety_spec)
    default_sync_speed = (
        min(float(args.speed), max(45.0, 0.5 * float(args.speed)))
        if args.speed is not None
        else max(60.0, float(ctrl.get("sync_speed", 60.0)))
    )
    eff_sync_speed = float(args.sync_speed) if args.sync_speed is not None else default_sync_speed
    sync = LeaderSync(
        fps=hz,
        sync_speed=eff_sync_speed,
        tolerance=float(ctrl.get("sync_tolerance", 3.0)),
        limits=limits,
    )

    try:
        master.bus.connect()
        if not master.bus.is_calibrated:
            raise SystemExit(
                f"[FAIL] Master servo EEPROM differs from {master.calibration_fpath}.\n"
                f"Run `./run.sh tmp-calibrate master` (press ENTER to write file or 'c' to recalibrate)."
            )
        master.configure()

        follower.bus.connect()
        if not follower.bus.is_calibrated:
            raise SystemExit(
                f"[FAIL] {side} follower EEPROM differs from {follower.calibration_fpath}.\n"
                f"Run `./run.sh persist {side}-follower` or `./run.sh tmp-calibrate {side}`."
            )

        print(f"\n=== READY: 6-DOF MASTER -> {side.upper()} 7-DOF FOLLOWER ({hz} Hz) ===")
        speed_label = f"{args.speed:.0f} deg/s" if args.speed is not None else f"default (~{safety_spec.max_velocity.get('shoulder_lift', 8.0)*hz:.0f} deg/s, base {safety_spec.max_velocity.get(base_name, 5.0)*hz:.0f} deg/s)"
        print(f"  * Max speed: {speed_label} | initial sync speed: {eff_sync_speed:.0f} deg/s")
        print(f"  * Master `shoulder_pan` -> Follower `{base_name}` (invert={invert_base}, relative={args.relative_base}, limits={limits[base_name]})")
        print(f"  * Follower `shoulder_pan` -> LOCKED ({'current pose' if str(lock_cfg).lower() == 'hold' else f'{float(lock_cfg):.1f} deg'})")
        print("  * Support the follower arm before pressing Ctrl+C (torque turns OFF on exit).")
        if sys.stdin.isatty() and not args.no_prompt:
            ans = input(f"Clear the sweep of {side.upper()} arm and press ENTER to enable torque ('q' to cancel): ")
            if ans.strip().lower() == "q":
                return

        # Pins Goal_Position = Present_Position, sets base_pan P=12/D=32/Accel=..., enables torque on all 7 joints!
        follower.configure()

        obs = follower.get_observation()
        f_pos = {k: float(v) for k, v in obs.items() if k.endswith(".pos")}
        clamp.reset(f_pos)
        sync.reset(f_pos)

        locked_sh_pan = f_pos["shoulder_pan.pos"] if str(lock_cfg).lower() == "hold" else float(lock_cfg)
        m_init = master.get_action()
        start_m_pan = float(m_init["shoulder_pan.pos"])
        start_f_base = float(f_pos[f"{base_name}.pos"])

        print(f"[ACTIVE] Follower `shoulder_pan` LOCKED at {locked_sh_pan:+.1f} deg. Ctrl+C to stop {side.upper()} arm.\n")
        tick = 0
        while True:
            t0 = time.perf_counter()
            obs = follower.get_observation()
            f_pos = {k: float(v) for k, v in obs.items() if k.endswith(".pos")}
            m_act = master.get_action()

            target = map_master_to_follower_target(
                m_act,
                base_name=base_name,
                locked_shoulder_pan_deg=locked_sh_pan,
                sign=sign,
                scale=scale,
                offset_deg=offset_deg,
                relative_base=args.relative_base,
                start_master_pan=start_m_pan,
                start_follower_base=start_f_base,
            )
            synced_cmd, gap = sync.step(f_pos, target)
            # Keep locked shoulder_pan exact if already at hold pose
            safe_cmd, rep = clamp.step(synced_cmd)
            follower.send_action(safe_cmd)

            if tick % max(1, hz // 5) == 0:
                mode_str = "LIVE   " if sync.synced else f"SYNC({gap:4.1f})"
                lim_str = f" clamp={list(rep.limited.keys())}" if rep.limited else ""
                print(
                    f"[{mode_str}] {side:5s} | {base_name}={f_pos[f'{base_name}.pos']:+6.1f}° "
                    f"(<-M.pan {m_act['shoulder_pan.pos']:+6.1f}°) | "
                    f"sh_pan={f_pos['shoulder_pan.pos']:+5.1f}° [LOCK {locked_sh_pan:+5.1f}°]{lim_str:24s}",
                    end="\r",
                    flush=True,
                )
            tick += 1
            time.sleep(max(0.0, period - (time.perf_counter() - t0)))

    except KeyboardInterrupt:
        print(f"\nStopping {side.upper()} arm and releasing follower torque...")
    finally:
        if follower.bus.is_connected:
            follower.disconnect()
        if master.bus.is_connected:
            master.disconnect()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "side",
        nargs="?",
        default="both",
        choices=("left", "right", "both"),
        help="`left`, `right`, or `both` (tests left first, then right after Ctrl+C)",
    )
    p.add_argument("--config", default=str(DEFAULT_TMP_CFG))
    p.add_argument("--hz", type=int, help="Control loop Hz (default: 30)")
    p.add_argument(
        "--speed",
        type=float,
        metavar="DEG_S",
        help="Max joint speed in deg/s (e.g. 120 slow, 240 normal, 360 fast; default ~240)",
    )
    p.add_argument(
        "--sync-speed",
        type=float,
        metavar="DEG_S",
        help="Initial alignment speed from start pose to master in deg/s (default: 60)",
    )
    p.add_argument("--read-only", action="store_true", help="Torque-OFF live readout & mapping check")
    p.add_argument("--relative-base", action="store_true", help="Map master pan deltas relative to startup pose")
    inv = p.add_mutually_exclusive_group()
    inv.add_argument("--invert-base", dest="invert_base", action="store_true", default=None, help="Invert base_pan direction")
    inv.add_argument("--no-invert-base", dest="invert_base", action="store_false")
    p.add_argument("--base-scale", type=float, help="Scale factor from master shoulder_pan to follower base_pan (default 1.0)")
    p.add_argument("--base-offset", type=float, help="Offset in deg added to follower base_pan (default 0.0)")
    p.add_argument(
        "--lock-shoulder-pan",
        metavar="HOLD_OR_DEG",
        help="'hold' (default: lock at current pose) or angle in degrees (e.g. 0.0)",
    )
    p.add_argument("--no-prompt", action="store_true", help="Skip initial Enter confirmation")
    p.add_argument("--standard", action="store_true", help="Run via standard `lerobot-teleoperate` + MappedStockSOLeader")
    args, extra = p.parse_known_args()

    cfg_path = resolve_path(args.config)
    raw = load_tmp_yaml(cfg_path)

    sides = ["left", "right"] if args.side == "both" else [args.side]

    if args.standard:
        generate_tmp_lerobot_configs(cfg_path, DEFAULT_TMP_OUT)
        bin_path = shutil.which("lerobot-teleoperate")
        base_cmd = [bin_path] if bin_path else [sys.executable, "-m", "lerobot.scripts.lerobot_teleoperate"]
        for s in sides:
            lr_cfg = DEFAULT_TMP_OUT / f"teleoperate_{s}_mapped.yaml"
            cmd = [*base_cmd, f"--config_path={lr_cfg}", *extra]
            if args.invert_base is not None:
                cmd.append(f"--teleop.invert_base_pan={'true' if args.invert_base else 'false'}")
            if args.lock_shoulder_pan is not None and str(args.lock_shoulder_pan).lower() != "hold":
                cmd.append(f"--teleop.locked_joint_pos={float(args.lock_shoulder_pan)}")
            print(f"\n>>> [{s.upper()}] Running: {' '.join(cmd)}")
            subprocess.run(cmd, check=True)
        return

    for idx, s in enumerate(sides):
        if idx > 0 and sys.stdin.isatty():
            ans = input(f"\n=== Switch to {s.upper()} follower arm? Press ENTER to continue ('q' to quit): ")
            if ans.strip().lower() == "q":
                break
        run_one_side(raw, s, args)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Move one or both follower arms smoothly to a named pose (default: SCAN_WIDE) and optionally hold.

Used both:
  1. Interactively (`--hold`) to check D435 camera clearance and tape-measure the wide footprint.
  2. Automatically by `clean_kitchen_table` (`--keep-torque`) right before scanning the table.

Examples:
    ./run.sh scripts/spread_arms.py --hold                  # spread both arms to SCAN_WIDE, wait for Enter, then HOME
    ./run.sh scripts/spread_arms.py --arm right --pose SCAN_WIDE --keep-torque
    ./run.sh scripts/spread_arms.py --pose HOME             # fold both arms back to HOME + torque OFF
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import sys
import time

from vla_can_grasp.config import ACTION_KEYS, load_config
from vla_can_grasp.hardware import RobotCell
from vla_can_grasp.loop import Ticker
from vla_can_grasp.motion import MoveTo, body_accels, joint_speeds


def _move_arm(side: str, pose_name: str, *, keep_torque: bool, speed_scale: float) -> None:
    cfg = load_config(arm=side)
    if pose_name not in cfg.poses:
        raise SystemExit(
            f"[{side}] Pose {pose_name!r} not found in {cfg.path} (available: {sorted(cfg.poses)}).\n"
            f"Record it by hand first: ./run.sh scripts/record_pose.py --arm {side} --teach {pose_name}"
        )
    target = {k: float(cfg.poses[pose_name][k]) for k in ACTION_KEYS}

    with RobotCell(cfg, leader=False, cameras=False) as cell:
        ticker = Ticker(cfg.fps)
        obs = cell.get_observation()
        cur = {k: float(obs[k]) for k in ACTION_KEYS}
        body_speed = max(float(cfg.fsm.move_speed), float(cfg.fsm.max_move_speed) * speed_scale)
        body_accel = max(float(cfg.fsm.move_accel), 1200.0 * speed_scale)
        grip_speed = max(float(cfg.fsm.gripper_speed), 180.0)
        move = MoveTo(cur, target, joint_speeds(body_speed, grip_speed), cfg.fps, body_accels(body_accel))
        print(f"[{side}] Moving smoothly to {pose_name} ({move.duration_s:.2f}s)...")
        while not move.done:
            cell.send(move.next())
            ticker.wait()
        time.sleep(0.15)
        if keep_torque:
            cell.keep_torque_on_disconnect = True
    print(f"[{side}] At {pose_name} (torque {'ON' if keep_torque else 'OFF'}).")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--arm", choices=["left", "right", "both"], default="both")
    p.add_argument("--pose", default="SCAN_WIDE", help="pose name in arm_{left,right}.yaml (default: SCAN_WIDE)")
    p.add_argument("--hold", action="store_true", help="hold at --pose until Enter is pressed, then park to HOME")
    p.add_argument("--keep-torque", action="store_true", help="exit leaving torque ON at --pose")
    p.add_argument("--speed-scale", type=float, default=0.75, help="fraction of max empty speed (default: 0.75)")
    args = p.parse_args()

    sides = ["right", "left"] if args.arm == "both" else [args.arm]

    def _run_all(pose_name: str, *, keep_torque: bool) -> None:
        if len(sides) > 1:
            with ThreadPoolExecutor(max_workers=len(sides)) as ex:
                futs = [
                    ex.submit(_move_arm, s, pose_name, keep_torque=keep_torque, speed_scale=args.speed_scale)
                    for s in sides
                ]
                for f in futs:
                    f.result()
        else:
            _move_arm(sides[0], pose_name, keep_torque=keep_torque, speed_scale=args.speed_scale)

    if args.hold:
        if not sys.stdin.isatty():
            raise SystemExit("--hold requires an interactive terminal.")
        _run_all(args.pose, keep_torque=True)
        print(
            f"\nArms holding at {args.pose}. Measure footprint / check D435 view now.\n"
            "Press Enter to fold back to HOME (torque OFF)..."
        )
        try:
            input()
        except (KeyboardInterrupt, EOFError):
            pass
        _run_all("HOME", keep_torque=False)
        return

    _run_all(args.pose, keep_torque=args.keep_torque)


if __name__ == "__main__":
    main()

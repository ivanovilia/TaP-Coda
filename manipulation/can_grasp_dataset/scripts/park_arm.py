#!/usr/bin/env python3
"""Safely open gripper (optional), park an arm smoothly to HOME, and disable torque.

Examples:
    ./run.sh scripts/park_arm.py --arm right            # smooth move to HOME, then torque OFF
    ./run.sh scripts/park_arm.py --arm right --open     # open gripper first, then HOME + torque OFF
    ./run.sh scripts/park_arm.py --arm right --torque-off  # immediate torque OFF (hold arm by hand!)
"""

from __future__ import annotations

import argparse
import time

from vla_can_grasp.config import ACTION_KEYS, load_config
from vla_can_grasp.fsm import MoveTo
from vla_can_grasp.hardware import RobotCell
from vla_can_grasp.loop import Ticker


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--arm", choices=["left", "right"], default="right")
    p.add_argument("--config", help="explicit YAML config path (overrides --arm)")
    p.add_argument("--pose", default="HOME", help="target park pose name (default: HOME)")
    p.add_argument("--open", action="store_true", help="open gripper before parking")
    p.add_argument("--open-pos", type=float, default=45.0, help="gripper open target when --open is set (default: 45.0)")
    p.add_argument("--torque-off", action="store_true", help="disable torque immediately without moving")
    p.add_argument("--speed-scale", type=float, default=0.60, help="fraction of safety max_velocity (default: 0.60)")
    args = p.parse_args()

    cfg = load_config(args.config, arm=args.arm)
    if not args.torque_off and args.pose not in cfg.poses:
        raise SystemExit(f"Pose {args.pose!r} not found in {cfg.path} (available: {sorted(cfg.poses)})")

    with RobotCell(cfg, leader=False, cameras=False) as cell:
        if args.torque_off:
            cell.robot.bus.disable_torque(num_retry=3)
            print(f"[{cfg.arm.side}] Torque disabled.")
            return

        ticker = Ticker(cfg.fps)
        obs = cell.get_observation()
        cur = {k: float(obs[k]) for k in ACTION_KEYS}
        speeds = {j: max(1.0, cfg.safety.max_velocity[j] * args.speed_scale) for j in cfg.safety.max_velocity}
        accels = {j: max(1.0, cfg.safety.max_accel[j] * args.speed_scale) for j in cfg.safety.max_accel}

        if args.open:
            open_target = dict(cur)
            open_target["gripper.pos"] = float(args.open_pos)
            move = MoveTo(cur, open_target, speeds, cfg.fps, accels)
            print(f"[{cfg.arm.side}] Opening gripper to {args.open_pos:.1f} ({move.duration_s:.1f}s)...")
            while not move.done:
                cur = cell.send(move.next())
                ticker.wait()
            time.sleep(0.5)

        target = {k: float(cfg.poses[args.pose][k]) for k in ACTION_KEYS}
        move = MoveTo(cur, target, speeds, cfg.fps, accels)
        print(f"[{cfg.arm.side}] Moving smoothly to {args.pose} ({move.duration_s:.1f}s)...")
        while not move.done:
            cell.send(move.next())
            ticker.wait()
        time.sleep(0.2)
    print(f"[{cfg.arm.side}] Parked at {args.pose} with torque OFF.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Assign Feetech STS3215 bus IDs for an extended 7-DOF arm (base_pan ID=7 or full 1..7 chain).

Examples:
    # Assign ONLY the new +1 DOF base_pan motor (ID=7) on left_follower:
    # (IMPORTANT: disconnect the rest of the daisy-chain so ONLY the new motor is on the bus!)
    python scripts/setup_motors.py left-follower --only-base-pan

    # Full motor ID setup (7 motors one by one, standard LeRobot setup_motors):
    python scripts/setup_motors.py left-follower --full-chain

    # Scan/verify which motor IDs (1..7) currently answer on a connected arm (safe, read-only):
    python scripts/setup_motors.py left-follower --scan
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lerobot.motors import Motor, MotorNormMode
from lerobot_robot_vla_arms.motor_bus import SerialMotorsBus

from lerobot_robot_vla_arms.bench_config import DEFAULT_CONFIG_PATH, load_bench_config
from lerobot_robot_vla_arms.extended_follower import ExtendedSOFollower
from lerobot_robot_vla_arms.extended_leader import ExtendedSOLeader
from lerobot_robot_vla_arms.motor_spec import build_motors_dict

ROLES = ("left-follower", "right-follower", "left-leader", "right-leader")


def scan_bus(port: str, expected: dict[str, Motor]) -> int:
    real_port = os.path.realpath(port)
    bus = SerialMotorsBus(port=real_port, motors=expected)
    bus._connect(handshake=False)
    missing = 0
    try:
        print(f"Scanning {port} ({real_port}) at {bus.default_baudrate} baud:")
        for name, m in expected.items():
            model = bus.ping(m.id, num_retry=2)
            if model is not None:
                print(f"  [OK  ] ID {m.id:2d} ({name:14s}) -> model={model}")
            else:
                print(f"  [MISS] ID {m.id:2d} ({name:14s}) -> no reply")
                missing += 1
    finally:
        bus.disconnect(disable_torque=False)
    return missing


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("arm", choices=ROLES)
    p.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    p.add_argument("--port", help="Override serial port")
    p.add_argument("--base-pan-id", type=int, help="Override base_pan motor ID (default from config: 7)")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scan", action="store_true", help="Read-only ping of all configured motors on the chain")
    mode.add_argument("--only-base-pan", action="store_true", help="Program ID=7 on ONLY the isolated base_pan servo")
    mode.add_argument("--full-chain", action="store_true", help="Run standard LeRobot setup_motors() for all motors")
    args = p.parse_args()

    cfg = load_bench_config(args.config)
    arm_spec = cfg.get_arm(args.arm)
    if args.port:
        arm_spec.port = args.port
    if args.base_pan_id is not None:
        arm_spec.base_pan_id = args.base_pan_id

    if not Path(arm_spec.port).exists():
        raise SystemExit(f"Serial port not found: {arm_spec.port}\nRun `python scripts/find_ports.py --list`.")

    expected = build_motors_dict(arm_spec, use_degrees=cfg.use_degrees)

    if args.scan:
        missing = scan_bus(arm_spec.port, expected)
        sys.exit(1 if missing else 0)

    if not sys.stdin.isatty():
        raise SystemExit("Motor ID programming requires an interactive terminal.")

    if args.only_base_pan:
        b_name = arm_spec.base_pan_name
        b_id = arm_spec.base_pan_id
        print(f"\n=== Programming {b_name} -> ID={b_id} on {args.arm} ({arm_spec.port}) ===")
        input(
            f"IMPORTANT: Disconnect ALL other servos (IDs 1..6) from {args.arm}'s daisy-chain\n"
            f"so ONLY the single {b_name} servo is connected to the controller board.\n"
            f"Press ENTER when ready..."
        )
        single_bus = SerialMotorsBus(
            port=os.path.realpath(arm_spec.port),
            motors={b_name: Motor(b_id, arm_spec.default_motor_model, MotorNormMode.DEGREES)},
        )
        try:
            single_bus.setup_motor(b_name)
            print(f"[OK] Servo '{b_name}' programmed to ID={b_id} at default baudrate.")
        finally:
            if single_bus.is_connected:
                single_bus.disconnect(disable_torque=False)
        input("Reconnect the full 7-motor daisy-chain and press ENTER to verify all 7 IDs...")
        missing = scan_bus(arm_spec.port, expected)
        sys.exit(1 if missing else 0)

    side = "left" if args.arm.startswith("left") else "right"
    if "follower" in args.arm:
        dev_cfg = cfg.to_single_follower_config(side, include_cameras=False)
        dev_cfg.port = os.path.realpath(arm_spec.port)
        dev = ExtendedSOFollower(dev_cfg)
    else:
        dev_cfg = cfg.to_single_leader_config(side)
        dev_cfg.port = os.path.realpath(arm_spec.port)
        dev = ExtendedSOLeader(dev_cfg)

    dev.setup_motors()


if __name__ == "__main__":
    main()

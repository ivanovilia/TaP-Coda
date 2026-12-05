#!/usr/bin/env python3
"""Verify (`--check`) or permanently write calibration JSONs into STS3215 EEPROM (with Lock=1).

Examples:
    # Read-only check comparing live servo EEPROM vs JSON calibration file:
    python scripts/persist_calibration.py left-follower --check
    python scripts/persist_calibration.py all --check

    # Permanently write JSON calibration file to servo EEPROM (arm goes limp during write!):
    python scripts/persist_calibration.py left-follower
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lerobot_robot_vla_arms.bench_config import (
    DEFAULT_CALIBRATION_BACKUP_DIR,
    DEFAULT_CONFIG_PATH,
    load_bench_config,
)
from lerobot_robot_vla_arms.extended_follower import ExtendedSOFollower
from lerobot_robot_vla_arms.extended_leader import ExtendedSOLeader
from lerobot_robot_vla_arms.motor_spec import persist_and_verify_calibration

TARGETS = ("left-follower", "right-follower", "left-leader", "right-leader", "all")
FIELDS = ("homing_offset", "range_min", "range_max")


def make_arm_device(cfg, role: str):
    side = "left" if role.startswith("left") else "right"
    arm_spec = cfg.get_arm(role)
    if "follower" in role:
        c = cfg.to_single_follower_config(side, include_cameras=False)
        c.port = os.path.realpath(arm_spec.port)
        return ExtendedSOFollower(c)
    c = cfg.to_single_leader_config(side)
    c.port = os.path.realpath(arm_spec.port)
    return ExtendedSOLeader(c)


def format_diffs(file_cal, motor_cal) -> list[str]:
    diffs: list[str] = []
    for joint, c in file_cal.items():
        m = motor_cal.get(joint)
        if m is None or any(getattr(c, f) != getattr(m, f) for f in FIELDS):
            got = "missing" if m is None else "/".join(str(getattr(m, f)) for f in FIELDS)
            exp = "/".join(str(getattr(c, f)) for f in FIELDS)
            diffs.append(f"{joint:14s} (id={c.id}): file={exp:18s} != eeprom={got}")
    return diffs


def check_or_persist_one(cfg, role: str, *, check_only: bool, restore_backup: bool) -> bool:
    arm_spec = cfg.get_arm(role)
    calib_file = cfg.calibration_file_for(role)
    kind = "robots/extended_so101_follower" if "follower" in role else "teleoperators/extended_so101_leader"
    backup_file = DEFAULT_CALIBRATION_BACKUP_DIR / kind / calib_file.name

    if restore_backup and backup_file.is_file() and not calib_file.is_file():
        calib_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(backup_file, calib_file)
        print(f"[INFO] Restored {calib_file} from {backup_file}")

    if not Path(arm_spec.port).exists():
        print(f"[FAIL] {role}: serial port missing at {arm_spec.port}")
        return False

    dev = make_arm_device(cfg, role)
    if not dev.calibration:
        print(f"[FAIL] {role}: no calibration file at {dev.calibration_fpath}")
        return False

    expected_motors = set(dev.bus.motors.keys())
    if set(dev.calibration.keys()) != expected_motors:
        print(
            f"[FAIL] {role}: calibration file joints {sorted(dev.calibration)} != configured joints {sorted(expected_motors)}"
        )
        return False

    dev.bus.connect()
    try:
        diffs = format_diffs(dev.calibration, dev.bus.read_calibration())
        print(f"=== {role} ({dev.id}) -> {dev.calibration_fpath} ===")
        if not diffs:
            print("  [OK] All servo EEPROM calibration registers match the file.")
            return True

        print("  [DIFF] Servo EEPROM differs from calibration file (offset/min/max):")
        for d in diffs:
            print("    " + d)
        if check_only:
            return False

        if not sys.stdin.isatty():
            raise SystemExit("Writing to servo EEPROM requires an interactive terminal.")
        print(f"\n  WARNING: Torque on {role} will turn OFF (arm goes limp!). Support the arm first.")
        if input("  Type 'write' + ENTER to write file values permanently to EEPROM: ").strip() != "write":
            print("  Skipped.")
            return False

        persist_and_verify_calibration(dev.bus, dev.calibration, lock_eeprom=True)
        backup_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dev.calibration_fpath, backup_file)
        print("  [OK] Written, locked (Lock=1), and verified by read-back.")
        return True
    finally:
        dev.bus.disconnect(disable_torque=False)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("target", choices=TARGETS)
    p.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    p.add_argument("--check", action="store_true", help="Read-only check; exit 1 if any mismatch")
    p.add_argument("--restore-backup", action="store_true", help="Copy backup JSON from config/calibration if cache missing")
    args = p.parse_args()

    cfg = load_bench_config(args.config)
    roles = (
        ["left-follower", "right-follower", "left-leader", "right-leader"]
        if args.target == "all"
        else [args.target]
    )

    all_ok = True
    for r in roles:
        ok = check_or_persist_one(cfg, r, check_only=args.check, restore_backup=args.restore_backup)
        all_ok = all_ok and ok

    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()

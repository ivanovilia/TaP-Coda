#!/usr/bin/env python3
"""Seed normalized joint limits in `config/robot.yaml` from follower calibration JSONs.

    python scripts/seed_safety_limits.py           # preview limits
    python scripts/seed_safety_limits.py --write   # write limits section to config/robot.yaml
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
import sys

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lerobot_robot_vla_arms.bench_config import (
    DEFAULT_CALIBRATION_BACKUP_DIR,
    DEFAULT_CONFIG_PATH,
    load_bench_config,
    update_yaml_section,
)
from lerobot_robot_vla_arms.safety import limits_from_calibration_file


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    p.add_argument("--margin-deg", type=float, default=0.0, help="Optional inward margin on body joints (deg)")
    p.add_argument("--base-pan-margin-deg", type=float, default=1.0, help="Inward safety margin on base_pan (default 1.0 deg)")
    p.add_argument("--write", action="store_true", help="Write computed limits into config/robot.yaml")
    args = p.parse_args()

    cfg = load_bench_config(args.config)
    combined_joints: dict[str, list[float]] = {}
    sources: dict[str, str] = {}

    for side, role, arm_spec in (
        ("left", "left_follower", cfg.left_follower),
        ("right", "right_follower", cfg.right_follower),
    ):
        cal_path = cfg.calibration_file_for(role)
        if not cal_path.is_file():
            fallback = DEFAULT_CALIBRATION_BACKUP_DIR / "robots" / "extended_so101_follower" / cal_path.name
            if fallback.is_file():
                cal_path = fallback
            else:
                print(f"[WARN] Skipping {role}: calibration file not found at {cal_path}")
                continue

        margins = {j: args.margin_deg for j in arm_spec.joint_names(use_degrees=cfg.use_degrees)}
        margins[arm_spec.base_pan_name] = args.base_pan_margin_deg
        for g in arm_spec.gripper_motors:
            margins[g] = 0.0
        for ft in arm_spec.full_turn_motors:
            margins[ft] = 0.0

        arm_limits = limits_from_calibration_file(
            cal_path,
            use_degrees=cfg.use_degrees,
            gripper_motors=set(arm_spec.gripper_motors),
            margins=margins,
        )
        sources[role] = str(cal_path)
        for j, (lo, hi) in arm_limits.items():
            combined_joints[f"{side}_{j}"] = [lo, hi]
            # Also store unprefixed key if not set yet (handy when testing a single arm)
            if j not in combined_joints:
                combined_joints[j] = [lo, hi]

    if not combined_joints:
        raise SystemExit("No follower calibration files found yet. Run `python scripts/calibrate.py` first.")

    section = {
        "units": "degrees" if cfg.use_degrees else "range_m100_100",
        "seeded": date.today().isoformat(),
        "sources": sources,
        "joints": combined_joints,
    }
    print(yaml.safe_dump({"limits": section}, sort_keys=False))
    if args.write:
        update_yaml_section(cfg.path, "limits", section)
        print(f"[OK] Wrote {len(combined_joints)} joint limits to {cfg.path}")


if __name__ == "__main__":
    main()

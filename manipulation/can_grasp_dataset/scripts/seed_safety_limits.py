"""Seed joint safety limits in an arm YAML config from its LeRobot follower calibration JSON.

Examples:
    python scripts/seed_safety_limits.py --arm right          # dry-run
    python scripts/seed_safety_limits.py --arm right --write  # writes to config/arm_right.yaml
    python scripts/seed_safety_limits.py --arm left  --write  # writes to config/arm_left.yaml
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import yaml

from vla_can_grasp.config import (
    DEFAULT_CALIBRATION_BACKUP_DIR,
    JOINTS,
    config_path_for_arm,
    resolve_path,
    update_section,
)
from vla_can_grasp.safety import limits_from_calibration

DEFAULT_MARGINS = {j: 0.0 for j in JOINTS}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--arm", choices=["left", "right"], default="right")
    p.add_argument("--config", help="explicit YAML config path (overrides --arm)")
    p.add_argument("--write", action="store_true", help="write limits to the config file")
    args = p.parse_args()

    cfg_path = Path(args.config) if args.config else config_path_for_arm(args.arm)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    devices = raw["devices"]
    use_degrees = devices["use_degrees"]
    calib_dir = resolve_path(devices["calibration_dir"])
    follower_id = devices["follower"]["id"]
    calib_path = None
    for sub in (Path("robots") / "extended_so101_follower", Path("robots") / "so_follower"):
        for base_dir in (calib_dir, DEFAULT_CALIBRATION_BACKUP_DIR):
            cand = base_dir / sub / f"{follower_id}.json"
            if cand.is_file():
                calib_path = cand
                break
        if calib_path is not None:
            break
    if calib_path is None:
        raise SystemExit(
            f"Follower calibration not found for id={follower_id!r} under {calib_dir}.\n"
            "Calibrate the follower arm with `lerobot-calibrate` first."
        )

    try:
        source_str = "~/" + calib_path.relative_to(Path.home()).as_posix()
    except ValueError:
        source_str = calib_path.as_posix()

    limits = limits_from_calibration(calib_path, use_degrees, DEFAULT_MARGINS)
    section = {
        "units": "degrees" if use_degrees else "range_m100_100",
        "source": source_str,
        "seeded": date.today().isoformat(),
        "margins": DEFAULT_MARGINS,
        "joints": {j: list(limits[j]) for j in JOINTS},
    }

    print(f"From {calib_path}:")
    for j in JOINTS:
        lo, hi = limits[j]
        print(f"  {j:14s} [{lo:8.2f}, {hi:8.2f}]   margin {DEFAULT_MARGINS[j]}")
    if args.write:
        update_section(cfg_path, "limits", section)
        print(f"Wrote limits to {cfg_path}")
    else:
        print("Dry run. Pass --write to write these to the config.")


if __name__ == "__main__":
    main()

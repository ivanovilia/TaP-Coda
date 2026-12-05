#!/usr/bin/env python3
"""Calibrate ONLY the two 7-DOF follower arms (or optional 6-DOF stock master) via standard `lerobot-calibrate`.

Saves the follower calibrations directly into the standard permanent LeRobot paths:
  - ~/.cache/huggingface/lerobot/calibration/robots/extended_so101_follower/vla_follower_left.json
  - ~/.cache/huggingface/lerobot/calibration/robots/extended_so101_follower/vla_follower_right.json
(and backs them up to `config/calibration/` + updates safety limits in `config/robot.yaml`).

Examples:
    # Calibrate left follower, then right follower (one arm at a time — default `both`):
    ./run.sh tmp-calibrate both
    ./run.sh tmp-calibrate left
    ./run.sh tmp-calibrate right

    # Re-calibrate ONLY base_pan (ID 7) on right follower, keeping joints 1..6:
    ./run.sh tmp-calibrate right --calibrate-motors base_pan

    # Optional: calibrate the single 6-DOF stock master (`so101_leader`, IDs 1..6) if needed:
    ./run.sh tmp-calibrate master
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

TMP_DIR = Path(__file__).resolve().parent
REPO_ROOT = TMP_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lerobot_robot_vla_arms.bench_config import (
    DEFAULT_CALIBRATION_BACKUP_DIR,
    DEFAULT_CONFIG_PATH,
    DEFAULT_HF_CALIBRATION_DIR,
    resolve_path,
)
from tmp_single_master.make_tmp_configs import (
    DEFAULT_TMP_CFG,
    DEFAULT_TMP_OUT,
    generate_tmp_lerobot_configs,
    load_tmp_yaml,
)


def _json_list(csv_str: str) -> str:
    return json.dumps([x.strip() for x in csv_str.split(",") if x.strip() and x.strip().lower() != "none"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "target",
        nargs="?",
        default="both",
        choices=("left", "right", "both", "master"),
        help="Which follower arm(s) to calibrate (`both` = left then right; `master` = 6-DOF stock master)",
    )
    p.add_argument("--config", default=str(DEFAULT_TMP_CFG))
    p.add_argument("--port", help="Override serial port (single target only)")
    p.add_argument("--base-pan-id", type=int, help="Override base_pan ID (default: 7)")
    p.add_argument("--calibrate-motors", metavar="M1,M2", help="Calibrate only specific motor(s), e.g. base_pan")
    p.add_argument("--inverted-motors", metavar="M1,M2", help="Invert motor direction (drive_mode=1)")
    p.add_argument("--dry-run", action="store_true", help="Print standard lerobot-calibrate command(s) and exit")
    args, extra = p.parse_known_args()

    cfg_path = resolve_path(args.config)
    raw = load_tmp_yaml(cfg_path)
    generate_tmp_lerobot_configs(cfg_path, DEFAULT_TMP_OUT)

    bin_path = shutil.which("lerobot-calibrate")
    base_cmd = [bin_path] if bin_path else [sys.executable, "-m", "lerobot.scripts.lerobot_calibrate"]

    if args.target == "both":
        steps = [
            ("left", "calibrate_left_follower.yaml", "robot"),
            ("right", "calibrate_right_follower.yaml", "robot"),
        ]
    elif args.target in ("left", "right"):
        steps = [(args.target, f"calibrate_{args.target}_follower.yaml", "robot")]
    else:
        steps = [("master", "calibrate_stock_master.yaml", "teleop")]

    if args.port and len(steps) > 1:
        raise SystemExit("--port can only be used with a single target (`left`, `right`, or `master`).")

    cal_root = resolve_path(raw.get("calibration_dir", str(DEFAULT_HF_CALIBRATION_DIR)))
    calibrated_followers = False

    for step_name, yaml_name, prefix in steps:
        cmd = [*base_cmd, f"--config_path={DEFAULT_TMP_OUT / yaml_name}"]
        if args.port:
            cmd.append(f"--{prefix}.port={args.port}")
        if prefix == "robot":
            if args.base_pan_id is not None:
                cmd.append(f"--robot.base_pan_id={args.base_pan_id}")
            if args.calibrate_motors is not None:
                cmd.append(f"--robot.calibrate_motors={_json_list(args.calibrate_motors)}")
            if args.inverted_motors is not None:
                cmd.append(f"--robot.inverted_motors={_json_list(args.inverted_motors)}")
        cmd.extend(extra)

        print(f"\n>>> [{step_name.upper()}] Running: {' '.join(cmd)}")
        if args.dry_run:
            continue
        if not sys.stdin.isatty():
            raise SystemExit("Calibration requires an interactive terminal (`ssh -t robot-pc`).")

        if step_name in ("left", "right") and len(steps) > 1:
            input(f"\nPrepare {step_name.upper()} follower arm (support it by hand) and press ENTER to start...")

        subprocess.run(cmd, check=True)

        if step_name in ("left", "right"):
            calibrated_followers = True
            arm_id = str(((raw.get("followers") or {}).get(step_name) or {}).get("id", f"vla_follower_{step_name}"))
            src = cal_root / "robots" / "extended_so101_follower" / f"{arm_id}.json"
            if src.is_file():
                dst_dir = DEFAULT_CALIBRATION_BACKUP_DIR / "robots" / "extended_so101_follower"
                dst_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst_dir / src.name)
                print(f"[OK] Backed up {src} -> {dst_dir / src.name}")

    if calibrated_followers and not args.dry_run and DEFAULT_CONFIG_PATH.is_file():
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "seed_safety_limits.py"), "--write"],
            check=False,
        )


if __name__ == "__main__":
    main()

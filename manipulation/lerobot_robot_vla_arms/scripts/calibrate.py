#!/usr/bin/env python3
"""Run standard LeRobot calibration (`lerobot-calibrate`) for our 2-arm 7-DOF robot.

Supports calibrating one arm at a time (recommended physically!), bimanual pairs, or all 4 arms,
and forwards any runtime configuration changes directly to standard `lerobot-calibrate`.
After calibration, backs up the generated JSON into `config/calibration/` and updates `limits:`
in `config/robot.yaml`.

Examples:
    # Recommended: calibrate one arm at a time via standard lerobot-calibrate:
    python scripts/calibrate.py left-follower
    python scripts/calibrate.py right-follower
    python scripts/calibrate.py left-leader
    python scripts/calibrate.py right-leader

    # Or calibrate both followers / both leaders in a single bimanual lerobot-calibrate session:
    python scripts/calibrate.py followers
    python scripts/calibrate.py leaders

    # Re-calibrate ONLY base_pan (ID 7) on left-follower, keeping joints 1..6 from existing file:
    python scripts/calibrate.py left-follower --calibrate-motors base_pan

    # Customize configuration on the fly (e.g. invert base_pan or custom motor ID):
    python scripts/calibrate.py right-follower --inverted-motors base_pan
    python scripts/calibrate.py left-follower --base-pan-id 7 --extra-motor wrist_yaw=8

    # Dry-run: print exact standard `lerobot-calibrate` command without touching hardware:
    python scripts/calibrate.py all --dry-run
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lerobot_robot_vla_arms.bench_config import (
    DEFAULT_CALIBRATION_BACKUP_DIR,
    DEFAULT_CONFIG_PATH,
    DEFAULT_LEROBOT_CONFIG_DIR,
    load_bench_config,
    resolve_path,
)

TARGETS = (
    "left-follower",
    "right-follower",
    "left-leader",
    "right-leader",
    "followers",
    "leaders",
    "all",
)


def _json_list(csv_str: str) -> str:
    items = [x.strip() for x in csv_str.split(",") if x.strip() and x.strip().lower() != "none"]
    return json.dumps(items)


def _json_int_dict(kv_items: list[str]) -> str:
    out: dict[str, int] = {}
    for item in kv_items:
        if "=" not in item:
            raise SystemExit(f"Expected NAME=ID, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = int(v.strip())
    return json.dumps(out)


def _single_override_flags(prefix: str, args: argparse.Namespace) -> list[str]:
    flags: list[str] = []
    if args.port:
        flags.append(f"--{prefix}.port={args.port}")
    if args.id:
        flags.append(f"--{prefix}.id={args.id}")
    if args.include_base_pan is not None:
        flags.append(f"--{prefix}.include_base_pan={'true' if args.include_base_pan else 'false'}")
    if args.base_pan_id is not None:
        flags.append(f"--{prefix}.base_pan_id={args.base_pan_id}")
    if args.base_pan_name is not None:
        flags.append(f"--{prefix}.base_pan_name={args.base_pan_name}")
    if args.calibrate_motors is not None:
        flags.append(f"--{prefix}.calibrate_motors={_json_list(args.calibrate_motors)}")
    if args.inverted_motors is not None:
        flags.append(f"--{prefix}.inverted_motors={_json_list(args.inverted_motors)}")
    if args.full_turn_motors is not None:
        flags.append(f"--{prefix}.full_turn_motors={_json_list(args.full_turn_motors)}")
    if args.extra_motor:
        flags.append(f"--{prefix}.extra_motors={_json_int_dict(args.extra_motor)}")
    if args.motor_id:
        flags.append(f"--{prefix}.motor_id_overrides={_json_int_dict(args.motor_id)}")
    return flags


def _bimanual_override_flags(prefix: str, args: argparse.Namespace) -> list[str]:
    if args.port or args.id:
        raise SystemExit("--port and --id apply only to single-arm targets (e.g. left-follower).")
    flags: list[str] = []
    for sub in (f"{prefix}.left_arm_config", f"{prefix}.right_arm_config"):
        flags.extend(_single_override_flags(sub, args))
    return flags


def backup_calibration_files(cfg_path: Path, roles: list[str]) -> None:
    cfg = load_bench_config(cfg_path)
    for role in roles:
        src = cfg.calibration_file_for(role)
        if not src.is_file():
            continue
        kind = "robots/extended_so101_follower" if "follower" in role else "teleoperators/extended_so101_leader"
        dst_dir = DEFAULT_CALIBRATION_BACKUP_DIR / kind
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / src.name
        shutil.copy2(src, dst)
        print(f"[OK] Backed up {src} -> {dst}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("target", choices=TARGETS, help="Which arm(s) to calibrate via standard lerobot-calibrate")
    p.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to config/robot.yaml")
    p.add_argument("--dry-run", action="store_true", help="Print standard lerobot-calibrate command(s) and exit")

    p.add_argument("--port", help="Override serial port (single-arm target only)")
    p.add_argument("--id", help="Override calibration ID (single-arm target only)")

    base_grp = p.add_mutually_exclusive_group()
    base_grp.add_argument("--include-base-pan", dest="include_base_pan", action="store_true", default=None)
    base_grp.add_argument("--no-base-pan", dest="include_base_pan", action="store_false")
    p.add_argument("--base-pan-id", type=int, help="Override base_pan bus ID")
    p.add_argument("--base-pan-name", help="Override base_pan joint name")
    p.add_argument("--calibrate-motors", metavar="M1,M2", help="Calibrate only specific motor(s), e.g. base_pan")
    p.add_argument("--inverted-motors", metavar="M1,M2", help="Invert direction (drive_mode=1) for motor(s)")
    p.add_argument("--full-turn-motors", metavar="M1,M2", help="Full-turn 0..4095 motor(s), default wrist_roll")
    p.add_argument("--extra-motor", action="append", metavar="NAME=ID", help="Append extra motor(s) to chain")
    p.add_argument("--motor-id", action="append", metavar="NAME=ID", help="Override existing motor ID(s)")
    args, passthrough = p.parse_known_args()

    cfg_path = resolve_path(args.config)
    # Ensure config/lerobot/*.yaml is fresh from config/robot.yaml
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "make_lerobot_config.py"), "--config", str(cfg_path)],
        check=True,
        stdout=subprocess.DEVNULL if args.dry_run else None,
    )

    lerobot_calibrate_bin = shutil.which("lerobot-calibrate")
    base_cmd = [lerobot_calibrate_bin] if lerobot_calibrate_bin else [sys.executable, "-m", "lerobot.scripts.lerobot_calibrate"]

    plan_map: dict[str, list[tuple[str, str, bool, list[str]]]] = {
        "left-follower": [("calibrate_left_follower.yaml", "robot", False, ["left_follower"])],
        "right-follower": [("calibrate_right_follower.yaml", "robot", False, ["right_follower"])],
        "left-leader": [("calibrate_left_leader.yaml", "teleop", False, ["left_leader"])],
        "right-leader": [("calibrate_right_leader.yaml", "teleop", False, ["right_leader"])],
        "followers": [("calibrate_bimanual_follower.yaml", "robot", True, ["left_follower", "right_follower"])],
        "leaders": [("calibrate_bimanual_leader.yaml", "teleop", True, ["left_leader", "right_leader"])],
        "all": [
            ("calibrate_left_follower.yaml", "robot", False, ["left_follower"]),
            ("calibrate_right_follower.yaml", "robot", False, ["right_follower"]),
            ("calibrate_left_leader.yaml", "teleop", False, ["left_leader"]),
            ("calibrate_right_leader.yaml", "teleop", False, ["right_leader"]),
        ],
    }

    steps = plan_map[args.target]
    touched_followers = False

    for yaml_name, prefix, is_bimanual, roles in steps:
        lr_cfg = DEFAULT_LEROBOT_CONFIG_DIR / yaml_name
        overrides = (
            _bimanual_override_flags(prefix, args)
            if is_bimanual
            else _single_override_flags(prefix, args)
        )
        cmd = [*base_cmd, f"--config_path={lr_cfg}", *overrides, *passthrough]
        print("\n>>> Running:", " ".join(cmd))
        if args.dry_run:
            continue
        if not sys.stdin.isatty():
            raise SystemExit("Calibration requires an interactive terminal (SSH with `ssh -t robot-pc` or local terminal).")
        subprocess.run(cmd, check=True)
        backup_calibration_files(cfg_path, roles)
        if any("follower" in r for r in roles):
            touched_followers = True

    if touched_followers and not args.dry_run:
        print("\n>>> Updating follower safety limits in", cfg_path)
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "seed_safety_limits.py"),
                "--config",
                str(cfg_path),
                "--write",
            ],
            check=False,
        )


if __name__ == "__main__":
    main()

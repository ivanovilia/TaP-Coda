#!/usr/bin/env python3
"""Generate temporary standard LeRobot draccus configs for (1x 6-DOF master + 2x 7-DOF followers).

Generates in `tmp_single_master/lerobot_configs/`:
  - calibrate_left_follower.yaml      (extended_so101_follower, 7 DOF)
  - calibrate_right_follower.yaml     (extended_so101_follower, 7 DOF)
  - calibrate_both_followers.yaml     (bi_extended_so101_follower, 14 DOF — followers only)
  - calibrate_stock_master.yaml       (so101_leader, 6 DOF — optional if master needs recalibration)
  - teleoperate_left_mapped.yaml      (extended_so101_follower + mapped_stock_so101_leader)
  - teleoperate_right_mapped.yaml     (extended_so101_follower + mapped_stock_so101_leader)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import draccus
import yaml

TMP_DIR = Path(__file__).resolve().parent
REPO_ROOT = TMP_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import lerobot_robot_vla_arms  # noqa: F401
from lerobot.scripts.lerobot_calibrate import CalibrateConfig
from lerobot.scripts.lerobot_teleoperate import TeleoperateConfig
from lerobot.teleoperators.so_leader import SOLeaderTeleopConfig

from lerobot_robot_vla_arms import (
    BiExtendedSOFollowerConfig,
    ExtendedSOFollowerBaseConfig,
    ExtendedSOFollowerConfig,
    MappedStockSOLeaderConfig,
)
from lerobot_robot_vla_arms.bench_config import DEFAULT_HF_CALIBRATION_DIR, resolve_path

DEFAULT_TMP_CFG = TMP_DIR / "config_single_master.yaml"
DEFAULT_TMP_OUT = TMP_DIR / "lerobot_configs"


def load_tmp_yaml(path: str | Path = DEFAULT_TMP_CFG) -> dict[str, Any]:
    p = resolve_path(path)
    if not p.is_file():
        raise SystemExit(f"Temporary config not found: {p}")
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def build_follower_base_from_tmp(raw: dict[str, Any], side: str) -> ExtendedSOFollowerBaseConfig:
    common = (raw.get("followers") or {}).get("common") or {}
    arm = (raw.get("followers") or {}).get(side) or {}
    merged = {**common, **arm}
    return ExtendedSOFollowerBaseConfig(
        arm_id=str(merged["id"]),
        port=str(merged["port"]),
        use_degrees=bool(raw.get("use_degrees", True)),
        include_base_pan=bool(merged.get("include_base_pan", True)),
        base_pan_name=str(merged.get("base_pan_name", "base_pan")),
        base_pan_id=int(merged.get("base_pan_id", 7)),
        full_turn_motors=list(merged.get("full_turn_motors") or ["wrist_roll"]),
        inverted_motors=list(merged.get("inverted_motors") or []),
        position_p_coefficient=int(merged.get("position_p_coefficient", 16)),
        position_i_coefficient=int(merged.get("position_i_coefficient", 0)),
        position_d_coefficient=int(merged.get("position_d_coefficient", 32)),
        base_pan_p_coefficient=int(merged.get("base_pan_p_coefficient", 12)),
        base_pan_i_coefficient=int(merged.get("base_pan_i_coefficient", 0)),
        base_pan_d_coefficient=int(merged.get("base_pan_d_coefficient", 32)),
        base_pan_acceleration=(
            None if merged.get("base_pan_acceleration") is None else int(merged["base_pan_acceleration"])
        ),
        base_pan_max_velocity=(
            None if merged.get("base_pan_max_velocity") is None else int(merged["base_pan_max_velocity"])
        ),
        base_pan_dead_zone=(
            None if merged.get("base_pan_dead_zone") is None else int(merged["base_pan_dead_zone"])
        ),
    )


def build_single_follower_from_tmp(raw: dict[str, Any], side: str) -> ExtendedSOFollowerConfig:
    base = build_follower_base_from_tmp(raw, side)
    cal_root = resolve_path(raw.get("calibration_dir", "~/.cache/huggingface/lerobot/calibration"))
    cal_arg = (
        None
        if cal_root.resolve() == DEFAULT_HF_CALIBRATION_DIR.resolve()
        else cal_root / "robots" / "extended_so101_follower"
    )
    fields = {k: v for k, v in base.__dict__.items()}
    return ExtendedSOFollowerConfig(id=base.arm_id, calibration_dir=cal_arg, **fields)


def build_mapped_leader_from_tmp(raw: dict[str, Any], side: str) -> MappedStockSOLeaderConfig:
    master = raw.get("master") or {}
    arm = (raw.get("followers") or {}).get(side) or {}
    common = (raw.get("followers") or {}).get("common") or {}
    lock_spec = arm.get("lock_shoulder_pan", "hold")
    locked_deg = 0.0 if str(lock_spec).lower() == "hold" else float(lock_spec)
    cal_root = resolve_path(raw.get("calibration_dir", "~/.cache/huggingface/lerobot/calibration"))
    cal_arg = (
        None
        if cal_root.resolve() == DEFAULT_HF_CALIBRATION_DIR.resolve()
        else cal_root / "teleoperators" / "so_leader"
    )
    return MappedStockSOLeaderConfig(
        id=str(master.get("id", "my_leader")),
        calibration_dir=cal_arg,
        port=str(master["port"]),
        use_degrees=bool(raw.get("use_degrees", True)),
        num_read_retries=int(master.get("num_read_retries", 2)),
        target_base_pan_name=str(common.get("base_pan_name", "base_pan")),
        locked_joint_name="shoulder_pan",
        locked_joint_pos=locked_deg,
        invert_base_pan=bool(arm.get("invert_base_from_master", False)),
        base_pan_scale=float(arm.get("base_pan_scale", 1.0)),
        base_pan_offset=float(arm.get("base_pan_offset_deg", 0.0)),
    )


def generate_tmp_lerobot_configs(
    cfg_path: Path = DEFAULT_TMP_CFG, out_dir: Path = DEFAULT_TMP_OUT
) -> list[tuple[str, Path]]:
    raw = load_tmp_yaml(cfg_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    fps = int((raw.get("control") or {}).get("fps", 30))
    master = raw.get("master") or {}

    left_f = build_single_follower_from_tmp(raw, "left")
    right_f = build_single_follower_from_tmp(raw, "right")
    bi_f = BiExtendedSOFollowerConfig(
        id="vla_follower",
        calibration_dir=None,
        left_arm_config=build_follower_base_from_tmp(raw, "left"),
        right_arm_config=build_follower_base_from_tmp(raw, "right"),
    )
    stock_master = SOLeaderTeleopConfig(
        id=str(master.get("id", "my_leader")),
        port=str(master["port"]),
        use_degrees=bool(raw.get("use_degrees", True)),
        num_read_retries=int(master.get("num_read_retries", 2)),
    )

    specs: list[tuple[str, type, object]] = [
        ("calibrate_left_follower.yaml", CalibrateConfig, CalibrateConfig(robot=left_f)),
        ("calibrate_right_follower.yaml", CalibrateConfig, CalibrateConfig(robot=right_f)),
        ("calibrate_both_followers.yaml", CalibrateConfig, CalibrateConfig(robot=bi_f)),
        ("calibrate_stock_master.yaml", CalibrateConfig, CalibrateConfig(teleop=stock_master)),
        (
            "teleoperate_left_mapped.yaml",
            TeleoperateConfig,
            TeleoperateConfig(
                robot=left_f,
                teleop=build_mapped_leader_from_tmp(raw, "left"),
                fps=fps,
                display_data=False,
            ),
        ),
        (
            "teleoperate_right_mapped.yaml",
            TeleoperateConfig,
            TeleoperateConfig(
                robot=right_f,
                teleop=build_mapped_leader_from_tmp(raw, "right"),
                fps=fps,
                display_data=False,
            ),
        ),
    ]

    written: list[tuple[str, Path]] = []
    for fname, cls, obj in specs:
        target = out_dir / fname
        dumped = draccus.dump(obj)
        header = (
            f"# Temporary config generated from {cfg_path.name}\n"
            f"# Standard CLI: lerobot-{fname.split('_')[0]} --config_path={target}\n"
        )
        target.write_text(header + dumped, encoding="utf-8")
        draccus.parse(cls, config_path=target, args=[])
        written.append((fname, target))
    return written


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default=str(DEFAULT_TMP_CFG))
    p.add_argument("--out-dir", default=str(DEFAULT_TMP_OUT))
    args = p.parse_args()

    written = generate_tmp_lerobot_configs(resolve_path(args.config), resolve_path(args.out_dir))
    print(f"[OK] Generated {len(written)} temporary LeRobot configs in {args.out_dir}:")
    for name, path in written:
        print(f"  - {name:32s} -> {path}")


if __name__ == "__main__":
    main()

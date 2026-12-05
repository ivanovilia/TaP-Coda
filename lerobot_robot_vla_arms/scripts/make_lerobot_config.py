#!/usr/bin/env python3
"""Generate (and optionally modify) standard LeRobot draccus configs for VLA_Bot.

Examples:
    # Regenerate all standard LeRobot YAML configs from config/robot.yaml:
    python scripts/make_lerobot_config.py

    # Change ports or +1 DOF / PID configuration, save to config/robot.yaml, and regenerate:
    python scripts/make_lerobot_config.py --save-yaml \
        --left-follower-port /dev/serial/by-id/usb-1a86_USB_Single_Serial_5A7A015777-if00 \
        --right-follower-port /dev/serial/by-id/usb-1a86_USB_Single_Serial_5B7B014664-if00 \
        --base-pan-id 7 --base-pan-p 12 --base-pan-d 32 --base-pan-accel 30

    # Customize motor topology (e.g. invert right base_pan or add an 8th motor):
    python scripts/make_lerobot_config.py --right-follower-inverted base_pan --save-yaml
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import draccus
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import lerobot_robot_vla_arms  # noqa: F401 — registers subclasses with RobotConfig/TeleoperatorConfig
from lerobot.scripts.lerobot_calibrate import CalibrateConfig
from lerobot.scripts.lerobot_record import DatasetRecordConfig, RecordConfig
from lerobot.scripts.lerobot_teleoperate import TeleoperateConfig

from lerobot_robot_vla_arms.bench_config import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_LEROBOT_CONFIG_DIR,
    load_bench_config,
    resolve_path,
)


def _parse_kv_ints(items: list[str] | None) -> dict[str, int]:
    out: dict[str, int] = {}
    for raw in items or []:
        if "=" not in raw:
            raise SystemExit(f"Expected NAME=ID, got {raw!r}")
        k, v = raw.split("=", 1)
        out[k.strip()] = int(v.strip())
    return out


def _csv_list(val: str | None) -> list[str] | None:
    if val is None:
        return None
    val = val.strip()
    if not val or val.lower() == "none":
        return []
    return [x.strip() for x in val.split(",") if x.strip()]


def apply_overrides_to_raw_yaml(raw: dict, args: argparse.Namespace) -> dict:
    motor_def = raw.setdefault("motor_defaults", {})
    devices = raw.setdefault("devices", {})

    if args.include_base_pan is not None:
        motor_def["include_base_pan"] = args.include_base_pan
    if args.base_pan_name is not None:
        motor_def["base_pan_name"] = args.base_pan_name
    if args.base_pan_id is not None:
        motor_def["base_pan_id"] = args.base_pan_id
    if args.extra_motor:
        em = dict(motor_def.get("extra_motors") or {})
        em.update(_parse_kv_ints(args.extra_motor))
        motor_def["extra_motors"] = em
    if args.motor_id:
        ov = dict(motor_def.get("motor_id_overrides") or {})
        ov.update(_parse_kv_ints(args.motor_id))
        motor_def["motor_id_overrides"] = ov
    if args.disable_motors is not None:
        motor_def["disabled_motors"] = _csv_list(args.disable_motors)
    if args.full_turn_motors is not None:
        motor_def["full_turn_motors"] = _csv_list(args.full_turn_motors)

    if args.base_pan_p is not None:
        motor_def["base_pan_p_coefficient"] = args.base_pan_p
    if args.base_pan_i is not None:
        motor_def["base_pan_i_coefficient"] = args.base_pan_i
    if args.base_pan_d is not None:
        motor_def["base_pan_d_coefficient"] = args.base_pan_d
    if args.base_pan_accel is not None:
        motor_def["base_pan_acceleration"] = None if args.base_pan_accel < 0 else args.base_pan_accel
    if args.base_pan_max_vel is not None:
        motor_def["base_pan_max_velocity"] = None if args.base_pan_max_vel < 0 else args.base_pan_max_vel
    if args.base_pan_dead_zone is not None:
        motor_def["base_pan_dead_zone"] = None if args.base_pan_dead_zone < 0 else args.base_pan_dead_zone

    if args.use_degrees is not None:
        devices["use_degrees"] = args.use_degrees

    port_overrides = {
        "left_follower": args.left_follower_port,
        "right_follower": args.right_follower_port,
        "left_leader": args.left_leader_port,
        "right_leader": args.right_leader_port,
    }
    id_overrides = {
        "left_follower": args.left_follower_id,
        "right_follower": args.right_follower_id,
        "left_leader": args.left_leader_id,
        "right_leader": args.right_leader_id,
    }
    inv_overrides = {
        "left_follower": _csv_list(args.left_follower_inverted),
        "right_follower": _csv_list(args.right_follower_inverted),
        "left_leader": _csv_list(args.left_leader_inverted),
        "right_leader": _csv_list(args.right_leader_inverted),
    }

    for role in ("left_follower", "right_follower", "left_leader", "right_leader"):
        sec = devices.setdefault(role, {})
        if port_overrides[role] is not None:
            sec["port"] = port_overrides[role]
        if id_overrides[role] is not None:
            sec["id"] = id_overrides[role]
        if inv_overrides[role] is not None:
            sec["inverted_motors"] = inv_overrides[role]

    feeds = raw.setdefault("cameras", {}).setdefault("feeds", {})
    for cam_key in args.enable_camera or []:
        if cam_key not in feeds:
            raise SystemExit(f"Unknown camera '{cam_key}'; configured cameras: {sorted(feeds)}")
        feeds[cam_key]["enabled"] = True
    for cam_key in args.disable_camera or []:
        if cam_key not in feeds:
            raise SystemExit(f"Unknown camera '{cam_key}'; configured cameras: {sorted(feeds)}")
        feeds[cam_key]["enabled"] = False
    for item in args.camera_depth or []:
        cam_key, _, val = item.partition("=")
        if cam_key not in feeds:
            raise SystemExit(f"Unknown camera '{cam_key}'; configured cameras: {sorted(feeds)}")
        if feeds[cam_key].get("backend", "opencv") != "realsense":
            raise SystemExit(f"Camera '{cam_key}' is not a RealSense; depth is only available on backend: realsense")
        feeds[cam_key]["use_depth"] = val.strip().lower() in ("1", "on", "true", "yes")

    return raw


def _plain(value):
    """Enums -> their value, Paths -> str (draccus.dump would emit !!python/object tags for the
    camera ColorMode / Cv2Rotation / Cv2Backends enums, which yaml.safe_load cannot read back)."""
    import enum
    from pathlib import PurePath

    if isinstance(value, enum.Enum):
        return _plain(value.value)
    if isinstance(value, PurePath):
        return str(value)
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def dump_config_yaml(obj) -> str:
    return yaml.safe_dump(_plain(draccus.encode(obj)), sort_keys=False, allow_unicode=True)


def generate_lerobot_configs(cfg_path: Path, out_dir: Path) -> list[tuple[str, Path]]:
    cfg = load_bench_config(cfg_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = cfg.dataset
    ds_root = str(resolve_path(ds.get("root", "~/datasets/vla_bimanual_tasks")))

    specs: list[tuple[str, type, object]] = [
        (
            "calibrate_left_follower.yaml",
            CalibrateConfig,
            CalibrateConfig(robot=cfg.to_single_follower_config("left", include_cameras=False)),
        ),
        (
            "calibrate_right_follower.yaml",
            CalibrateConfig,
            CalibrateConfig(robot=cfg.to_single_follower_config("right", include_cameras=False)),
        ),
        (
            "calibrate_bimanual_follower.yaml",
            CalibrateConfig,
            CalibrateConfig(robot=cfg.to_bimanual_follower_config(include_cameras=False)),
        ),
        (
            "calibrate_left_leader.yaml",
            CalibrateConfig,
            CalibrateConfig(teleop=cfg.to_single_leader_config("left")),
        ),
        (
            "calibrate_right_leader.yaml",
            CalibrateConfig,
            CalibrateConfig(teleop=cfg.to_single_leader_config("right")),
        ),
        (
            "calibrate_bimanual_leader.yaml",
            CalibrateConfig,
            CalibrateConfig(teleop=cfg.to_bimanual_leader_config()),
        ),
        (
            "teleoperate_bimanual.yaml",
            TeleoperateConfig,
            TeleoperateConfig(
                robot=cfg.to_bimanual_follower_config(include_cameras=True),
                teleop=cfg.to_bimanual_leader_config(),
                fps=cfg.fps,
                display_data=False,
            ),
        ),
        (
            "teleoperate_left.yaml",
            TeleoperateConfig,
            TeleoperateConfig(
                robot=cfg.to_single_follower_config("left", include_cameras=True),
                teleop=cfg.to_single_leader_config("left"),
                fps=cfg.fps,
                display_data=False,
            ),
        ),
        (
            "teleoperate_right.yaml",
            TeleoperateConfig,
            TeleoperateConfig(
                robot=cfg.to_single_follower_config("right", include_cameras=True),
                teleop=cfg.to_single_leader_config("right"),
                fps=cfg.fps,
                display_data=False,
            ),
        ),
        (
            "record_bimanual.yaml",
            RecordConfig,
            RecordConfig(
                robot=cfg.to_bimanual_follower_config(include_cameras=True),
                teleop=cfg.to_bimanual_leader_config(),
                dataset=DatasetRecordConfig(
                    repo_id=str(ds.get("repo_id", "local/vla_bimanual_tasks")),
                    single_task=str(ds.get("single_task", "Manipulate the object with both arms")),
                    root=ds_root,
                    fps=int(ds.get("fps", cfg.fps)),
                    episode_time_s=int(ds.get("episode_time_s", 45)),
                    reset_time_s=int(ds.get("reset_time_s", 15)),
                    num_episodes=int(ds.get("num_episodes", 30)),
                    push_to_hub=bool(ds.get("push_to_hub", False)),
                ),
                display_data=False,
                play_sounds=False,
            ),
        ),
    ]

    written: list[tuple[str, Path]] = []
    for filename, cls, obj in specs:
        target = out_dir / filename
        dumped = dump_config_yaml(obj)
        header = (
            f"# Auto-generated by scripts/make_lerobot_config.py from {cfg_path.name}\n"
            f"# Usage: lerobot-{filename.split('_')[0]} --config_path={target}\n"
        )
        target.write_text(header + dumped, encoding="utf-8")
        # Round-trip parse verification with draccus
        draccus.parse(cls, config_path=target, args=[])
        written.append((filename, target))

    return written


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to config/robot.yaml")
    p.add_argument("--out-dir", default=str(DEFAULT_LEROBOT_CONFIG_DIR), help="Directory for generated LeRobot configs")
    p.add_argument("--save-yaml", action="store_true", help="Persist CLI overrides back into config/robot.yaml")

    g_ports = p.add_argument_group("Device ports & calibration IDs")
    g_ports.add_argument("--left-follower-port")
    g_ports.add_argument("--right-follower-port")
    g_ports.add_argument("--left-leader-port")
    g_ports.add_argument("--right-leader-port")
    g_ports.add_argument("--left-follower-id")
    g_ports.add_argument("--right-follower-id")
    g_ports.add_argument("--left-leader-id")
    g_ports.add_argument("--right-leader-id")

    g_motors = p.add_argument_group("Motor chain & calibration customization")
    base_grp = g_motors.add_mutually_exclusive_group()
    base_grp.add_argument("--include-base-pan", dest="include_base_pan", action="store_true", default=None)
    base_grp.add_argument("--no-base-pan", dest="include_base_pan", action="store_false")
    g_motors.add_argument("--base-pan-name", help="Joint name for +1 DOF motor (default: base_pan)")
    g_motors.add_argument("--base-pan-id", type=int, help="Bus ID for +1 DOF motor (default: 7)")
    g_motors.add_argument("--extra-motor", action="append", metavar="NAME=ID", help="Add extra motor(s) to chain")
    g_motors.add_argument("--motor-id", action="append", metavar="NAME=ID", help="Override motor bus ID(s)")
    g_motors.add_argument("--disable-motors", metavar="M1,M2", help="Comma-separated motors to exclude (or 'none')")
    g_motors.add_argument("--full-turn-motors", metavar="M1,M2", help="Comma-separated full-turn motors (default: wrist_roll)")
    g_motors.add_argument("--left-follower-inverted", metavar="M1,M2")
    g_motors.add_argument("--right-follower-inverted", metavar="M1,M2")
    g_motors.add_argument("--left-leader-inverted", metavar="M1,M2")
    g_motors.add_argument("--right-leader-inverted", metavar="M1,M2")

    deg_grp = g_motors.add_mutually_exclusive_group()
    deg_grp.add_argument("--use-degrees", dest="use_degrees", action="store_true", default=None)
    deg_grp.add_argument("--range-m100-100", dest="use_degrees", action="store_false")

    g_pid = p.add_argument_group("Follower base_pan PID & ramp tuning (-1 clears optional RAM registers)")
    g_pid.add_argument("--base-pan-p", type=int)
    g_pid.add_argument("--base-pan-i", type=int)
    g_pid.add_argument("--base-pan-d", type=int)
    g_pid.add_argument("--base-pan-accel", type=int)
    g_pid.add_argument("--base-pan-max-vel", type=int)
    g_pid.add_argument("--base-pan-dead-zone", type=int)

    g_cam = p.add_argument_group("Cameras")
    g_cam.add_argument("--enable-camera", action="append", metavar="KEY")
    g_cam.add_argument("--disable-camera", action="append", metavar="KEY")
    g_cam.add_argument("--camera-depth", action="append", metavar="KEY=on|off",
                       help="Enable/disable the RealSense depth stream, e.g. --camera-depth top=on")
    return p


def main() -> None:
    args = build_parser().parse_args()
    cfg_path = resolve_path(args.config)
    out_dir = resolve_path(args.out_dir)

    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    updated = apply_overrides_to_raw_yaml(raw, args)

    effective_cfg_path = cfg_path
    tmp_path: Path | None = None
    try:
        if args.save_yaml:
            backup = cfg_path.with_suffix(".yaml.bak")
            shutil.copy2(cfg_path, backup)
            cfg_path.write_text(yaml.safe_dump(updated, sort_keys=False, allow_unicode=True), encoding="utf-8")
            print(f"[OK] Updated {cfg_path} (backup at {backup.name})")
        else:
            tmp_path = cfg_path.with_suffix(".tmp_gen.yaml")
            tmp_path.write_text(yaml.safe_dump(updated, sort_keys=False, allow_unicode=True), encoding="utf-8")
            effective_cfg_path = tmp_path

        written = generate_lerobot_configs(effective_cfg_path, out_dir)
        cfg = load_bench_config(effective_cfg_path)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()

    print(f"[OK] Generated & draccus-validated {len(written)} standard LeRobot configs in {out_dir}:")
    for name, path in written:
        print(f"  - {name:34s} -> {path}")
    print(
        f"\nActive topology: left={cfg.left_follower.joint_names(use_degrees=cfg.use_degrees)} "
        f"({len(cfg.left_follower.joint_names(use_degrees=cfg.use_degrees))} DOF) | "
        f"right={cfg.right_follower.joint_names(use_degrees=cfg.use_degrees)} "
        f"({len(cfg.right_follower.joint_names(use_degrees=cfg.use_degrees))} DOF)"
    )


if __name__ == "__main__":
    main()

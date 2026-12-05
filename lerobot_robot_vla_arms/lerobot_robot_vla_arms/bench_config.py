"""Central YAML configuration loader/writer and LeRobot config builders for VLA_Bot."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from lerobot.cameras import CameraConfig, Cv2Rotation
from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.cameras.realsense import RealSenseCameraConfig

from .bi_extended_follower import BiExtendedSOFollowerConfig
from .bi_extended_leader import BiExtendedSOLeaderConfig
from .extended_follower import ExtendedSOFollowerBaseConfig, ExtendedSOFollowerConfig
from .extended_leader import ExtendedSOLeaderBaseConfig, ExtendedSOLeaderConfig
from .motor_spec import (
    BASE_PAN_ID,
    BASE_PAN_NAME,
    DEFAULT_FULL_TURN_MOTORS,
    DEFAULT_GRIPPER_MOTORS,
    build_motors_dict,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "robot.yaml"
DEFAULT_CALIBRATION_BACKUP_DIR = REPO_ROOT / "config" / "calibration"
DEFAULT_LEROBOT_CONFIG_DIR = REPO_ROOT / "config" / "lerobot"
DEFAULT_LOCK_SCRIPT = REPO_ROOT / "scripts" / "lock_cameras.sh"
DEFAULT_HF_CALIBRATION_DIR = Path("~/.cache/huggingface/lerobot/calibration").expanduser()


class ConfigError(RuntimeError):
    """Invalid or incomplete bench configuration."""


def resolve_path(raw: str | Path, *, base: Path = REPO_ROOT) -> Path:
    p = Path(os.path.expanduser(str(raw)))
    return p if p.is_absolute() else (base / p).resolve()


@dataclass
class ArmSpec:
    role: str  # left_follower | right_follower | left_leader | right_leader
    port: str
    id: str
    include_base_pan: bool = True
    base_pan_name: str = BASE_PAN_NAME
    base_pan_id: int = BASE_PAN_ID
    default_motor_model: str = "sts3215"
    motor_id_overrides: dict[str, int] = field(default_factory=dict)
    extra_motors: dict[str, int] = field(default_factory=dict)
    disabled_motors: list[str] = field(default_factory=list)
    motor_models: dict[str, str] = field(default_factory=dict)
    gripper_motors: list[str] = field(default_factory=lambda: list(DEFAULT_GRIPPER_MOTORS))
    full_turn_motors: list[str] = field(default_factory=lambda: list(DEFAULT_FULL_TURN_MOTORS))
    inverted_motors: list[str] = field(default_factory=list)
    # Follower-only tuning fields:
    disable_torque_on_disconnect: bool = True
    max_relative_target: float | dict[str, float] | None = None
    position_p_coefficient: int = 16
    position_i_coefficient: int = 0
    position_d_coefficient: int = 32
    base_pan_p_coefficient: int = 12
    base_pan_i_coefficient: int = 0
    base_pan_d_coefficient: int = 32
    base_pan_acceleration: int | None = 30
    base_pan_max_velocity: int | None = None
    base_pan_dead_zone: int | None = None
    num_read_retries: int = 2
    # Follower-only: rate-limit the very first commands after connect so the follower eases onto
    # the leader / policy target instead of jumping (applies to lerobot-record / -rollout too).
    connect_sync_speed: float | None = 60.0
    connect_sync_tolerance: float = 3.0

    def joint_names(self, *, use_degrees: bool = True) -> list[str]:
        return list(build_motors_dict(self, use_degrees=use_degrees).keys())


@dataclass
class CameraSpec:
    key: str
    enabled: bool = True
    backend: str = "opencv"  # opencv | realsense
    attach_to: str = "top"  # top | left | right
    path_or_serial: str = ""
    width: int = 640
    height: int = 480
    fps: int = 30
    fourcc: str | None = "MJPG"
    warmup_s: int = 2
    rotation: int = 0
    # RealSense only: also stream aligned-size uint16 depth (mm) as `<key>_depth`. Optional.
    use_depth: bool = False
    # RealSense only: manual colour sensor settings (None = leave camera auto/unchanged)
    exposure: int | None = None
    gain: int | None = None
    white_balance: int | None = None
    # Free-form note shown by scan/preview tools (e.g. "Intel RealSense D435i").
    model: str = ""

    def to_lerobot_config(self) -> CameraConfig:
        rot_map = {
            0: Cv2Rotation.NO_ROTATION,
            90: Cv2Rotation.ROTATE_90,
            180: Cv2Rotation.ROTATE_180,
            -90: Cv2Rotation.ROTATE_270,
            270: Cv2Rotation.ROTATE_270,
        }
        cv_rot = rot_map.get(int(self.rotation), Cv2Rotation.NO_ROTATION)
        if self.backend == "realsense":
            rs_kwargs: dict[str, Any] = {}
            for name in ("exposure", "gain", "white_balance"):
                val = getattr(self, name)
                if val is not None:
                    rs_kwargs[name] = int(val)
            return RealSenseCameraConfig(
                serial_number_or_name=str(self.path_or_serial),
                fps=int(self.fps),
                width=int(self.width),
                height=int(self.height),
                rotation=cv_rot,
                use_depth=bool(self.use_depth),
                warmup_s=int(self.warmup_s),
                **rs_kwargs,
            )
        if self.backend == "opencv":
            idx_or_path: int | Path
            if str(self.path_or_serial).isdigit():
                idx_or_path = int(self.path_or_serial)
            else:
                idx_or_path = Path(self.path_or_serial)
            return OpenCVCameraConfig(
                index_or_path=idx_or_path,
                width=int(self.width),
                height=int(self.height),
                fps=int(self.fps),
                fourcc=self.fourcc,
                warmup_s=int(self.warmup_s),
                rotation=cv_rot,
            )
        raise ConfigError(f"Unsupported camera backend '{self.backend}' for camera '{self.key}'")


@dataclass
class SafetySpec:
    max_velocity: dict[str, float]
    max_accel: dict[str, float]
    watchdog_ticks: int = 5
    limits: dict[str, tuple[float, float]] = field(default_factory=dict)
    # False = position limits + watchdog only (no per-tick velocity/acceleration clamp).
    rate_limit: bool = True


@dataclass
class BenchConfig:
    path: Path
    bimanual_follower_id: str
    bimanual_leader_id: str
    left_follower: ArmSpec
    right_follower: ArmSpec
    left_leader: ArmSpec
    right_leader: ArmSpec
    use_degrees: bool
    calibration_dir: Path
    camera_lock_script: Path
    cameras: dict[str, CameraSpec]
    fps: int
    sync_speed: float
    sync_tolerance: float
    safety: SafetySpec
    # Leader->follower teleop is mechanically safe at full leader speed on this robot, so by
    # default teleop/recording only enforces joint position limits (see safety.teleop_rate_limit).
    teleop_rate_limit: bool
    dataset: dict[str, Any]
    policy: dict[str, Any]

    def get_arm(self, role: str) -> ArmSpec:
        mapping = {
            "left_follower": self.left_follower,
            "left-follower": self.left_follower,
            "right_follower": self.right_follower,
            "right-follower": self.right_follower,
            "left_leader": self.left_leader,
            "left-leader": self.left_leader,
            "right_leader": self.right_leader,
            "right-leader": self.right_leader,
        }
        if role not in mapping:
            raise ConfigError(f"Unknown arm role '{role}'; expected one of {sorted(set(mapping))}")
        return mapping[role]

    def calibration_subdir(self, kind: str) -> Path:
        if kind == "follower":
            return self.calibration_dir / "robots" / "extended_so101_follower"
        if kind == "leader":
            return self.calibration_dir / "teleoperators" / "extended_so101_leader"
        raise ValueError(f"Unknown device kind: {kind}")

    def calibration_file_for(self, role: str) -> Path:
        arm = self.get_arm(role)
        kind = "follower" if "follower" in arm.role else "leader"
        return self.calibration_subdir(kind) / f"{arm.id}.json"

    def _lerobot_calib_dir_arg(self, kind: str | None = None) -> Path | None:
        if self.calibration_dir.resolve() == DEFAULT_HF_CALIBRATION_DIR.resolve():
            return None
        if kind is None:
            return self.calibration_dir
        return self.calibration_subdir(kind)

    def build_cameras_by_attachment(self) -> tuple[dict[str, CameraConfig], dict[str, CameraConfig], dict[str, CameraConfig]]:
        top_cams: dict[str, CameraConfig] = {}
        left_cams: dict[str, CameraConfig] = {}
        right_cams: dict[str, CameraConfig] = {}
        for key, spec in self.cameras.items():
            if not spec.enabled:
                continue
            cam_cfg = spec.to_lerobot_config()
            if spec.attach_to == "left":
                left_cams[key] = cam_cfg
            elif spec.attach_to == "right":
                right_cams[key] = cam_cfg
            else:
                top_cams[key] = cam_cfg
        return top_cams, left_cams, right_cams

    def to_follower_base_config(self, side: str, *, include_cameras: bool = False) -> ExtendedSOFollowerBaseConfig:
        arm = self.left_follower if side == "left" else self.right_follower
        _, left_cams, right_cams = self.build_cameras_by_attachment() if include_cameras else ({}, {}, {})
        arm_cams = left_cams if side == "left" else right_cams
        return ExtendedSOFollowerBaseConfig(
            arm_id=arm.id,
            port=arm.port,
            disable_torque_on_disconnect=arm.disable_torque_on_disconnect,
            max_relative_target=arm.max_relative_target,
            cameras=arm_cams,
            use_degrees=self.use_degrees,
            position_p_coefficient=arm.position_p_coefficient,
            position_i_coefficient=arm.position_i_coefficient,
            position_d_coefficient=arm.position_d_coefficient,
            num_read_retries=arm.num_read_retries,
            include_base_pan=arm.include_base_pan,
            base_pan_name=arm.base_pan_name,
            base_pan_id=arm.base_pan_id,
            default_motor_model=arm.default_motor_model,
            motor_id_overrides=dict(arm.motor_id_overrides),
            extra_motors=dict(arm.extra_motors),
            disabled_motors=list(arm.disabled_motors),
            motor_models=dict(arm.motor_models),
            gripper_motors=list(arm.gripper_motors),
            full_turn_motors=list(arm.full_turn_motors),
            inverted_motors=list(arm.inverted_motors),
            base_pan_p_coefficient=arm.base_pan_p_coefficient,
            base_pan_i_coefficient=arm.base_pan_i_coefficient,
            base_pan_d_coefficient=arm.base_pan_d_coefficient,
            base_pan_acceleration=arm.base_pan_acceleration,
            base_pan_max_velocity=arm.base_pan_max_velocity,
            base_pan_dead_zone=arm.base_pan_dead_zone,
            connect_sync_speed=arm.connect_sync_speed,
            connect_sync_tolerance=arm.connect_sync_tolerance,
        )

    def to_single_follower_config(self, side: str, *, include_cameras: bool = False) -> ExtendedSOFollowerConfig:
        base_cfg = self.to_follower_base_config(side, include_cameras=include_cameras)
        top_cams, _, _ = self.build_cameras_by_attachment() if include_cameras else ({}, {}, {})
        merged_cams = {**base_cfg.cameras, **top_cams}
        raw = {k: v for k, v in base_cfg.__dict__.items() if k != "cameras"}
        arm = self.left_follower if side == "left" else self.right_follower
        return ExtendedSOFollowerConfig(
            id=arm.id,
            calibration_dir=self._lerobot_calib_dir_arg("follower"),
            cameras=merged_cams,
            **raw,
        )

    def to_bimanual_follower_config(self, *, include_cameras: bool = False) -> BiExtendedSOFollowerConfig:
        top_cams, _, _ = self.build_cameras_by_attachment() if include_cameras else ({}, {}, {})
        return BiExtendedSOFollowerConfig(
            id=self.bimanual_follower_id,
            calibration_dir=self._lerobot_calib_dir_arg(None),
            left_arm_config=self.to_follower_base_config("left", include_cameras=include_cameras),
            right_arm_config=self.to_follower_base_config("right", include_cameras=include_cameras),
            cameras=top_cams,
        )

    def to_leader_base_config(self, side: str) -> ExtendedSOLeaderBaseConfig:
        arm = self.left_leader if side == "left" else self.right_leader
        return ExtendedSOLeaderBaseConfig(
            arm_id=arm.id,
            port=arm.port,
            use_degrees=self.use_degrees,
            num_read_retries=arm.num_read_retries,
            include_base_pan=arm.include_base_pan,
            base_pan_name=arm.base_pan_name,
            base_pan_id=arm.base_pan_id,
            default_motor_model=arm.default_motor_model,
            motor_id_overrides=dict(arm.motor_id_overrides),
            extra_motors=dict(arm.extra_motors),
            disabled_motors=list(arm.disabled_motors),
            motor_models=dict(arm.motor_models),
            gripper_motors=list(arm.gripper_motors),
            full_turn_motors=list(arm.full_turn_motors),
            inverted_motors=list(arm.inverted_motors),
        )

    def to_single_leader_config(self, side: str) -> ExtendedSOLeaderConfig:
        base_cfg = self.to_leader_base_config(side)
        arm = self.left_leader if side == "left" else self.right_leader
        return ExtendedSOLeaderConfig(
            id=arm.id,
            calibration_dir=self._lerobot_calib_dir_arg("leader"),
            **base_cfg.__dict__,
        )

    def to_bimanual_leader_config(self) -> BiExtendedSOLeaderConfig:
        return BiExtendedSOLeaderConfig(
            id=self.bimanual_leader_id,
            calibration_dir=self._lerobot_calib_dir_arg(None),
            left_arm_config=self.to_leader_base_config("left"),
            right_arm_config=self.to_leader_base_config("right"),
        )


def _opt_int(val: Any) -> int | None:
    return None if val is None or val == "" else int(val)


def _parse_arm(role: str, raw: dict[str, Any], defaults: dict[str, Any]) -> ArmSpec:
    merged = {**defaults, **(raw or {})}
    if not merged.get("port") or not merged.get("id"):
        raise ConfigError(f"devices.{role} must define both 'port' and 'id'")
    return ArmSpec(
        role=role,
        port=str(merged["port"]),
        id=str(merged["id"]),
        include_base_pan=bool(merged.get("include_base_pan", True)),
        base_pan_name=str(merged.get("base_pan_name", BASE_PAN_NAME)),
        base_pan_id=int(merged.get("base_pan_id", BASE_PAN_ID)),
        default_motor_model=str(merged.get("default_motor_model", "sts3215")),
        motor_id_overrides={str(k): int(v) for k, v in (merged.get("motor_id_overrides") or {}).items()},
        extra_motors={str(k): int(v) for k, v in (merged.get("extra_motors") or {}).items()},
        disabled_motors=[str(x) for x in (merged.get("disabled_motors") or [])],
        motor_models={str(k): str(v) for k, v in (merged.get("motor_models") or {}).items()},
        gripper_motors=[str(x) for x in (merged.get("gripper_motors") or DEFAULT_GRIPPER_MOTORS)],
        full_turn_motors=[str(x) for x in (merged.get("full_turn_motors") or DEFAULT_FULL_TURN_MOTORS)],
        inverted_motors=[str(x) for x in (merged.get("inverted_motors") or [])],
        disable_torque_on_disconnect=bool(merged.get("disable_torque_on_disconnect", True)),
        max_relative_target=merged.get("max_relative_target"),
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
        num_read_retries=int(merged.get("num_read_retries", 2)),
        connect_sync_speed=(
            None if merged.get("connect_sync_speed", 60.0) is None else float(merged.get("connect_sync_speed", 60.0))
        ),
        connect_sync_tolerance=float(merged.get("connect_sync_tolerance", 3.0)),
    )


def load_bench_config(path: str | Path = DEFAULT_CONFIG_PATH) -> BenchConfig:
    cfg_path = resolve_path(path)
    if not cfg_path.is_file():
        raise ConfigError(f"Configuration file not found: {cfg_path}")

    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    devices = raw.get("devices") or {}
    motor_defaults = raw.get("motor_defaults") or {}

    left_follower = _parse_arm("left_follower", devices.get("left_follower") or {}, motor_defaults)
    right_follower = _parse_arm("right_follower", devices.get("right_follower") or {}, motor_defaults)
    left_leader = _parse_arm("left_leader", devices.get("left_leader") or {}, motor_defaults)
    right_leader = _parse_arm("right_leader", devices.get("right_leader") or {}, motor_defaults)

    cams_sec = raw.get("cameras") or {}
    lock_script = resolve_path(cams_sec.get("lock_script", "scripts/lock_cameras.sh"))
    cameras: dict[str, CameraSpec] = {}
    for key, c_raw in (cams_sec.get("feeds") or {}).items():
        cameras[key] = CameraSpec(
            key=key,
            enabled=bool(c_raw.get("enabled", True)),
            backend=str(c_raw.get("backend", "opencv")),
            attach_to=str(c_raw.get("attach_to", "top")),
            path_or_serial=str(c_raw.get("path_or_serial", c_raw.get("path", ""))),
            width=int(c_raw.get("width", 640)),
            height=int(c_raw.get("height", 480)),
            fps=int(c_raw.get("fps", 30)),
            fourcc=c_raw.get("fourcc", "MJPG"),
            warmup_s=int(c_raw.get("warmup_s", 2)),
            rotation=int(c_raw.get("rotation", 0)),
            use_depth=bool(c_raw.get("use_depth", False)),
            exposure=_opt_int(c_raw.get("exposure")),
            gain=_opt_int(c_raw.get("gain")),
            white_balance=_opt_int(c_raw.get("white_balance")),
            model=str(c_raw.get("model", "") or ""),
        )

    ctrl = raw.get("control") or {}
    safety_raw = raw.get("safety") or {}
    limits_raw = (raw.get("limits") or {}).get("joints") or {}
    parsed_limits: dict[str, tuple[float, float]] = {
        str(k): (float(v[0]), float(v[1])) for k, v in limits_raw.items() if isinstance(v, (list, tuple)) and len(v) == 2
    }

    safety = SafetySpec(
        max_velocity={str(k): float(v) for k, v in (safety_raw.get("max_velocity") or {}).items()},
        max_accel={str(k): float(v) for k, v in (safety_raw.get("max_accel") or {}).items()},
        watchdog_ticks=int(safety_raw.get("watchdog_ticks", 5)),
        limits=parsed_limits,
        rate_limit=bool(safety_raw.get("rate_limit", True)),
    )

    return BenchConfig(
        path=cfg_path,
        bimanual_follower_id=str(devices.get("bimanual_follower_id", "vla_follower")),
        bimanual_leader_id=str(devices.get("bimanual_leader_id", "vla_leader")),
        left_follower=left_follower,
        right_follower=right_follower,
        left_leader=left_leader,
        right_leader=right_leader,
        use_degrees=bool(devices.get("use_degrees", True)),
        calibration_dir=resolve_path(devices.get("calibration_dir", "~/.cache/huggingface/lerobot/calibration")),
        camera_lock_script=lock_script,
        cameras=cameras,
        fps=int(ctrl.get("fps", 30)),
        sync_speed=float(ctrl.get("sync_speed", 30.0)),
        sync_tolerance=float(ctrl.get("sync_tolerance", 3.0)),
        safety=safety,
        teleop_rate_limit=bool(safety_raw.get("teleop_rate_limit", False)),
        dataset=dict(raw.get("dataset") or {}),
        policy=dict(raw.get("policy") or {}),
    )


def update_yaml_section(path: str | Path, section: str, value: Any) -> None:
    cfg_path = resolve_path(path)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    raw = raw or {}
    raw[section] = value
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8")

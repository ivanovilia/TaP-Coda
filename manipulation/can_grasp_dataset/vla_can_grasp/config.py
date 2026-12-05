"""Loader and atomic section writer for per-arm VLA_Bot recording configs.

Hand-edited sections: arm, devices, cameras, control, safety, grip, recording, fsm.
Machine-written sections (replaced wholesale by scripts): limits, gripper_calibration, poses.
"""

from __future__ import annotations

import math
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

JOINTS: tuple[str, ...] = (
    "base_pan",
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
ACTION_KEYS: tuple[str, ...] = tuple(f"{j}.pos" for j in JOINTS)
ArmSide = Literal["left", "right"]
OBJECT_TYPES: tuple[str, ...] = ("can", "cup", "bowl")

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PACKAGE_ROOT / "config"
DEFAULT_CALIBRATION_BACKUP_DIR = CONFIG_DIR / "calibration"
DEFAULT_LOCK_SCRIPT = PACKAGE_ROOT / "scripts" / "lock_cameras.sh"

MACHINE_SECTIONS = ("limits", "gripper_calibration", "poses")


class ConfigError(ValueError):
    """Arm config YAML is missing, malformed, or inconsistent."""


def config_path_for_arm(arm: str) -> Path:
    """Resolve default config path for 'left' or 'right' arm."""
    if arm not in ("left", "right"):
        raise ConfigError(f"Unknown arm side {arm!r}; expected 'left' or 'right'")
    return CONFIG_DIR / f"arm_{arm}.yaml"


def resolve_path(raw: str | os.PathLike) -> Path:
    """Expand environment variables and ~, resolving relative paths against PACKAGE_ROOT."""
    s = os.path.expanduser(os.path.expandvars(str(raw)))
    if not s:
        return Path()
    p = Path(s)
    return p if p.is_absolute() else PACKAGE_ROOT / p


@dataclass(frozen=True)
class ArmIdentity:
    side: ArmSide
    robot_type: str


@dataclass(frozen=True)
class ArmDeviceConfig:
    port: str
    id: str


@dataclass(frozen=True)
class CameraSpec:
    path: str  # /dev/vla_bot/... for opencv, or serial number for realsense
    width: int
    height: int
    fps: int
    fourcc: str | None
    warmup_s: float
    backend: str = "opencv"  # "opencv" | "realsense"
    use_depth: bool = False
    auto_exposure: bool = False


@dataclass(frozen=True)
class SafetyConfig:
    limits: dict[str, tuple[float, float]]
    max_velocity: dict[str, float]  # action units per tick
    max_accel: dict[str, float]  # action units per tick^2
    watchdog_ticks: int


@dataclass(frozen=True)
class GripperServoConfig:
    """Optional STS3215 register overrides for the gripper servo only."""

    max_torque_limit: int = 850
    p_coefficient: int = 28
    d_coefficient: int = 16
    protection_current: int = 250
    overload_torque: int = 25


@dataclass(frozen=True)
class GripConfig:
    hysteresis_ticks: int
    history_ticks: int
    settle_ticks: int
    settle_eps: float
    squeeze_margin: float
    threshold_band: float
    slip_load_drop: float | None
    calibration: dict[str, Any] | None


@dataclass(frozen=True)
class ObjectPreset:
    name: str
    task: str
    open_grip_check: float = 15.0


@dataclass(frozen=True)
class RecordingConfig:
    task: str
    repo_owner: str
    out_dir: Path
    camera_map: dict[str, str]  # dataset camera key -> config feed key
    video_codec: str = "libx264"
    default_object: str = "can"
    objects: dict[str, ObjectPreset] = None  # type: ignore[assignment]

    def preset_for(self, obj: str) -> ObjectPreset:
        if self.objects and obj in self.objects:
            return self.objects[obj]
        raise ConfigError(f"Unknown object preset {obj!r}; configured: {sorted(self.objects or {})}")


@dataclass(frozen=True)
class FsmConfig:
    move_speed: float
    max_move_speed: float
    move_accel: float
    gripper_speed: float
    grip_open: float
    grip_close: float
    lift_sign: int  # -1 if shoulder_lift decreases when lifting, +1 if it increases
    takeover_lift_deg: float
    takeover_after_holding_s: float | None
    arrive_tolerance: float
    arrive_timeout_s: float


@dataclass(frozen=True)
class RobotConfig:
    path: Path
    arm: ArmIdentity
    follower: ArmDeviceConfig
    leader: ArmDeviceConfig
    use_degrees: bool
    calibration_dir: Path
    cameras: dict[str, CameraSpec]
    camera_lock_script: Path | None
    fps: int
    sync_speed: float
    sync_tolerance: float
    safety: SafetyConfig
    grip: GripConfig
    recording: RecordingConfig
    fsm: FsmConfig
    poses: dict[str, dict[str, float]]
    gripper_servo: GripperServoConfig | None = None


def calibration_subdir(cfg: RobotConfig, role: str) -> Path:
    """Return LeRobot calibration subdir for 'follower' or 'leader', supporting extended_so101_*."""
    if role == "follower":
        arm_id = cfg.follower.id
        candidates = (Path("robots") / "extended_so101_follower", Path("robots") / "so_follower")
    elif role == "leader":
        arm_id = cfg.leader.id
        candidates = (Path("teleoperators") / "extended_so101_leader", Path("teleoperators") / "so_leader")
    else:
        raise ValueError(f"Unknown arm role: {role!r}")
    for sub in candidates:
        primary = cfg.calibration_dir / sub
        if (primary / f"{arm_id}.json").is_file():
            return primary
        fallback = DEFAULT_CALIBRATION_BACKUP_DIR / sub
        if (fallback / f"{arm_id}.json").is_file():
            return fallback
    return cfg.calibration_dir / candidates[0]


def load_config(path: str | os.PathLike | None = None, *, arm: str | None = None) -> RobotConfig:
    """Load and validate an arm configuration YAML."""
    if path is not None:
        cfg_path = Path(path)
    elif arm is not None:
        cfg_path = config_path_for_arm(arm)
    else:
        cfg_path = config_path_for_arm("right")
    if not cfg_path.is_file():
        raise ConfigError(f"Config file not found: {cfg_path}")
    try:
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ConfigError(f"{cfg_path}: invalid YAML: {e}") from e
    if not isinstance(raw, dict):
        raise ConfigError(f"{cfg_path}: top level must be a mapping")
    return _parse(raw, cfg_path)


def _parse(raw: dict, path: Path) -> RobotConfig:
    arm_sec = _section(raw, "arm", path)
    side = arm_sec.get("side")
    if side not in ("left", "right"):
        raise ConfigError(f"{path}: arm.side must be 'left' or 'right', got {side!r}")
    robot_type = str(arm_sec.get("robot_type") or f"vla_bot_so101_{side}")

    devices = _section(raw, "devices", path)
    follower = _arm_device(devices, "follower", path)
    leader = _arm_device(devices, "leader", path)
    if follower.port == leader.port:
        raise ConfigError(f"{path}: follower and leader have the same port {follower.port}")
    use_degrees = devices.get("use_degrees")
    if not isinstance(use_degrees, bool):
        raise ConfigError(f"{path}: devices.use_degrees must be true or false")

    cams_raw = _section(raw, "cameras", path)
    lock_script_raw = cams_raw.get("lock_script")
    lock_script = resolve_path(lock_script_raw) if lock_script_raw else None
    feeds = cams_raw.get("feeds")
    if not isinstance(feeds, dict) or not feeds:
        raise ConfigError(f"{path}: cameras.feeds must map camera keys to specs")
    cameras = {str(key): _camera(str(key), spec, path) for key, spec in feeds.items()}

    control = _section(raw, "control", path)
    fps = control.get("fps")
    if not isinstance(fps, int) or isinstance(fps, bool) or fps <= 0:
        raise ConfigError(f"{path}: control.fps must be a positive integer")
    sync_speed = control.get("sync_speed")
    sync_tol = control.get("sync_tolerance")
    if not _finite(sync_speed) or sync_speed <= 0:
        raise ConfigError(f"{path}: control.sync_speed must be a positive number")
    if not _finite(sync_tol) or sync_tol <= 0:
        raise ConfigError(f"{path}: control.sync_tolerance must be a positive number")

    safety = _safety(raw, use_degrees, path)
    grip = _grip(raw, path)
    recording = _recording(raw, cameras, path)
    fsm = _fsm(raw, path)
    poses = _poses(raw.get("poses") or {}, path)
    gripper_servo = _gripper_servo(raw.get("gripper_servo"), path)

    return RobotConfig(
        path=path,
        arm=ArmIdentity(side=side, robot_type=robot_type),
        follower=follower,
        leader=leader,
        use_degrees=use_degrees,
        calibration_dir=resolve_path(devices.get("calibration_dir", "~/.cache/huggingface/lerobot/calibration")),
        cameras=cameras,
        camera_lock_script=lock_script,
        fps=fps,
        sync_speed=float(sync_speed),
        sync_tolerance=float(sync_tol),
        safety=safety,
        grip=grip,
        recording=recording,
        fsm=fsm,
        poses=poses,
        gripper_servo=gripper_servo,
    )


def _gripper_servo(raw: Any, path: Path) -> GripperServoConfig | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: gripper_servo must be a mapping")
    def _int(key: str, default: int, lo: int, hi: int) -> int:
        v = raw.get(key, default)
        if not isinstance(v, int) or isinstance(v, bool) or not (lo <= v <= hi):
            raise ConfigError(f"{path}: gripper_servo.{key} must be an integer in [{lo}, {hi}], got {v!r}")
        return v
    return GripperServoConfig(
        max_torque_limit=_int("max_torque_limit", 850, 100, 1000),
        p_coefficient=_int("p_coefficient", 28, 1, 254),
        d_coefficient=_int("d_coefficient", 16, 0, 254),
        protection_current=_int("protection_current", 250, 50, 511),
        overload_torque=_int("overload_torque", 25, 0, 100),
    )


def _section(raw: dict, key: str, path: Path) -> dict:
    sec = raw.get(key)
    if not isinstance(sec, dict):
        raise ConfigError(f"{path}: missing or malformed section '{key}'")
    return sec


def _arm_device(devices: dict, role: str, path: Path) -> ArmDeviceConfig:
    arm = devices.get(role)
    if not isinstance(arm, dict) or not arm.get("port") or not arm.get("id"):
        raise ConfigError(f"{path}: devices.{role} needs 'port' and 'id'")
    port = str(arm["port"])
    if not (
        port.startswith("/dev/vla_bot/")
        or port.startswith("/dev/serial/by-id/")
        or port.startswith("COM")
    ):
        raise ConfigError(
            f"{path}: devices.{role}.port should be a stable /dev/vla_bot/... or /dev/serial/by-id/... path "
            f"(or COMx on Windows), got {port!r}. Avoid /dev/ttyACM* because numbers shuffle on reconnect."
        )
    return ArmDeviceConfig(port=port, id=str(arm["id"]))


def _camera(key: str, spec: Any, path: Path) -> CameraSpec:
    if not isinstance(spec, dict):
        raise ConfigError(f"{path}: cameras.feeds.{key} must be a mapping")
    backend = str(spec.get("backend", "opencv"))
    if backend not in ("opencv", "realsense"):
        raise ConfigError(f"{path}: cameras.feeds.{key}.backend must be 'opencv' or 'realsense'")
    for f in ("path", "width", "height", "fps", "warmup_s"):
        if f not in spec:
            raise ConfigError(f"{path}: cameras.feeds.{key} needs {f}")
    fourcc_raw = spec.get("fourcc")
    fourcc = None if fourcc_raw is None else str(fourcc_raw)
    if backend == "opencv" and fourcc != "MJPG":
        raise ConfigError(
            f"{path}: cameras.feeds.{key}.fourcc must be MJPG for OpenCV USB cameras"
        )
    return CameraSpec(
        path=str(spec["path"]),
        width=int(spec["width"]),
        height=int(spec["height"]),
        fps=int(spec["fps"]),
        fourcc=fourcc,
        warmup_s=float(spec["warmup_s"]),
        backend=backend,
        use_depth=bool(spec.get("use_depth", False)),
        auto_exposure=bool(spec.get("auto_exposure", False)),
    )


def _safety(raw: dict, use_degrees: bool, path: Path) -> SafetyConfig:
    limits_raw = raw.get("limits")
    if not isinstance(limits_raw, dict) or not isinstance(limits_raw.get("joints"), dict):
        raise ConfigError(
            f"{path}: no joint limits. Run `python scripts/seed_safety_limits.py --arm <left|right> --write`."
        )
    expected_units = "degrees" if use_degrees else "range_m100_100"
    if limits_raw.get("units") != expected_units:
        raise ConfigError(
            f"{path}: limits units {limits_raw.get('units')!r} != expected {expected_units!r}"
        )
    limits: dict[str, tuple[float, float]] = {}
    for joint in JOINTS:
        pair = limits_raw["joints"].get(joint)
        if not (isinstance(pair, list) and len(pair) == 2 and all(_finite(v) for v in pair)):
            raise ConfigError(f"{path}: limits.joints.{joint} must be [min, max]")
        lo, hi = float(pair[0]), float(pair[1])
        if lo >= hi:
            raise ConfigError(f"{path}: limits.joints.{joint} has min >= max")
        limits[joint] = (lo, hi)

    sec = _section(raw, "safety", path)
    max_velocity = _per_joint(sec, "max_velocity", path)
    max_accel = _per_joint(sec, "max_accel", path)
    watchdog = sec.get("watchdog_ticks")
    if not isinstance(watchdog, int) or isinstance(watchdog, bool) or watchdog < 1:
        raise ConfigError(f"{path}: safety.watchdog_ticks must be a positive integer")
    return SafetyConfig(
        limits=limits,
        max_velocity=max_velocity,
        max_accel=max_accel,
        watchdog_ticks=watchdog,
    )


def _per_joint(sec: dict, key: str, path: Path) -> dict[str, float]:
    vals = sec.get(key)
    if not isinstance(vals, dict):
        raise ConfigError(f"{path}: safety.{key} must map each joint to a value")
    out: dict[str, float] = {}
    for joint in JOINTS:
        v = vals.get(joint)
        if not _finite(v) or v <= 0:
            raise ConfigError(f"{path}: safety.{key}.{joint} must be a positive number")
        out[joint] = float(v)
    return out


def _grip(raw: dict, path: Path) -> GripConfig:
    sec = _section(raw, "grip", path)
    hyst = sec.get("hysteresis_ticks")
    hist = sec.get("history_ticks")
    if not isinstance(hyst, int) or isinstance(hyst, bool) or hyst < 1:
        raise ConfigError(f"{path}: grip.hysteresis_ticks must be a positive integer")
    if not isinstance(hist, int) or isinstance(hist, bool) or hist < 2:
        raise ConfigError(f"{path}: grip.history_ticks must be an integer >= 2")
    settle_ticks = sec.get("settle_ticks")
    if not isinstance(settle_ticks, int) or isinstance(settle_ticks, bool) or not 2 <= settle_ticks <= hist:
        raise ConfigError(f"{path}: grip.settle_ticks must be an integer in [2, history_ticks]")
    for key in ("settle_eps", "squeeze_margin", "threshold_band"):
        if not _finite(sec.get(key)) or sec[key] <= 0:
            raise ConfigError(f"{path}: grip.{key} must be a positive number")
    drop = sec.get("slip_load_drop")
    if drop is not None and not (_finite(drop) and 0 < drop < 1):
        raise ConfigError(f"{path}: grip.slip_load_drop must be in (0, 1) or null")
    calib = raw.get("gripper_calibration")
    if calib is not None and not isinstance(calib, dict):
        raise ConfigError(f"{path}: gripper_calibration must be a mapping or null")
    return GripConfig(
        hysteresis_ticks=hyst,
        history_ticks=hist,
        settle_ticks=settle_ticks,
        settle_eps=float(sec["settle_eps"]),
        squeeze_margin=float(sec["squeeze_margin"]),
        threshold_band=float(sec["threshold_band"]),
        slip_load_drop=None if drop is None else float(drop),
        calibration=calib,
    )


def _recording(raw: dict, cameras: dict[str, CameraSpec], path: Path) -> RecordingConfig:
    sec = _section(raw, "recording", path)
    for key in ("task", "repo_owner", "out_dir", "camera_map"):
        if not sec.get(key):
            raise ConfigError(f"{path}: recording.{key} is required")
    cmap = sec["camera_map"]
    if not isinstance(cmap, dict) or not cmap or not all(isinstance(v, str) for v in cmap.values()):
        raise ConfigError(f"{path}: recording.camera_map must map dataset camera keys to feed keys")
    unknown = sorted(set(cmap.values()) - set(cameras))
    if unknown:
        raise ConfigError(f"{path}: recording.camera_map references unknown cameras {unknown}")

    default_task = str(sec["task"])
    raw_objects = sec.get("objects")
    objects: dict[str, ObjectPreset] = {}
    if raw_objects is not None:
        if not isinstance(raw_objects, dict) or not raw_objects:
            raise ConfigError(f"{path}: recording.objects must be a non-empty mapping")
        for obj_name, obj_spec in raw_objects.items():
            if not isinstance(obj_spec, dict) or not obj_spec.get("task"):
                raise ConfigError(f"{path}: recording.objects.{obj_name} needs 'task'")
            open_chk = obj_spec.get("open_grip_check", 15.0)
            if not _finite(open_chk) or open_chk <= 0:
                raise ConfigError(f"{path}: recording.objects.{obj_name}.open_grip_check must be positive")
            objects[str(obj_name)] = ObjectPreset(
                name=str(obj_name),
                task=str(obj_spec["task"]),
                open_grip_check=float(open_chk),
            )
    else:
        objects["can"] = ObjectPreset(name="can", task=default_task)

    default_object = str(sec.get("default_object", next(iter(objects))))
    if default_object not in objects:
        raise ConfigError(
            f"{path}: recording.default_object={default_object!r} not in recording.objects {sorted(objects)}"
        )

    return RecordingConfig(
        task=default_task,
        repo_owner=str(sec["repo_owner"]),
        out_dir=Path(os.path.expanduser(os.path.expandvars(str(sec["out_dir"])))),
        camera_map={str(k): v for k, v in cmap.items()},
        video_codec=str(sec.get("video_codec", "libx264")),
        default_object=default_object,
        objects=objects,
    )


_FSM_POSITIVE = (
    "move_speed",
    "max_move_speed",
    "move_accel",
    "gripper_speed",
    "takeover_lift_deg",
    "arrive_tolerance",
    "arrive_timeout_s",
)


def _fsm(raw: dict, path: Path) -> FsmConfig:
    sec = _section(raw, "fsm", path)
    for key in _FSM_POSITIVE:
        if not _finite(sec.get(key)) or sec[key] <= 0:
            raise ConfigError(f"{path}: fsm.{key} must be a positive number")
    hold_s = sec.get("takeover_after_holding_s")
    if hold_s is not None and (not _finite(hold_s) or hold_s <= 0):
        raise ConfigError(f"{path}: fsm.takeover_after_holding_s must be a positive number or null")
    for key in ("grip_open", "grip_close"):
        if not _finite(sec.get(key)) or not 0 <= sec[key] <= 100:
            raise ConfigError(f"{path}: fsm.{key} must be in [0, 100]")
    if sec["move_speed"] > sec["max_move_speed"]:
        raise ConfigError(f"{path}: fsm.move_speed exceeds fsm.max_move_speed")
    lift_sign = sec.get("lift_sign", -1)
    if lift_sign not in (-1, 1) or isinstance(lift_sign, bool):
        raise ConfigError(f"{path}: fsm.lift_sign must be -1 or +1, got {lift_sign!r}")
    return FsmConfig(
        **{k: float(sec[k]) for k in _FSM_POSITIVE},
        takeover_after_holding_s=None if hold_s is None else float(hold_s),
        grip_open=float(sec["grip_open"]),
        grip_close=float(sec["grip_close"]),
        lift_sign=int(lift_sign),
    )


def _poses(raw: Any, path: Path) -> dict[str, dict[str, float]]:
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: poses must be a mapping of name -> joint positions")
    poses: dict[str, dict[str, float]] = {}
    for name, pose in raw.items():
        if not isinstance(pose, dict) or set(pose) != set(ACTION_KEYS):
            raise ConfigError(f"{path}: pose {name!r} must have exactly {', '.join(ACTION_KEYS)}")
        if not all(_finite(v) for v in pose.values()):
            raise ConfigError(f"{path}: pose {name!r} has a non-numeric value")
        poses[str(name)] = {k: float(pose[k]) for k in ACTION_KEYS}
    return poses


def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


_TOP_KEY = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*:")


def update_section(path: str | os.PathLike, key: str, value: Any) -> None:
    """Atomically replace one machine-written top-level section in a YAML file,
    preserving comments outside that section."""
    if key not in MACHINE_SECTIONS:
        raise ValueError(f"'{key}' is not a machine-written section; edit it by hand")
    cfg_path = Path(path)
    lines = cfg_path.read_text(encoding="utf-8").splitlines(keepends=True)
    block = yaml.safe_dump({key: value}, sort_keys=False, default_flow_style=None, width=100)

    start = next((i for i, ln in enumerate(lines) if _key_of(ln) == key), None)
    if start is None:
        if lines and not lines[-1].endswith("\n"):
            lines[-1] += "\n"
        new_lines = lines + ["\n", block]
    else:
        end = next((i for i in range(start + 1, len(lines)) if _key_of(lines[i])), len(lines))
        while end - 1 > start and _is_blank_or_comment(lines[end - 1]):
            end -= 1
        tail = lines[end:]
        sep = ["\n"] if tail and tail[0].strip() else []
        new_lines = lines[:start] + [block] + sep + tail

    text = "".join(new_lines)
    parsed = yaml.safe_load(text)
    if not isinstance(parsed, dict) or parsed.get(key) != value:
        raise ConfigError(f"Refusing to write {cfg_path}: section '{key}' did not round-trip")

    fd, tmp = tempfile.mkstemp(dir=cfg_path.parent, prefix=f".{cfg_path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp, cfg_path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _is_blank_or_comment(line: str) -> bool:
    s = line.strip()
    return not s or s.startswith("#")


def _key_of(line: str) -> str | None:
    m = _TOP_KEY.match(line)
    return m.group(1) if m else None

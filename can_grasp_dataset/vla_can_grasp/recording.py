"""Episode start/end detection, pre-roll buffer, LeRobot dataset writer, and episode quality checks.

Supports two dataset creation modes:
  1. Fresh dataset (base_root=None): creates a brand-new LeRobotDataset directly from the
     arm config (joints, cameras, fps, robot_type) — ideal when starting the aluminum can dataset.
  2. Base-compatible dataset (base_root=<path>): copies feature spec and video encoder from an
     existing LeRobot dataset and checks merge compatibility on finalize.
"""

from __future__ import annotations

import copy
import json
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from vla_can_grasp.config import ACTION_KEYS, JOINTS, CameraSpec
from vla_can_grasp.grip import GripState

SIDECAR = "cell_episodes.jsonl"
DEFAULT_FEATURE_KEYS = ("timestamp", "frame_index", "episode_index", "index", "task_index")
BODY = [k for k in ACTION_KEYS if not k.startswith("gripper")]
LIFT = "shoulder_lift.pos"
ELBOW = "elbow_flex.pos"
HELD = (GripState.HOLDING, GripState.SLIPPING, GripState.MULTIPLE)


# ---- automatic start & end detection ----------------------------------------


@dataclass
class StartGate:
    """Automatic episode start detector.

    Waits until the arm is still for `still_ticks` (and within `tolerance` deg of
    `pose` on every body joint + `grip_tolerance` on gripper), then arms.
    Recording begins on the first movement exceeding `onset_deg` from the armed pose.
    With pose=None (free start / recovery), arms only after explicit `arm()` keypress.
    """

    pose: dict[str, float] | None
    tolerance: float = 8.0
    grip_tolerance: float = 10.0
    still_deg: float = 0.4
    still_ticks: int = 10
    onset_deg: float = 1.5
    armed: bool = False
    _ref: dict[str, float] | None = None
    _last: dict[str, float] | None = None
    _still: int = 0
    _arm_requested: bool = False

    def reset(self) -> None:
        self.armed = False
        self._ref = None
        self._last = None
        self._still = 0
        self._arm_requested = False

    def arm(self) -> None:
        self._arm_requested = True

    def gap(self, measured: dict[str, float]) -> float:
        if self.pose is None:
            return 0.0
        return max(abs(measured[k] - self.pose[k]) for k in BODY)

    def grip_gap(self, measured: dict[str, float]) -> float:
        if self.pose is None:
            return 0.0
        return abs(measured["gripper.pos"] - self.pose["gripper.pos"])

    def update(self, measured: dict[str, float]) -> bool:
        """Return True on the exact tick when recording should start."""
        if self.armed:
            return any(abs(measured[k] - self._ref[k]) > self.onset_deg for k in ACTION_KEYS)
        still = self._last is not None and all(
            abs(measured[k] - self._last[k]) <= self.still_deg for k in ACTION_KEYS
        )
        self._last = dict(measured)
        self._still = self._still + 1 if still else 0
        if self.pose is not None:
            ready = (
                self._still >= self.still_ticks
                and self.gap(measured) <= self.tolerance
                and self.grip_gap(measured) <= self.grip_tolerance
            )
        else:
            ready = self._arm_requested and self._still >= self.still_ticks
        if ready:
            self.armed, self._ref = True, dict(measured)
        return False


@dataclass
class EndRule:
    """Automatic episode end detector for can grasping.

    Triggers `takeover` once GripMonitor reports HELD (HOLDING/SLIPPING/MULTIPLE)
    and either:
      - `shoulder_lift` has moved by `lift_deg` in the configured `lift_sign` direction
        (`lift_sign = -1` if lifting decreases shoulder_lift, `+1` if it increases), OR
      - the grasp has been held continuously for `holding_s` seconds.
    Then keeps recording `tail_s` more seconds of lift/hold before returning True.
    """

    lift_deg: float
    holding_s: float | None = None
    tail_s: float = 0.25
    lift_sign: int = -1
    takeover_t: float | None = None
    takeover_by: str | None = None
    part: str | None = None
    _since: float | None = None
    _lift_ref: float = 0.0
    _elbow_ref: float | None = None

    def reset(self) -> None:
        self.takeover_t = None
        self.takeover_by = None
        self.part = None
        self._since = None
        self._lift_ref = 0.0
        self._elbow_ref = None

    def update(
        self,
        t: float,
        grip: GripState,
        lift: float,
        part: str | None = None,
        elbow: float | None = None,
    ) -> bool:
        if self.takeover_t is None:
            if grip in HELD:
                if self._since is None:
                    self._since, self._lift_ref, self._elbow_ref = t, lift, elbow
                d_sh = (lift - self._lift_ref) * self.lift_sign
                d_el = (
                    (elbow - self._elbow_ref) * self.lift_sign
                    if elbow is not None and self._elbow_ref is not None
                    else 0.0
                )
                # Effective vertical lift combines upper-arm lift (far reach) and forearm pitch-up (close reach):
                #   max(d_sh, d_sh + d_el) = d_sh + max(0, d_el)
                # Invariant to horizontal forward extension where d_sh < 0 and d_el = -d_sh (sum = 0).
                lifted = d_sh + max(0.0, d_el)
                if lifted < 0.0:
                    self._lift_ref = lift
                    self._elbow_ref = elbow
                    lifted = 0.0
                if lifted >= self.lift_deg:
                    self.takeover_t, self.takeover_by, self.part = t, "lift", part
                elif self.holding_s is not None and t - self._since >= self.holding_s:
                    self.takeover_t, self.takeover_by, self.part = t, "time", part
            else:
                self._since = None
                self._elbow_ref = None
            return False
        return t - self.takeover_t >= self.tail_s


# ---- frames & pre-roll ------------------------------------------------------


def dataset_frame(
    obs: dict[str, Any],
    leader: dict[str, float],
    camera_map: dict[str, str],
    task: str,
) -> dict[str, Any]:
    """Assemble one LeRobot dataset frame: state=follower, action=leader, RGB images, task."""
    frame: dict[str, Any] = {
        "observation.state": np.array([obs[f"{j}.pos"] for j in JOINTS], dtype=np.float32),
        "action": np.array([leader[k] for k in ACTION_KEYS], dtype=np.float32),
        "task": task,
    }
    for ds_key, cell_key in camera_map.items():
        img = obs.get(cell_key)
        if img is None or img.ndim != 3:
            raise ValueError(f"camera '{cell_key}' gave no usable RGB frame")
        frame[f"observation.images.{ds_key}"] = img
    return frame


class PreRoll:
    """Ring buffer of the last N frames before onset so the start of the motion is preserved."""

    def __init__(self, n: int):
        self._frames: deque = deque(maxlen=max(1, n))

    def add(self, frame: dict) -> None:
        self._frames.append(frame)

    def take(self) -> list[dict]:
        out = list(self._frames)
        self._frames.clear()
        return out

    def clear(self) -> None:
        self._frames.clear()


# ---- feature schema ---------------------------------------------------------


def default_features(
    camera_map: dict[str, str],
    cameras: dict[str, CameraSpec],
) -> dict[str, dict[str, Any]]:
    """Build LeRobot feature dictionary for a fresh single-arm can grasping dataset."""
    feats: dict[str, dict[str, Any]] = {
        "observation.state": {
            "dtype": "float32",
            "shape": (len(JOINTS),),
            "names": list(ACTION_KEYS),
        },
        "action": {
            "dtype": "float32",
            "shape": (len(JOINTS),),
            "names": list(ACTION_KEYS),
        },
    }
    for ds_key, feed_key in camera_map.items():
        spec = cameras[feed_key]
        feats[f"observation.images.{ds_key}"] = {
            "dtype": "video",
            "shape": (spec.height, spec.width, 3),
            "names": ["height", "width", "channels"],
        }
    return feats


def read_info(root: str | Path) -> dict:
    path = Path(root).expanduser() / "meta" / "info.json"
    if not path.is_file():
        raise FileNotFoundError(f"No LeRobot dataset at {root} (missing meta/info.json)")
    return json.loads(path.read_text(encoding="utf-8"))


def features_from(info: dict) -> tuple[dict, dict[str, dict]]:
    feats, video = {}, {}
    for key, spec in info["features"].items():
        if key in DEFAULT_FEATURE_KEYS:
            continue
        spec = copy.deepcopy(spec)
        if spec.get("dtype") == "video":
            video[key] = spec.pop("info", None) or {}
        if isinstance(spec.get("shape"), list):
            spec["shape"] = tuple(spec["shape"])
        feats[key] = spec
    return feats, video


def check_layout(feats: dict, camera_map: dict[str, str]) -> None:
    for key in ("observation.state", "action"):
        names = feats.get(key, {}).get("names")
        if list(names or []) != list(ACTION_KEYS):
            raise ValueError(f"dataset {key} names are {names}; expected {list(ACTION_KEYS)}")
    images = sorted(k.removeprefix("observation.images.") for k in feats if k.startswith("observation.images."))
    if images != sorted(camera_map):
        raise ValueError(f"dataset has cameras {images}; camera_map has {sorted(camera_map)}")
    extra = sorted(set(feats) - {"observation.state", "action"} - {f"observation.images.{k}" for k in images})
    if extra:
        raise ValueError(f"dataset has features the recorder doesn't write: {extra}")


def merge_problems(base: dict, new: dict) -> list[str]:
    from lerobot.datasets.feature_utils import features_equal_for_merge

    out = []
    for k in ("fps", "robot_type"):
        if base.get(k) != new.get(k):
            out.append(f"{k}: base {base.get(k)!r}, new {new.get(k)!r}")
    if not features_equal_for_merge(base["features"], new["features"]):
        out.append("features differ (LeRobot will refuse to merge)")
    for key, spec in base["features"].items():
        if spec.get("dtype") != "video" or key not in new["features"]:
            continue
        a, b = spec.get("info") or {}, new["features"][key].get("info") or {}
        for k in sorted(set(a) | set(b)):
            if k.startswith("video.") and a.get(k) != b.get(k):
                out.append(f"{key} {k}: base {a.get(k)!r}, new {b.get(k)!r}")
    return out


# ---- writer & sidecar -------------------------------------------------------


@dataclass
class SessionInfo:
    name: str
    arm: str  # "left" | "right"
    kind: str  # "pick" | "recovery" | "val"
    start: str  # "pick_start" | "free"
    scene: list[str]
    policy_task: str
    target_object: str = "can"  # "can" | "cup" | "bowl"
    base: str | None = None
    created: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


class EpisodeWriter:
    """LeRobotDataset writer + structured `cell_episodes.jsonl` sidecar.

    Works both fresh (base_root=None) and matching an existing base dataset (base_root!=None).
    """

    def __init__(
        self,
        root: str | Path,
        repo_id: str,
        fps: int,
        robot_type: str,
        camera_map: dict[str, str],
        cameras: dict[str, CameraSpec],
        session: SessionInfo,
        *,
        base_root: str | Path | None = None,
    ):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        self.base_info: dict | None = None
        encoder = None
        if base_root is not None:
            self.base_info = read_info(base_root)
            if int(self.base_info["fps"]) != fps:
                raise ValueError(f"Base dataset fps ({self.base_info['fps']}) != config fps ({fps})")
            feats, video = features_from(self.base_info)
            check_layout(feats, camera_map)
            infos = list(video.values())
            if any(i != infos[0] for i in infos[1:]):
                raise ValueError("base dataset cameras use different video encoders")
            robot_type = self.base_info.get("robot_type") or robot_type
            try:
                from lerobot.configs.video import RGBEncoderConfig
                encoder = RGBEncoderConfig.from_video_info(infos[0] if infos else None)
            except ImportError:
                encoder = None
        else:
            feats = default_features(camera_map, cameras)
            check_layout(feats, camera_map)

        self.root = Path(root).expanduser()
        if self.root.exists():
            raise FileExistsError(f"{self.root} already exists; each session uses a fresh folder")

        create_kwargs: dict[str, Any] = dict(
            root=self.root,
            robot_type=robot_type,
            use_videos=True,
            image_writer_threads=4 * len(camera_map),
        )
        if encoder is not None:
            create_kwargs["rgb_encoder"] = encoder

        self.ds = LeRobotDataset.create(repo_id, fps, feats, **create_kwargs)
        self.session = session
        self.sidecar = self.root / SIDECAR
        self._log({"session": vars(session)})
        self.frames = 0

    @property
    def saved(self) -> int:
        return self.ds.meta.total_episodes

    def add(self, frame: dict) -> None:
        self.ds.add_frame(frame)
        self.frames += 1

    def save(self, **row: Any) -> int:
        index = self.saved
        self.ds.save_episode()
        self._log({"episode_index": index, "frames": self.frames, **row})
        self.frames = 0
        return index

    def discard(self, **row: Any) -> None:
        if hasattr(self.ds, "has_pending_frames"):
            if self.ds.has_pending_frames():
                self.ds.clear_episode_buffer()
        elif self.frames > 0:
            self.ds.clear_episode_buffer()
        self._log({"discarded": True, "frames": self.frames, **row})
        self.frames = 0

    def flag(self, episode_index: int, reason: str = "flagged by operator") -> None:
        self._log({"flag_bad": episode_index, "reason": reason})

    def finalize(self) -> list[str]:
        if hasattr(self.ds, "has_pending_frames"):
            if self.ds.has_pending_frames():
                self.ds.clear_episode_buffer()
        elif self.frames > 0:
            self.ds.clear_episode_buffer()
        if hasattr(self.ds, "finalize"):
            self.ds.finalize()
        if self.saved == 0 or self.base_info is None:
            return []
        return merge_problems(self.base_info, read_info(self.root))

    def _log(self, row: dict) -> None:
        row = {"time": datetime.now().isoformat(timespec="milliseconds"), **row}
        with self.sidecar.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")


def read_sidecar(root: str | Path) -> tuple[dict | None, list[dict], set[int]]:
    """Return (session info, saved-episode rows, bad episode indices)."""
    path = Path(root).expanduser() / SIDECAR
    if not path.is_file():
        return None, [], set()
    session, episodes, flagged = None, [], set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "session" in row:
            session = row["session"]
        elif "flag_bad" in row:
            flagged.add(int(row["flag_bad"]))
        elif "episode_index" in row:
            episodes.append(row)
    return session, episodes, flagged


# ---- offline episode quality checks (scripts/review_sessions.py) ------------

OPEN_GRIP = 15.0  # leader gripper above this = jaws opened to grasp an aluminum can
HOLDING_GRIP = 5.0  # follower gripper this far above PICK_START's at t=0 = already holding a can


def episode_checks(
    action: np.ndarray,
    state: np.ndarray,
    fps: int,
    pick_start: dict[str, float] | None,
    *,
    start_tolerance: float = 8.0,
    max_still_s: float = 1.0,
    open_grip: float = OPEN_GRIP,
) -> tuple[dict[str, float], list[str]]:
    """Compute motion metrics and detect quality problems for one recorded episode."""
    body = slice(0, len(JOINTS) - 1)
    grip_idx = len(JOINTS) - 1
    speed = np.abs(np.diff(action[:, body], axis=0)).max(1) if len(action) > 1 else np.zeros(0)
    opened = action[:, grip_idx] > open_grip
    n_open = int(opened[0]) + int((~opened[:-1] & opened[1:]).sum()) if len(opened) else 0
    moving = speed > 0.25
    still = longest = 0
    start_idx = int(np.argmax(moving)) if moving.any() else len(moving)
    for m in moving[start_idx:]:
        still = 0 if m else still + 1
        longest = max(longest, still)
    metrics: dict[str, float] = {
        "frames": float(len(action)),
        "seconds": len(action) / fps,
        "grasps": float(n_open),
        "longest_still_s": longest / fps,
        "max_speed": float(speed.max()) if len(speed) else 0.0,
    }
    problems: list[str] = []
    if n_open == 0:
        problems.append("gripper never opened")
    elif n_open > 1:
        problems.append(f"{n_open} grasps (regrasp)")
    if metrics["longest_still_s"] > max_still_s:
        problems.append(f"paused {metrics['longest_still_s']:.1f} s")
    if metrics["seconds"] < 2.0:
        problems.append(f"only {metrics['seconds']:.1f} s")
    if pick_start is not None and len(state) > 0:
        ps = np.array([pick_start[k] for k in ACTION_KEYS])
        metrics["start_gap"] = float(np.abs(state[0, body] - ps[body]).max())
        metrics["start_grip"] = float(state[0, grip_idx])
        if metrics["start_gap"] > start_tolerance + 1.0:
            problems.append(f"started {metrics['start_gap']:.0f} deg from PICK_START")
        if state[0, grip_idx] > ps[grip_idx] + HOLDING_GRIP:
            problems.append("started holding an object")
    return metrics, problems

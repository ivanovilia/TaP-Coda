"""Bimanual extended SO-101 follower robot (2x 7-DOF = 14-DOF by default)."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from functools import cached_property

from lerobot.cameras import CameraConfig
from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.robots.config import RobotConfig
from lerobot.robots.robot import Robot
from lerobot.utils.bimanual import BimanualMixin
from lerobot.utils.decorators import check_if_not_connected

from .extended_follower import (
    ExtendedSOFollower,
    ExtendedSOFollowerBaseConfig,
    ExtendedSOFollowerConfig,
)

logger = logging.getLogger(__name__)


def _build_arm_follower_config(
    base_cfg: ExtendedSOFollowerBaseConfig,
    *,
    arm_id: str,
    calibration_dir,
    cameras_override: dict[str, CameraConfig] | None = None,
) -> ExtendedSOFollowerConfig:
    raw = asdict(base_cfg)
    raw.pop("cameras", None)
    raw.pop("arm_id", None)
    return ExtendedSOFollowerConfig(
        id=arm_id,
        calibration_dir=calibration_dir,
        cameras=cameras_override if cameras_override is not None else dict(base_cfg.cameras),
        **raw,
    )


@RobotConfig.register_subclass("bi_extended_so101_follower")
@dataclass
class BiExtendedSOFollowerConfig(RobotConfig):
    """Registered LeRobot config for ``--robot.type=bi_extended_so101_follower``."""

    left_arm_config: ExtendedSOFollowerBaseConfig
    right_arm_config: ExtendedSOFollowerBaseConfig

    # Top-level cameras not tied to one arm (e.g. ``top``, ``mid``); kept unprefixed in observations.
    # Per-arm cameras declared on ``left_arm_config.cameras`` / ``right_arm_config.cameras`` are
    # prefixed with ``left_`` / ``right_``.
    cameras: dict[str, CameraConfig] = field(default_factory=dict)


class BiExtendedSOFollower(BimanualMixin, Robot):
    """Bimanual 2x 7-DOF SO-101 follower robot for VLA_Bot / household_bot.

    Note: ``left_arm`` and ``right_arm`` are ``ExtendedSOFollower`` instances whose calibration
    files live at ``<calibration_dir>/robots/extended_so101_follower/<left_id>.json`` and
    ``<right_id>.json``. Therefore calibrating an arm standalone via ``extended_so101_follower``
    and calibrating both arms via ``bi_extended_so101_follower`` use the exact same files!
    """

    config_class = BiExtendedSOFollowerConfig
    name = "bi_extended_so101_follower"

    def __init__(self, config: BiExtendedSOFollowerConfig):
        # Do not call Robot.__init__ in a way that writes a dummy bi_extended_so101_follower/None.json;
        # initialize core Robot attributes cleanly and delegate calibration files to left_arm / right_arm.
        self.robot_type = self.name
        self.id = config.id
        self.config = config
        self.calibration_dir = config.calibration_dir
        self.calibration = {}

        self._top_level_cam_keys = set(config.cameras)
        collisions = (
            self._top_level_cam_keys & set(config.left_arm_config.cameras)
        ) | (self._top_level_cam_keys & set(config.right_arm_config.cameras))
        if collisions:
            raise ValueError(
                f"Top-level camera names collide with per-arm camera names: {sorted(collisions)}"
            )

        left_id = config.left_arm_config.arm_id or (
            f"{config.id}_left" if config.id else "vla_follower_left"
        )
        right_id = config.right_arm_config.arm_id or (
            f"{config.id}_right" if config.id else "vla_follower_right"
        )

        left_cameras = {**config.left_arm_config.cameras, **config.cameras}
        left_cfg = _build_arm_follower_config(
            config.left_arm_config,
            arm_id=left_id,
            calibration_dir=config.calibration_dir,
            cameras_override=left_cameras,
        )
        right_cfg = _build_arm_follower_config(
            config.right_arm_config,
            arm_id=right_id,
            calibration_dir=config.calibration_dir,
        )

        self.left_arm = ExtendedSOFollower(left_cfg)
        self.right_arm = ExtendedSOFollower(right_cfg)
        self.supports_position_hold = (
            self.left_arm.supports_position_hold and self.right_arm.supports_position_hold
        )
        self.cameras = {**self.left_arm.cameras, **self.right_arm.cameras}

    @property
    def _motors_ft(self) -> dict[str, type]:
        return {
            **{f"left_{k}": v for k, v in self.left_arm._motors_ft.items()},
            **{f"right_{k}": v for k, v in self.right_arm._motors_ft.items()},
        }

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        out: dict[str, tuple] = {}
        for k, v in self.left_arm._cameras_ft.items():
            base_key = k.removesuffix("_depth")
            out[k if base_key in self._top_level_cam_keys else f"left_{k}"] = v
        for k, v in self.right_arm._cameras_ft.items():
            out[f"right_{k}"] = v
        return out

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**self._motors_ft, **self._cameras_ft}

    @cached_property
    def action_features(self) -> dict[str, type]:
        return self._motors_ft

    def calibrate(self) -> None:
        print(f"\n================ [1/2] LEFT FOLLOWER ({self.left_arm.id} @ {self.left_arm.config.port}) ================")
        self.left_arm.calibrate()
        print(f"\n================ [2/2] RIGHT FOLLOWER ({self.right_arm.id} @ {self.right_arm.config.port}) ================")
        self.right_arm.calibrate()

    def setup_motors(self) -> None:
        print(f"\n=== Setup motors: LEFT FOLLOWER ({self.left_arm.config.port}) ===")
        self.left_arm.setup_motors()
        print(f"\n=== Setup motors: RIGHT FOLLOWER ({self.right_arm.config.port}) ===")
        self.right_arm.setup_motors()

    @check_if_not_connected
    def get_observation(self) -> RobotObservation:
        obs_dict: RobotObservation = {}
        for key, value in self.left_arm.get_observation().items():
            base_key = key.removesuffix("_depth")
            obs_dict[key if base_key in self._top_level_cam_keys else f"left_{key}"] = value
        for key, value in self.right_arm.get_observation().items():
            obs_dict[f"right_{key}"] = value
        return obs_dict

    @check_if_not_connected
    def send_action(self, action: RobotAction) -> RobotAction:
        left_action = {
            k.removeprefix("left_"): v for k, v in action.items() if k.startswith("left_")
        }
        right_action = {
            k.removeprefix("right_"): v for k, v in action.items() if k.startswith("right_")
        }
        sent_left = self.left_arm.send_action(left_action) if left_action else {}
        sent_right = self.right_arm.send_action(right_action) if right_action else {}
        return {
            **{f"left_{k}": v for k, v in sent_left.items()},
            **{f"right_{k}": v for k, v in sent_right.items()},
        }


__all__ = ["BiExtendedSOFollowerConfig", "BiExtendedSOFollower"]

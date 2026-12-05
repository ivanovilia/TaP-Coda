"""Bimanual extended SO-101 leader teleoperator (2x 7-DOF = 14-DOF by default)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import cached_property

from lerobot.lerobot_types import RobotAction
from lerobot.teleoperators.config import TeleoperatorConfig
from lerobot.teleoperators.teleoperator import Teleoperator
from lerobot.utils.bimanual import BimanualMixin
from lerobot.utils.decorators import check_if_not_connected

from .extended_leader import (
    ExtendedSOLeader,
    ExtendedSOLeaderBaseConfig,
    ExtendedSOLeaderConfig,
)


def _build_arm_leader_config(
    base_cfg: ExtendedSOLeaderBaseConfig,
    *,
    arm_id: str,
    calibration_dir,
) -> ExtendedSOLeaderConfig:
    raw = asdict(base_cfg)
    raw.pop("arm_id", None)
    return ExtendedSOLeaderConfig(
        id=arm_id,
        calibration_dir=calibration_dir,
        **raw,
    )


@TeleoperatorConfig.register_subclass("bi_extended_so101_leader")
@dataclass
class BiExtendedSOLeaderConfig(TeleoperatorConfig):
    """Registered LeRobot teleop config for ``--teleop.type=bi_extended_so101_leader``."""

    left_arm_config: ExtendedSOLeaderBaseConfig
    right_arm_config: ExtendedSOLeaderBaseConfig


class BiExtendedSOLeader(BimanualMixin, Teleoperator):
    """Bimanual 2x 7-DOF SO-101 leader teleoperator for VLA_Bot / household_bot."""

    config_class = BiExtendedSOLeaderConfig
    name = "bi_extended_so101_leader"

    def __init__(self, config: BiExtendedSOLeaderConfig):
        self.id = config.id
        self.config = config
        self.calibration_dir = config.calibration_dir
        self.calibration = {}

        left_id = config.left_arm_config.arm_id or (
            f"{config.id}_left" if config.id else "vla_leader_left"
        )
        right_id = config.right_arm_config.arm_id or (
            f"{config.id}_right" if config.id else "vla_leader_right"
        )

        self.left_arm = ExtendedSOLeader(
            _build_arm_leader_config(
                config.left_arm_config, arm_id=left_id, calibration_dir=config.calibration_dir
            )
        )
        self.right_arm = ExtendedSOLeader(
            _build_arm_leader_config(
                config.right_arm_config, arm_id=right_id, calibration_dir=config.calibration_dir
            )
        )

    @cached_property
    def action_features(self) -> dict[str, type]:
        return {
            **{f"left_{k}": v for k, v in self.left_arm.action_features.items()},
            **{f"right_{k}": v for k, v in self.right_arm.action_features.items()},
        }

    @cached_property
    def feedback_features(self) -> dict[str, type]:
        return {
            **{f"left_{k}": v for k, v in self.left_arm.feedback_features.items()},
            **{f"right_{k}": v for k, v in self.right_arm.feedback_features.items()},
        }

    def calibrate(self) -> None:
        print(f"\n================ [1/2] LEFT LEADER ({self.left_arm.id} @ {self.left_arm.config.port}) ================")
        self.left_arm.calibrate()
        print(f"\n================ [2/2] RIGHT LEADER ({self.right_arm.id} @ {self.right_arm.config.port}) ================")
        self.right_arm.calibrate()

    def setup_motors(self) -> None:
        print(f"\n=== Setup motors: LEFT LEADER ({self.left_arm.config.port}) ===")
        self.left_arm.setup_motors()
        print(f"\n=== Setup motors: RIGHT LEADER ({self.right_arm.config.port}) ===")
        self.right_arm.setup_motors()

    @check_if_not_connected
    def get_action(self) -> RobotAction:
        left_action = self.left_arm.get_action()
        right_action = self.right_arm.get_action()
        return {
            **{f"left_{k}": v for k, v in left_action.items()},
            **{f"right_{k}": v for k, v in right_action.items()},
        }

    def enable_torque(self) -> None:
        self.left_arm.enable_torque()
        self.right_arm.enable_torque()

    def disable_torque(self) -> None:
        self.left_arm.disable_torque()
        self.right_arm.disable_torque()

    @check_if_not_connected
    def send_feedback(self, feedback: dict[str, float]) -> None:
        left_fb = {k[5:]: v for k, v in feedback.items() if k.startswith("left_")}
        right_fb = {k[6:]: v for k, v in feedback.items() if k.startswith("right_")}
        if left_fb:
            self.left_arm.send_feedback(left_fb)
        if right_fb:
            self.right_arm.send_feedback(right_fb)


__all__ = ["BiExtendedSOLeaderConfig", "BiExtendedSOLeader"]

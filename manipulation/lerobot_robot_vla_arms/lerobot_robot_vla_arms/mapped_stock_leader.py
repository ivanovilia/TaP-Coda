"""Adapter teleoperator: drives a 7-DOF extended follower from a stock 6-DOF SO-101 leader.

Mapping:
  - Master ``shoulder_pan`` (ID 1) -> Follower ``base_pan`` (ID 7), with optional inversion/scale/offset
  - Follower ``shoulder_pan`` (ID 1) -> LOCKED at ``locked_joint_pos`` (default ``0.0`` deg)
  - Master ``shoulder_lift``, ``elbow_flex``, ``wrist_flex``, ``wrist_roll``, ``gripper`` (IDs 2..6) -> 1:1
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from lerobot.motors import Motor, MotorNormMode
from .motor_bus import SerialMotorsBus
from lerobot.teleoperators.config import TeleoperatorConfig
from lerobot.teleoperators.so_leader import SOLeader, SOLeaderConfig
from lerobot.teleoperators.teleoperator import Teleoperator
from lerobot.utils.constants import HF_LEROBOT_CALIBRATION, TELEOPERATORS
from lerobot.utils.decorators import check_if_not_connected

from .motor_spec import BASE_PAN_NAME, persist_and_verify_calibration


@dataclass
class MappedStockSOLeaderBaseConfig:
    target_base_pan_name: str = BASE_PAN_NAME
    locked_joint_name: str = "shoulder_pan"
    locked_joint_pos: float = 0.0
    invert_base_pan: bool = False
    base_pan_scale: float = 1.0
    base_pan_offset: float = 0.0


@TeleoperatorConfig.register_subclass("mapped_stock_so101_leader")
@dataclass
class MappedStockSOLeaderConfig(TeleoperatorConfig, MappedStockSOLeaderBaseConfig, SOLeaderConfig):
    """Registered LeRobot teleop config for ``--teleop.type=mapped_stock_so101_leader``."""


class MappedStockSOLeader(SOLeader):
    """Stock 6-DOF SO-101 leader emitting 7-DOF actions (`base_pan` <- pan, `shoulder_pan` locked)."""

    config_class = MappedStockSOLeaderConfig
    # Use stock "so_leader" calibration folder by default so existing `my_leader.json` works directly!
    name = "so_leader"

    def __init__(self, config: MappedStockSOLeaderConfig):
        Teleoperator.__init__(self, config)
        if config.calibration_dir is None:
            self.calibration_dir = HF_LEROBOT_CALIBRATION / TELEOPERATORS / "so_leader"
            self.calibration_dir.mkdir(parents=True, exist_ok=True)
            self.calibration_fpath = self.calibration_dir / f"{self.id}.json"
            if self.calibration_fpath.is_file():
                self._load_calibration()

        self.config = config
        norm_mode_body = (
            MotorNormMode.DEGREES if config.use_degrees else MotorNormMode.RANGE_M100_100
        )
        self.bus = SerialMotorsBus(
            port=self.config.port,
            motors={
                "shoulder_pan": Motor(1, "sts3215", norm_mode_body),
                "shoulder_lift": Motor(2, "sts3215", norm_mode_body),
                "elbow_flex": Motor(3, "sts3215", norm_mode_body),
                "wrist_flex": Motor(4, "sts3215", norm_mode_body),
                "wrist_roll": Motor(5, "sts3215", norm_mode_body),
                "gripper": Motor(6, "sts3215", MotorNormMode.RANGE_0_100),
            },
            calibration=self.calibration,
        )

    @property
    def action_features(self) -> dict[str, type]:
        c = self.config
        return {
            f"{c.target_base_pan_name}.pos": float,
            f"{c.locked_joint_name}.pos": float,
            "shoulder_lift.pos": float,
            "elbow_flex.pos": float,
            "wrist_flex.pos": float,
            "wrist_roll.pos": float,
            "gripper.pos": float,
        }

    def calibrate(self) -> None:
        super().calibrate()
        if self.calibration:
            persist_and_verify_calibration(self.bus, self.calibration, lock_eeprom=True)

    @check_if_not_connected
    def get_action(self) -> dict[str, float]:
        _ = time.perf_counter()
        raw = self.bus.sync_read("Present_Position", num_retry=self.config.num_read_retries)
        c = self.config
        sign = -1.0 if c.invert_base_pan else 1.0
        base_pan_val = sign * float(c.base_pan_scale) * float(raw["shoulder_pan"]) + float(
            c.base_pan_offset
        )
        return {
            f"{c.target_base_pan_name}.pos": base_pan_val,
            f"{c.locked_joint_name}.pos": float(c.locked_joint_pos),
            "shoulder_lift.pos": float(raw["shoulder_lift"]),
            "elbow_flex.pos": float(raw["elbow_flex"]),
            "wrist_flex.pos": float(raw["wrist_flex"]),
            "wrist_roll.pos": float(raw["wrist_roll"]),
            "gripper.pos": float(raw["gripper"]),
        }


__all__ = [
    "MappedStockSOLeaderBaseConfig",
    "MappedStockSOLeaderConfig",
    "MappedStockSOLeader",
]

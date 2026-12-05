"""Single extended SO-101 leader teleoperator (7-DOF by default: base_pan + 6 SO-101 joints)."""

from __future__ import annotations

from dataclasses import dataclass

from .motor_bus import SerialMotorsBus
from lerobot.teleoperators.config import TeleoperatorConfig
from lerobot.teleoperators.so_leader import SOLeader, SOLeaderConfig
from lerobot.teleoperators.teleoperator import Teleoperator

from .motor_spec import (
    ExtendedMotorChainMixin,
    build_motors_dict,
    run_configurable_calibration,
)


@dataclass
class ExtendedSOLeaderBaseConfig(ExtendedMotorChainMixin, SOLeaderConfig):
    """Per-arm configuration for an extended SO-101 leader (usable standalone or inside bimanual config)."""

    # Optional explicit calibration ID override when used inside BiExtendedSOLeaderConfig
    arm_id: str | None = None


@TeleoperatorConfig.register_subclass("extended_so101_leader")
@dataclass
class ExtendedSOLeaderConfig(TeleoperatorConfig, ExtendedSOLeaderBaseConfig):
    """Registered LeRobot teleop config for ``--teleop.type=extended_so101_leader``."""


class ExtendedSOLeader(SOLeader):
    """SO-101 leader teleoperator extended with ``base_pan`` (or any custom motor chain configuration)."""

    config_class = ExtendedSOLeaderConfig
    name = "extended_so101_leader"

    def __init__(self, config: ExtendedSOLeaderConfig):
        Teleoperator.__init__(self, config)
        self.config = config
        self.bus = SerialMotorsBus(
            port=self.config.port,
            motors=build_motors_dict(config, use_degrees=config.use_degrees),
            calibration=self.calibration,
        )

    def calibrate(self) -> None:
        run_configurable_calibration(self, self.config)


__all__ = [
    "ExtendedSOLeaderBaseConfig",
    "ExtendedSOLeaderConfig",
    "ExtendedSOLeader",
]

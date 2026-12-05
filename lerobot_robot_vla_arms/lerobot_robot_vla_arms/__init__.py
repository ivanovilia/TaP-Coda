"""LeRobot third-party plugin for VLA_Bot / household_bot arms (2x 7-DOF SO-101 + base_pan).

Because the package distribution name starts with ``lerobot_robot_``, LeRobot's
``register_third_party_plugins()`` automatically imports this module in all standard CLI
commands (``lerobot-calibrate``, ``lerobot-teleoperate``, ``lerobot-record``,
``lerobot-replay``, ``lerobot-train``, ``lerobot-rollout``, ``lerobot-setup-motors``).
"""

from .bi_extended_follower import BiExtendedSOFollower, BiExtendedSOFollowerConfig
from .bi_extended_leader import BiExtendedSOLeader, BiExtendedSOLeaderConfig
from .extended_follower import (
    BASE_PAN_ID,
    BASE_PAN_NAME,
    ExtendedSOFollower,
    ExtendedSOFollowerBaseConfig,
    ExtendedSOFollowerConfig,
)
from .extended_leader import (
    ExtendedSOLeader,
    ExtendedSOLeaderBaseConfig,
    ExtendedSOLeaderConfig,
)
from .mapped_stock_leader import (
    MappedStockSOLeader,
    MappedStockSOLeaderBaseConfig,
    MappedStockSOLeaderConfig,
)
from .motor_spec import (
    DEFAULT_BASE_MOTORS,
    DEFAULT_FULL_TURN_MOTORS,
    DEFAULT_GRIPPER_MOTORS,
    ExtendedMotorChainMixin,
    build_motors_dict,
    persist_and_verify_calibration,
    run_configurable_calibration,
)

__all__ = [
    "BASE_PAN_ID",
    "BASE_PAN_NAME",
    "DEFAULT_BASE_MOTORS",
    "DEFAULT_FULL_TURN_MOTORS",
    "DEFAULT_GRIPPER_MOTORS",
    "ExtendedMotorChainMixin",
    "ExtendedSOFollowerBaseConfig",
    "ExtendedSOFollowerConfig",
    "ExtendedSOFollower",
    "ExtendedSOLeaderBaseConfig",
    "ExtendedSOLeaderConfig",
    "ExtendedSOLeader",
    "MappedStockSOLeaderBaseConfig",
    "MappedStockSOLeaderConfig",
    "MappedStockSOLeader",
    "BiExtendedSOFollowerConfig",
    "BiExtendedSOFollower",
    "BiExtendedSOLeaderConfig",
    "BiExtendedSOLeader",
    "build_motors_dict",
    "persist_and_verify_calibration",
    "run_configurable_calibration",
]

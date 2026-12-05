"""Single extended SO-101 follower arm (7-DOF by default: base_pan + 6 SO-101 joints)."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

from lerobot.cameras import make_cameras_from_configs
from .motor_bus import SerialMotorsBus
from lerobot.robots.config import RobotConfig
from lerobot.robots.robot import Robot
from lerobot.robots.so_follower import SOFollower, SOFollowerConfig
from lerobot.utils.decorators import check_if_not_connected

from .motor_spec import (
    BASE_PAN_ID,
    BASE_PAN_NAME,
    ExtendedMotorChainMixin,
    build_motors_dict,
    run_configurable_calibration,
)

logger = logging.getLogger(__name__)


@dataclass
class ExtendedSOFollowerBaseConfig(ExtendedMotorChainMixin, SOFollowerConfig):
    """Per-arm configuration for an extended SO-101 follower (usable standalone or inside bimanual config)."""

    # Optional explicit calibration ID override when used inside BiExtendedSOFollowerConfig
    arm_id: str | None = None

    # Safe startup: pin Goal_Position = Present_Position before enabling torque
    pin_goal_on_connect: bool = True

    # Dedicated controller tuning for the heavy rotating base joint (base_pan, ID 7):
    # D must NOT be 0 (needed to damp arm inertia); Acceleration=30 enables smooth ramp
    # instead of LeRobot's default Acceleration=254 step input.
    base_pan_p_coefficient: int = 12
    base_pan_i_coefficient: int = 0
    base_pan_d_coefficient: int = 32
    base_pan_acceleration: int | None = 30
    base_pan_max_velocity: int | None = None
    base_pan_dead_zone: int | None = None

    # Startup easing: after connect, commanded positions approach the first targets at most at
    # this speed (deg/s or %/s) until every joint is within ``connect_sync_tolerance``; afterwards
    # actions pass straight through (no speed/accel limit). Protects against the follower snapping
    # to a distant leader / policy pose at the start of lerobot-record, -teleoperate or -rollout.
    # ``None`` disables easing.
    connect_sync_speed: float | None = 60.0
    connect_sync_tolerance: float = 3.0


@RobotConfig.register_subclass("extended_so101_follower")
@dataclass
class ExtendedSOFollowerConfig(RobotConfig, ExtendedSOFollowerBaseConfig):
    """Registered LeRobot config for ``--robot.type=extended_so101_follower``."""


class ExtendedSOFollower(SOFollower):
    """SO-101 follower arm extended with ``base_pan`` (or any custom motor chain configuration)."""

    config_class = ExtendedSOFollowerConfig
    name = "extended_so101_follower"
    supports_position_hold = True

    def __init__(self, config: ExtendedSOFollowerConfig):
        Robot.__init__(self, config)
        self.config = config
        self.bus = SerialMotorsBus(
            port=self.config.port,
            motors=build_motors_dict(config, use_degrees=config.use_degrees),
            calibration=self.calibration,
        )
        self.cameras = make_cameras_from_configs(config.cameras)
        self._reset_connect_sync()

    # ------------------------------------------------------------------ startup easing
    def _reset_connect_sync(self) -> None:
        self._sync_cmd: dict[str, float] | None = None
        self._sync_last_t: float | None = None
        self.connect_synced = self.config.connect_sync_speed is None

    def _ease_on_connect(self, action: dict[str, Any]) -> dict[str, Any]:
        speed = float(self.config.connect_sync_speed or 0.0)
        now = time.monotonic()
        if self._sync_cmd is None:
            present = self.bus.sync_read("Present_Position", num_retry=max(2, int(self.config.num_read_retries)))
            self._sync_cmd = {f"{m}.pos": float(v) for m, v in present.items()}
            dt = 1.0 / 30.0
        else:
            dt = min(0.1, max(0.0, now - (self._sync_last_t or now)))
        self._sync_last_t = now
        max_step = max(0.05, speed * dt)

        eased: dict[str, Any] = dict(action)
        max_gap = 0.0
        for key, target in action.items():
            if not key.endswith(".pos") or key not in self._sync_cmd:
                continue
            cur = self._sync_cmd[key]
            err = float(target) - cur
            cur += max(-max_step, min(max_step, err))
            self._sync_cmd[key] = cur
            eased[key] = cur
            max_gap = max(max_gap, abs(float(target) - cur))

        if max_gap <= float(self.config.connect_sync_tolerance):
            self.connect_synced = True
            logger.info(f"[{self.name}:{self.id}] startup easing complete; passing actions through")
            return dict(action)
        return eased

    @check_if_not_connected
    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        if not self.connect_synced:
            action = self._ease_on_connect(action)
        return super().send_action(action)

    def calibrate(self) -> None:
        run_configurable_calibration(self, self.config)

    def configure(self) -> None:
        c = self.config
        base_name = c.base_pan_name
        retries = max(4, int(c.num_read_retries))

        # Explicit retries instead of `with self.bus.torque_disabled():` (which uses num_retry=0
        # and can occasionally time out on a 7-servo Feetech bus right after EEPROM writes).
        self.bus.disable_torque(num_retry=retries)
        try:
            self.bus.configure_motors()
            for motor in self.bus.motors:
                self.bus.set_operating_mode("position", motor)
                self.bus.write("P_Coefficient", motor, c.position_p_coefficient, num_retry=retries)
                self.bus.write("I_Coefficient", motor, c.position_i_coefficient, num_retry=retries)
                self.bus.write("D_Coefficient", motor, c.position_d_coefficient, num_retry=retries)

                if motor in c.gripper_motors:
                    self.bus.write("Max_Torque_Limit", motor, 500, num_retry=retries)
                    self.bus.write("Protection_Current", motor, 250, num_retry=retries)
                    self.bus.write("Overload_Torque", motor, 25, num_retry=retries)

            if c.include_base_pan and base_name in self.bus.motors:
                regs = {
                    "P_Coefficient": c.base_pan_p_coefficient,
                    "D_Coefficient": c.base_pan_d_coefficient,
                    "I_Coefficient": c.base_pan_i_coefficient,
                    "Acceleration": c.base_pan_acceleration,
                    "Goal_Velocity": c.base_pan_max_velocity,
                    "CW_Dead_Zone": c.base_pan_dead_zone,
                    "CCW_Dead_Zone": c.base_pan_dead_zone,
                }
                for reg_name, val in regs.items():
                    if val is not None and self.bus._has_register(base_name, reg_name):
                        self.bus.write(
                            reg_name, base_name, int(val), normalize=False, num_retry=retries
                        )

            # Give STS3215 EEPROM controller 25 ms to settle before sync_read / torque enable
            time.sleep(0.025)

            if c.pin_goal_on_connect:
                present_raw = self.bus.sync_read(
                    "Present_Position", normalize=False, num_retry=retries
                )
                self.bus.sync_write(
                    "Goal_Position", present_raw, normalize=False, num_retry=retries
                )
        finally:
            self.bus.enable_torque(num_retry=retries)

        if c.include_base_pan and base_name in self.bus.motors:
            readback = {
                reg_name: self.bus.read(reg_name, base_name, normalize=False, num_retry=retries)
                for reg_name in ("P_Coefficient", "D_Coefficient", "I_Coefficient", "Acceleration")
                if self.bus._has_register(base_name, reg_name)
            }
            logger.info(f"[{self.name}:{self.id}] {base_name} registers: {readback}")

        # A fresh connection always starts with startup easing again.
        self._reset_connect_sync()

    @check_if_not_connected
    def disconnect(self) -> None:
        if self.config.disable_torque_on_disconnect:
            self.bus.disable_torque(num_retry=max(4, int(self.config.num_read_retries)))
        self.bus.disconnect(False)
        for cam in self.cameras.values():
            cam.disconnect()
        logger.info(f"{self} disconnected.")


__all__ = [
    "BASE_PAN_ID",
    "BASE_PAN_NAME",
    "ExtendedSOFollowerBaseConfig",
    "ExtendedSOFollowerConfig",
    "ExtendedSOFollower",
]

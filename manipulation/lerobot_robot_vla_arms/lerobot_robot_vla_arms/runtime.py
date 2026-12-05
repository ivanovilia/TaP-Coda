"""Safe hardware lifecycle for 1-arm (7-DOF) or 2-arm bimanual (14-DOF) extended SO-101 setup."""

from __future__ import annotations

import logging
import os
import signal
import subprocess
from pathlib import Path
from typing import Any

from .bench_config import DEFAULT_LOCK_SCRIPT, BenchConfig
from .bi_extended_follower import BiExtendedSOFollower
from .bi_extended_leader import BiExtendedSOLeader
from .extended_follower import ExtendedSOFollower
from .extended_leader import ExtendedSOLeader
from .safety import ClampReport, SafetyClamp

logger = logging.getLogger(__name__)


class DeviceMissing(RuntimeError):
    """A configured serial port or camera path does not exist or lacks permissions."""


class CalibrationMismatch(RuntimeError):
    """Motor EEPROM calibration does not match the JSON calibration file on disk."""


def _raise_keyboard_interrupt(signum, frame):
    raise KeyboardInterrupt


class BimanualCell:
    """Safe context manager for VLA_Bot followers, leaders, cameras, and ``SafetyClamp``."""

    def __init__(
        self,
        cfg: BenchConfig,
        *,
        arms: str = "both",  # "both" | "left" | "right"
        followers: bool = True,
        leaders: bool = True,
        cameras: bool = False,
    ):
        if arms not in ("both", "left", "right"):
            raise ValueError(f"arms must be 'both', 'left', or 'right', got {arms!r}")
        self.cfg = cfg
        self.arms = arms
        self._want_followers = followers
        self._want_leaders = leaders
        self._want_cameras = cameras

        self.robot: BiExtendedSOFollower | ExtendedSOFollower | None = None
        self.leader: BiExtendedSOLeader | ExtendedSOLeader | None = None
        self.clamp = SafetyClamp(cfg.safety)
        self.last_report = ClampReport()
        self._prev_sigterm = None
        self._prev_sigtstp = None

    def __enter__(self) -> BimanualCell:
        try:
            self._prev_sigterm = signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
            if hasattr(signal, "SIGTSTP"):
                self._prev_sigtstp = signal.signal(signal.SIGTSTP, _raise_keyboard_interrupt)
        except ValueError:
            self._prev_sigterm = None
            self._prev_sigtstp = None
        try:
            self.connect()
        except BaseException:
            self._restore_sigterm()
            raise
        return self

    def __exit__(self, *exc) -> None:
        try:
            self.disconnect()
        finally:
            self._restore_sigterm()

    def _restore_sigterm(self) -> None:
        if self._prev_sigterm is not None:
            try:
                signal.signal(signal.SIGTERM, self._prev_sigterm)
            except ValueError:
                pass
            self._prev_sigterm = None
        if self._prev_sigtstp is not None and hasattr(signal, "SIGTSTP"):
            try:
                signal.signal(signal.SIGTSTP, self._prev_sigtstp)
            except ValueError:
                pass
            self._prev_sigtstp = None

    def connect(self) -> None:
        self._check_device_paths()
        try:
            if self._want_cameras:
                self._lock_cameras()
            if self._want_leaders:
                self._connect_leaders()
            if self._want_followers:
                self._connect_followers()
        except BaseException:
            self.disconnect()
            raise

    def disconnect(self) -> None:
        try:
            prev_int = signal.signal(signal.SIGINT, signal.SIG_IGN)
        except ValueError:
            prev_int = None
        try:
            if self.robot is not None:
                try:
                    if isinstance(self.robot, BiExtendedSOFollower):
                        for arm in (self.robot.left_arm, self.robot.right_arm):
                            if arm.bus.is_connected:
                                arm.disconnect()
                    elif self.robot.bus.is_connected:
                        self.robot.disconnect()
                except Exception as exc:
                    logger.error("Error disconnecting follower(s): %s", exc)
                self.robot = None

            if self.leader is not None:
                try:
                    if isinstance(self.leader, BiExtendedSOLeader):
                        for arm in (self.leader.left_arm, self.leader.right_arm):
                            if arm.bus.is_connected:
                                arm.disconnect()
                    elif self.leader.bus.is_connected:
                        self.leader.disconnect()
                except Exception as exc:
                    logger.error("Error disconnecting leader(s): %s", exc)
                self.leader = None
        finally:
            if prev_int is not None:
                signal.signal(signal.SIGINT, prev_int)

    def _active_sides(self) -> tuple[str, ...]:
        return ("left", "right") if self.arms == "both" else (self.arms,)

    def _check_device_paths(self) -> None:
        missing: list[str] = []
        perms: list[str] = []

        roles: list[str] = []
        for side in self._active_sides():
            if self._want_followers:
                roles.append(f"{side}_follower")
            if self._want_leaders:
                roles.append(f"{side}_leader")

        for role in roles:
            arm = self.cfg.get_arm(role)
            p = Path(arm.port)
            if not p.exists():
                missing.append(f"{role} ({arm.id}) at {arm.port}")
            elif not os.access(p, os.R_OK | os.W_OK):
                perms.append(f"{role} at {arm.port} -> {os.path.realpath(arm.port)}")

        if self._want_cameras:
            for key, spec in self.cfg.cameras.items():
                if not spec.enabled or spec.backend != "opencv":
                    continue
                if spec.attach_to in ("left", "right") and spec.attach_to not in self._active_sides():
                    continue
                if str(spec.path_or_serial).isdigit():
                    continue
                cp = Path(spec.path_or_serial)
                if not cp.exists():
                    missing.append(f"camera '{key}' at {spec.path_or_serial}")
                elif not os.access(cp, os.R_OK | os.W_OK):
                    perms.append(f"camera '{key}' at {spec.path_or_serial}")

        if perms:
            raise DeviceMissing(
                "Permission denied on device(s):\n  "
                + "\n  ".join(perms)
                + "\nFix with: sudo chmod a+rw /dev/ttyACM* /dev/ttyUSB* /dev/video*"
            )
        if missing:
            serial_dir = Path("/dev/serial/by-id")
            found = sorted(p.name for p in serial_dir.glob("*")) if serial_dir.is_dir() else []
            hint = f"Found in /dev/serial/by-id/: {found}" if found else "/dev/serial/by-id/ is empty"
            raise DeviceMissing(
                "Missing hardware device(s):\n  "
                + "\n  ".join(missing)
                + f"\n{hint}\nRun `python scripts/find_ports.py` or `python scripts/check_hardware.py --discover`."
            )

    def _lock_cameras(self) -> None:
        has_opencv = any(s.enabled and s.backend == "opencv" for s in self.cfg.cameras.values())
        if not has_opencv:
            return
        script = self.cfg.camera_lock_script
        if not script.is_file() and DEFAULT_LOCK_SCRIPT.is_file():
            script = DEFAULT_LOCK_SCRIPT
        if script.is_file():
            res = subprocess.run(["bash", str(script), str(self.cfg.path)], capture_output=True, text=True)
            if res.returncode != 0:
                logger.warning("Camera lock script warning (%s): %s", res.returncode, res.stderr.strip())

    @staticmethod
    def _verify_single_arm_calibration(arm_obj: ExtendedSOFollower | ExtendedSOLeader, role: str) -> None:
        if not arm_obj.calibration or not arm_obj.calibration_fpath.is_file():
            raise CalibrationMismatch(
                f"Missing calibration file for {role} ({arm_obj.id}) at {arm_obj.calibration_fpath}.\n"
                f"Run: python scripts/calibrate.py {role.replace('_', '-')}"
            )
        expected_motors = set(arm_obj.bus.motors.keys())
        file_motors = set(arm_obj.calibration.keys())
        if file_motors != expected_motors:
            raise CalibrationMismatch(
                f"Calibration file {arm_obj.calibration_fpath} has motors {sorted(file_motors)}, "
                f"but config expects {sorted(expected_motors)}.\n"
                f"Re-calibrate with: python scripts/calibrate.py {role.replace('_', '-')}"
            )
        if not arm_obj.bus.is_calibrated:
            raise CalibrationMismatch(
                f"Live servo EEPROM on {role} ({arm_obj.config.port}) differs from {arm_obj.calibration_fpath}.\n"
                f"Verify with: python scripts/persist_calibration.py {role.replace('_', '-')} --check\n"
                f"Or write file to EEPROM: python scripts/persist_calibration.py {role.replace('_', '-')}"
            )

    def _connect_single_leader(self, leader: ExtendedSOLeader, role: str) -> None:
        leader.bus.connect()
        self._verify_single_arm_calibration(leader, role)
        leader.configure()

    def _connect_single_follower(self, follower: ExtendedSOFollower, role: str) -> None:
        follower.bus.connect()
        self._verify_single_arm_calibration(follower, role)
        for cam in follower.cameras.values():
            cam.connect()
        # ExtendedSOFollower.configure() pins Goal_Position = Present_Position before enabling torque
        follower.configure()

    def _connect_leaders(self) -> None:
        if self.arms == "both":
            bi_leader = BiExtendedSOLeader(self.cfg.to_bimanual_leader_config())
            self.leader = bi_leader
            self._connect_single_leader(bi_leader.left_arm, "left_leader")
            self._connect_single_leader(bi_leader.right_arm, "right_leader")
        else:
            single_leader = ExtendedSOLeader(self.cfg.to_single_leader_config(self.arms))
            self.leader = single_leader
            self._connect_single_leader(single_leader, f"{self.arms}_leader")

    def _connect_followers(self) -> None:
        if self.arms == "both":
            bi_robot = BiExtendedSOFollower(
                self.cfg.to_bimanual_follower_config(include_cameras=self._want_cameras)
            )
            self.robot = bi_robot
            self._connect_single_follower(bi_robot.left_arm, "left_follower")
            self._connect_single_follower(bi_robot.right_arm, "right_follower")
        else:
            single_robot = ExtendedSOFollower(
                self.cfg.to_single_follower_config(self.arms, include_cameras=self._want_cameras)
            )
            self.robot = single_robot
            self._connect_single_follower(single_robot, f"{self.arms}_follower")

        obs = self.get_observation()
        joint_pos = {k: float(v) for k, v in obs.items() if k.endswith(".pos")}
        outside = self.clamp.reset(joint_pos)
        for j in outside:
            lo, hi = self.cfg.safety.limits[j]
            logger.warning("Follower joint %s starts outside limits [%s, %s]", j, lo, hi)

    def get_observation(self) -> dict[str, Any]:
        if self.robot is None:
            raise RuntimeError("Follower(s) not connected")
        return self.robot.get_observation()

    def get_leader_action(self) -> dict[str, float]:
        if self.leader is None:
            raise RuntimeError("Leader(s) not connected")
        return {k: float(v) for k, v in self.leader.get_action().items()}

    def send(self, action: dict[str, float] | None) -> dict[str, float]:
        if self.robot is None:
            raise RuntimeError("Follower(s) not connected")
        safe_action, self.last_report = self.clamp.step(action)
        self.robot.send_action(safe_action)
        return safe_action

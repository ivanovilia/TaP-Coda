"""Hardware lifecycle for one VLA_Bot arm (follower + operator_stand leader + cameras).

Safety invariants preserved from so101-cell:
  - All device paths are verified before anything opens.
  - Never calls `robot.connect()` directly (which enables torque against raw Goal_Position=0):
    instead pins Goal_Position = Present_Position, verifies it, then calls `robot.configure()`.
  - Refuses to connect on calibration mismatch rather than silently overwriting motor EEPROM.
  - Every command goes through SafetyClamp before reaching the follower.
  - On disconnect (or SIGINT/SIGTERM), torque is disabled cleanly.
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

from vla_can_grasp.config import DEFAULT_LOCK_SCRIPT, JOINTS, RobotConfig, calibration_subdir
from vla_can_grasp.safety import ClampReport, SafetyClamp

logger = logging.getLogger(__name__)


class DeviceMissing(RuntimeError):
    """A configured serial arm or camera device is missing or cannot be opened."""


class CalibrationMismatch(RuntimeError):
    """Motor EEPROM calibration does not match the calibration file."""


class RobotCell:
    def __init__(
        self,
        cfg: RobotConfig,
        *,
        follower: bool = True,
        leader: bool = True,
        cameras: bool | list[str] = True,
        lock_cameras: bool = True,
    ):
        self.cfg = cfg
        self._want_follower = follower
        self._want_leader = leader
        self._lock_cameras = lock_cameras
        if cameras is True:
            self._camera_keys = list(dict.fromkeys(cfg.recording.camera_map.values()))
        elif cameras is False:
            self._camera_keys = []
        else:
            unknown = set(cameras) - set(cfg.cameras)
            if unknown:
                raise ValueError(f"Unknown camera keys {sorted(unknown)}; config has {sorted(cfg.cameras)}")
            self._camera_keys = list(cameras)

        self.robot = None
        self.leader = None
        self.cameras: dict[str, Any] = {}
        self.clamp = SafetyClamp(cfg.safety)
        self.last_report = ClampReport()
        self.keep_torque_on_disconnect: bool = False
        self._prev_sigterm = None

    def __enter__(self) -> RobotCell:
        try:
            self._prev_sigterm = signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
        except ValueError:
            self._prev_sigterm = None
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

    def connect(self) -> None:
        self._check_paths()
        try:
            if self._want_leader:
                self._connect_leader()
            if self._want_follower:
                self._connect_follower()
            if self._camera_keys:
                self._connect_cameras()
        except BaseException:
            self.disconnect()
            raise

    def disconnect(self) -> None:
        try:
            prev_int = signal.signal(signal.SIGINT, signal.SIG_IGN)
        except ValueError:
            prev_int = None
        errors: list[str] = []
        try:
            for key, cam in list(self.cameras.items()):
                errors += _attempt(f"camera '{key}'", cam.disconnect)
            self.cameras.clear()
            if self.robot is not None:
                if self.keep_torque_on_disconnect and hasattr(self.robot, "config"):
                    if hasattr(self.robot.config, "disable_torque_on_disconnect"):
                        self.robot.config.disable_torque_on_disconnect = False
                errors += _attempt("follower", self.robot.disconnect)
                self.robot = None
            if self.leader is not None:
                errors += _attempt("leader", self.leader.disconnect)
                self.leader = None
        finally:
            if prev_int is not None:
                signal.signal(signal.SIGINT, prev_int)
        for e in errors:
            logger.error(e)

    def get_observation(self) -> dict[str, Any]:
        """Read follower joint positions, gripper load, and RGB camera frames."""
        obs: dict[str, Any] = {}
        if self.robot is not None:
            bus = self.robot.bus
            pos = bus.sync_read("Present_Position", num_retry=self.robot.config.num_read_retries)
            obs.update({f"{j}.pos": float(v) for j, v in pos.items()})
            load = bus.sync_read("Present_Load", "gripper", normalize=False, num_retry=2)
            obs["gripper.load"] = float(load["gripper"])
        for key, cam in self.cameras.items():
            obs[key] = cam.read_latest()
        return obs

    def get_leader_action(self) -> dict[str, float]:
        if self.leader is None:
            raise RuntimeError("Leader not connected")
        return {k: float(v) for k, v in self.leader.get_action().items()}

    def send(self, action: dict[str, float] | None) -> dict[str, float]:
        if self.robot is None:
            raise RuntimeError("Follower not connected")
        out, self.last_report = self.clamp.step(action)
        self.robot.send_action(out)
        return out

    def _check_paths(self) -> None:
        arms, cams, perms = [], [], []
        side = self.cfg.arm.side
        if self._want_follower and not self.cfg.follower.port.startswith("COM"):
            if not Path(self.cfg.follower.port).exists():
                arms.append(f"{side} follower arm at {self.cfg.follower.port}")
            elif not os.access(self.cfg.follower.port, os.R_OK | os.W_OK):
                perms.append(f"{side} follower arm at {self.cfg.follower.port}")
        if self._want_leader and not self.cfg.leader.port.startswith("COM"):
            if not Path(self.cfg.leader.port).exists():
                arms.append(f"{side} leader arm at {self.cfg.leader.port}")
            elif not os.access(self.cfg.leader.port, os.R_OK | os.W_OK):
                perms.append(f"{side} leader arm at {self.cfg.leader.port}")
        for key in self._camera_keys:
            spec = self.cfg.cameras[key]
            if spec.backend == "realsense":
                continue
            path = spec.path
            if not path.isdigit():
                if not Path(path).exists():
                    cams.append(f"camera '{key}' at {path}")
                elif not os.access(path, os.R_OK | os.W_OK):
                    perms.append(f"camera '{key}' at {path}")
        if perms:
            raise DeviceMissing(
                "Permission denied opening device(s):\n  "
                + "\n  ".join(perms)
                + "\nFix: `sudo chmod a+rw /dev/ttyACM* /dev/ttyUSB* /dev/video*` or add user to dialout & video groups."
            )
        if arms or cams:
            raise DeviceMissing(
                "Not found:\n  "
                + "\n  ".join(arms + cams)
                + f"\nCheck `ls /dev/serial/by-id/` and `ls /dev/v4l/by-id/` and update {self.cfg.path}"
            )

    def _connect_leader(self) -> None:
        from lerobot_robot_vla_arms.extended_leader import ExtendedSOLeader, ExtendedSOLeaderConfig

        port = os.path.realpath(self.cfg.leader.port) if not self.cfg.leader.port.startswith("COM") else self.cfg.leader.port
        leader = ExtendedSOLeader(
            ExtendedSOLeaderConfig(
                port=port,
                id=self.cfg.leader.id,
                use_degrees=self.cfg.use_degrees,
                calibration_dir=calibration_subdir(self.cfg, "leader"),
            )
        )
        self._require_calibration_file(leader, "leader")
        leader.bus.connect()
        self.leader = leader
        self._require_matching_calibration(leader, "leader")
        leader.configure()

    def _connect_follower(self) -> None:
        from lerobot_robot_vla_arms.extended_follower import ExtendedSOFollower, ExtendedSOFollowerConfig

        port = os.path.realpath(self.cfg.follower.port) if not self.cfg.follower.port.startswith("COM") else self.cfg.follower.port
        robot = ExtendedSOFollower(
            ExtendedSOFollowerConfig(
                port=port,
                id=self.cfg.follower.id,
                use_degrees=self.cfg.use_degrees,
                calibration_dir=calibration_subdir(self.cfg, "follower"),
                connect_sync_speed=None,  # handled by Teleop/LeaderSync + SafetyClamp
            )
        )
        self._require_calibration_file(robot, "follower")
        robot.bus.connect()
        self.robot = robot
        self._require_matching_calibration(robot, "follower")

        # Pin Goal_Position to Present_Position before enabling torque so the arm never jumps.
        present_raw = robot.bus.sync_read("Present_Position", normalize=False, num_retry=2)
        robot.bus.sync_write("Goal_Position", present_raw, normalize=False)
        goal_raw = robot.bus.sync_read("Goal_Position", normalize=False, num_retry=2)
        if goal_raw != present_raw:
            raise RuntimeError(f"Follower goal did not take before enabling torque: goal={goal_raw} present={present_raw}")
        robot.configure()
        self._apply_gripper_servo_tuning(robot)

        present = robot.bus.sync_read("Present_Position", num_retry=2)
        outside = self.clamp.reset({f"{j}.pos": float(present[j]) for j in JOINTS})
        for j in outside:
            lo, hi = self.cfg.safety.limits[j]
            logger.warning(
                "Follower %s at %.1f is outside limits [%.1f, %.1f]; only inward motion allowed.",
                j, present[j], lo, hi,
            )

    def _apply_gripper_servo_tuning(self, robot) -> None:
        gs = self.cfg.gripper_servo
        if gs is None or "gripper" not in robot.bus.motors:
            return
        retries = 4
        robot.bus.disable_torque("gripper", num_retry=retries)
        try:
            robot.bus.write("P_Coefficient", "gripper", gs.p_coefficient, num_retry=retries)
            robot.bus.write("D_Coefficient", "gripper", gs.d_coefficient, num_retry=retries)
            robot.bus.write("Max_Torque_Limit", "gripper", gs.max_torque_limit, num_retry=retries)
            robot.bus.write("Protection_Current", "gripper", gs.protection_current, num_retry=retries)
            robot.bus.write("Overload_Torque", "gripper", gs.overload_torque, num_retry=retries)
            if robot.bus._has_register("gripper", "Torque_Limit"):
                robot.bus.write("Torque_Limit", "gripper", gs.max_torque_limit, num_retry=retries)
            time.sleep(0.025)
            pos_raw = robot.bus.read("Present_Position", "gripper", normalize=False, num_retry=retries)
            robot.bus.write("Goal_Position", "gripper", pos_raw, normalize=False, num_retry=retries)
        finally:
            robot.bus.enable_torque("gripper", num_retry=retries)
        logger.info(
            "Gripper servo tuned: Max_Torque_Limit=%d P=%d D=%d (Protection_Current=%d, Overload_Torque=%d)",
            gs.max_torque_limit,
            gs.p_coefficient,
            gs.d_coefficient,
            gs.protection_current,
            gs.overload_torque,
        )

    def _connect_cameras(self) -> None:
        from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig

        has_lockable_opencv = any(
            self.cfg.cameras[k].backend == "opencv" and not self.cfg.cameras[k].auto_exposure
            for k in self._camera_keys
        )
        if self._lock_cameras and has_lockable_opencv and self.cfg.camera_lock_script is not None and os.name != "nt":
            script = self.cfg.camera_lock_script
            if not script.is_file() and DEFAULT_LOCK_SCRIPT.is_file():
                script = DEFAULT_LOCK_SCRIPT
            if not script.is_file():
                raise DeviceMissing(f"Camera lock script not found: {script}")
            env = {**os.environ, "VLA_CONFIG_PATH": str(self.cfg.path)}
            res = subprocess.run(["bash", str(script)], capture_output=True, text=True, env=env)
            if res.returncode != 0:
                raise RuntimeError(f"{script} failed ({res.returncode}):\n{res.stdout}{res.stderr}")

        for key in self._camera_keys:
            spec = self.cfg.cameras[key]
            if spec.backend == "realsense":
                from lerobot.cameras.realsense import RealSenseCamera, RealSenseCameraConfig

                cam = RealSenseCamera(
                    RealSenseCameraConfig(
                        serial_number_or_name=spec.path,
                        width=spec.width,
                        height=spec.height,
                        fps=spec.fps,
                        use_depth=spec.use_depth,
                        warmup_s=int(spec.warmup_s),
                    )
                )
            else:
                idx_or_path = int(spec.path) if spec.path.isdigit() else Path(spec.path)
                cam = OpenCVCamera(
                    OpenCVCameraConfig(
                        index_or_path=idx_or_path,
                        width=spec.width,
                        height=spec.height,
                        fps=spec.fps,
                        fourcc=spec.fourcc,
                        warmup_s=int(spec.warmup_s),
                    )
                )
            try:
                cam.connect()
            except Exception as e:
                raise DeviceMissing(f"Camera '{key}' ({spec.backend} {spec.path}) failed to open: {e}") from e
            self.cameras[key] = cam
            if (
                spec.backend == "opencv"
                and not spec.auto_exposure
                and self._lock_cameras
                and self.cfg.camera_lock_script is not None
                and os.name != "nt"
            ):
                _verify_camera_locked(key, spec.path)

    def _require_calibration_file(self, device, role: str) -> None:
        if not device.calibration:
            raise CalibrationMismatch(
                f"No calibration file for {self.cfg.arm.side} {role} at {device.calibration_fpath}. "
                "Calibrate the arm with `lerobot-calibrate` first."
            )

    def _require_matching_calibration(self, device, role: str) -> None:
        if device.bus.is_calibrated:
            return
        eeprom = device.bus.read_calibration()
        diffs = [
            f"    {j:14s} file {c.homing_offset}/{c.range_min}/{c.range_max}"
            f"  motors {eeprom[j].homing_offset}/{eeprom[j].range_min}/{eeprom[j].range_max}"
            for j, c in device.calibration.items()
            if j in eeprom
            and (c.homing_offset, c.range_min, c.range_max)
            != (eeprom[j].homing_offset, eeprom[j].range_min, eeprom[j].range_max)
        ]
        raise CalibrationMismatch(
            f"The {self.cfg.arm.side} {role}'s motor EEPROM does not match {device.calibration_fpath}:\n"
            + "\n".join(diffs)
            + "\nRefusing to connect in the wrong frame. Re-verify calibration before continuing."
        )

    def _restore_sigterm(self) -> None:
        if self._prev_sigterm is not None:
            signal.signal(signal.SIGTERM, self._prev_sigterm)
            self._prev_sigterm = None


def _raise_keyboard_interrupt(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def _attempt(what: str, fn) -> list[str]:
    try:
        fn()
        return []
    except Exception as e:
        return [f"Error disconnecting {what}: {type(e).__name__}: {e}"]


def _verify_camera_locked(key: str, path: str) -> None:
    try:
        res = subprocess.run(["v4l2-ctl", "-d", path, "-l"], capture_output=True, text=True, check=True)
    except FileNotFoundError:
        logger.warning("v4l2-ctl not found; skipping post-open lock verification for camera '%s'.", key)
        return
    ctrls: dict[str, str] = {}
    for line in res.stdout.splitlines():
        parts = line.split()
        if len(parts) > 1 and "value=" in line:
            ctrls[parts[0]] = line.split("value=")[1].split()[0]
    problems = []
    if ctrls.get("auto_exposure") not in (None, "1"):
        problems.append(f"auto_exposure={ctrls['auto_exposure']} (want 1, manual)")
    if ctrls.get("white_balance_automatic") not in (None, "0"):
        problems.append(f"white_balance_automatic={ctrls['white_balance_automatic']} (want 0)")
    if problems:
        raise RuntimeError(
            f"Camera '{key}' is not locked after opening: {', '.join(problems)}. "
            "Check scripts/lock_cameras.sh or pass --no-camera-lock."
        )

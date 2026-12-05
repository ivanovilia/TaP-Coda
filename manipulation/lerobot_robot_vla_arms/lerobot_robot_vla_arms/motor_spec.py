"""Configurable motor chain builder and standard calibration helpers for extended SO-101 arms."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from .motor_bus import DriveMode, SerialMotorsBus

logger = logging.getLogger(__name__)

BASE_PAN_ID = 7
BASE_PAN_NAME = "base_pan"

# Stock SO-101 motor chain (IDs 1..6)
DEFAULT_BASE_MOTORS: tuple[tuple[str, int], ...] = (
    ("shoulder_pan", 1),
    ("shoulder_lift", 2),
    ("elbow_flex", 3),
    ("wrist_flex", 4),
    ("wrist_roll", 5),
    ("gripper", 6),
)

DEFAULT_GRIPPER_MOTORS: list[str] = ["gripper"]
DEFAULT_FULL_TURN_MOTORS: list[str] = ["wrist_roll"]

EXTENDED_HOMING_DIAGRAM = r"""
       ╭─────┬────────────────────┬──────╮ ◉╲═════╗   <- gripper (ID 6, half-open)
       │     │      forearm       │  ▤▤  │╤══╲════╝
       ╰┬───┬┴────────────────────┴──────┴┴═══════╝
        │   │   wrist_flex (ID 4) + wrist_roll (ID 5, full-turn)
        │   │
        │   │   elbow_flex (ID 3) + shoulder_lift (ID 2)
        │   │
   ╭────┴───┴────╮
   │  shoulder 1 │  <- shoulder_pan (ID 1)
   ╰──┬───────┬──╯
  ╭───┴───────┴───╮
  │  base_pan (7) │ <- +1 DOF rotating base (ID 7): place at SAFE ARC CENTER!
  ╰───────────────╯
"""


@dataclass
class ExtendedMotorChainMixin:
    """Dataclass mixin enabling runtime/CLI customization of the arm motor chain and calibration.

    All fields can be set via standard LeRobot ``draccus`` CLI flags
    (e.g. ``--robot.base_pan_id=7``, ``--robot.inverted_motors='["base_pan"]'``,
    ``--robot.extra_motors='{"torso_yaw": 8}'``, ``--robot.include_base_pan=false``)
    or in YAML/JSON config files passed via ``--config_path=...``.
    """

    # +1 DOF rotating base joint (motor ID 7 by default)
    include_base_pan: bool = True
    base_pan_name: str = BASE_PAN_NAME
    base_pan_id: int = BASE_PAN_ID
    default_motor_model: str = "sts3215"

    # Optional overrides for arbitrary hardware topology changes:
    # - motor_id_overrides: {"shoulder_pan": 11, ...} changes bus IDs of existing joints
    # - extra_motors: {"extra_joint": 8, ...} appends additional joints to the daisy-chain
    # - disabled_motors: ["wrist_roll", ...] removes joints from the daisy-chain
    # - motor_models: {"base_pan": "sts3215", ...} overrides model per joint
    motor_id_overrides: dict[str, int] = field(default_factory=dict)
    extra_motors: dict[str, int] = field(default_factory=dict)
    disabled_motors: list[str] = field(default_factory=list)
    motor_models: dict[str, str] = field(default_factory=dict)

    # Normalization & standard calibration options:
    gripper_motors: list[str] = field(default_factory=lambda: list(DEFAULT_GRIPPER_MOTORS))
    full_turn_motors: list[str] = field(default_factory=lambda: list(DEFAULT_FULL_TURN_MOTORS))
    inverted_motors: list[str] = field(default_factory=list)

    # Subset of motors to calibrate (None = standard full calibration of every motor on the bus)
    calibrate_motors: list[str] | None = None

    # Lock STS3215 EEPROM (Lock=1) and verify read-back after writing calibration
    lock_eeprom_after_calibrate: bool = True


def build_motors_dict(cfg: ExtendedMotorChainMixin, *, use_degrees: bool = True) -> dict[str, Motor]:
    """Construct the ordered ``dict[str, Motor]`` from an ``ExtendedMotorChainMixin`` config."""
    norm_body = MotorNormMode.DEGREES if use_degrees else MotorNormMode.RANGE_M100_100
    disabled = set(cfg.disabled_motors)
    gripper_set = set(cfg.gripper_motors)

    ordered_pairs: list[tuple[str, int]] = []
    if cfg.include_base_pan and cfg.base_pan_name not in disabled:
        ordered_pairs.append((cfg.base_pan_name, int(cfg.base_pan_id)))

    for name, default_id in DEFAULT_BASE_MOTORS:
        if name not in disabled and all(existing != name for existing, _ in ordered_pairs):
            ordered_pairs.append((name, int(default_id)))

    for name, extra_id in cfg.extra_motors.items():
        if name in disabled:
            continue
        ordered_pairs = [(n, i) for n, i in ordered_pairs if n != name]
        ordered_pairs.append((name, int(extra_id)))

    motors: dict[str, Motor] = {}
    seen_ids: dict[int, str] = {}
    for name, motor_id in ordered_pairs:
        final_id = int(cfg.motor_id_overrides.get(name, motor_id))
        if not 1 <= final_id <= 253:
            raise ValueError(f"Motor '{name}' has invalid bus ID {final_id} (must be 1..253).")
        if final_id in seen_ids:
            raise ValueError(
                f"Duplicate motor ID {final_id} assigned to both '{seen_ids[final_id]}' and '{name}'."
            )
        seen_ids[final_id] = name
        model = cfg.motor_models.get(name, cfg.default_motor_model)
        norm_mode = MotorNormMode.RANGE_0_100 if name in gripper_set else norm_body
        motors[name] = Motor(final_id, model, norm_mode)

    if not motors:
        raise ValueError("Motor chain is empty after applying configuration.")

    return motors


def find_pids_holding_port(port: str) -> list[tuple[int, str]]:
    """Return `(pid, cmdline)` of processes holding `port` open on Linux."""
    real = os.path.realpath(port)
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return []
    my_pid = os.getpid()
    holders: list[tuple[int, str]] = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == my_pid:
            continue
        fd_dir = entry / "fd"
        try:
            for fd in fd_dir.iterdir():
                if os.path.realpath(fd) == real:
                    cmd = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode(errors="replace").strip()
                    holders.append((pid, cmd))
                    break
        except OSError:
            continue
    return holders


def persist_and_verify_calibration(
    bus: SerialMotorsBus,
    calibration: dict[str, MotorCalibration],
    *,
    lock_eeprom: bool = True,
) -> None:
    """Ensure calibration is written with torque off, EEPROM locked (Lock=1), and verified by read-back."""
    bus.disable_torque(num_retry=4)
    bus.write_calibration(calibration)
    if lock_eeprom:
        for motor in bus.motors:
            if bus._has_register(motor, "Lock"):
                bus.write("Lock", motor, 1, normalize=False, num_retry=4)
    time.sleep(0.025)

    live = bus.read_calibration()
    mismatches: list[str] = []
    for motor, expected in calibration.items():
        got = live.get(motor)
        if got is None:
            mismatches.append(f"{motor}: missing from read-back")
            continue
        for attr in ("homing_offset", "range_min", "range_max"):
            exp_val = getattr(expected, attr)
            got_val = getattr(got, attr)
            if exp_val != got_val:
                mismatches.append(f"{motor}.{attr}: expected {exp_val}, read {got_val}")
    if mismatches:
        raise RuntimeError(
            "Calibration EEPROM read-back mismatch after write:\n  " + "\n  ".join(mismatches)
        )


def run_configurable_calibration(device: Any, cfg: ExtendedMotorChainMixin) -> None:
    """Execute standard LeRobot interactive calibration while honoring config overrides."""
    bus: SerialMotorsBus = device.bus
    motor_names = list(bus.motors.keys())

    target_motors = list(cfg.calibrate_motors) if cfg.calibrate_motors else motor_names
    unknown = [m for m in target_motors if m not in bus.motors]
    if unknown:
        raise ValueError(f"calibrate_motors contains unknown motor(s) {unknown}; bus has {motor_names}")

    # Full-bus calibration: offer LeRobot's standard "press ENTER to use file or 'c' to calibrate" prompt
    if target_motors == motor_names and device.calibration and set(device.calibration) == set(motor_names):
        while True:
            answer = input(
                f"Press ENTER to apply {device.calibration_fpath} to the motors, "
                "or type 'c' and press ENTER to recalibrate: "
            ).strip().lower()
            if answer in ("", "c"):
                break
            print("Unrecognized choice. Press ENTER to apply the file, or c to recalibrate.")
        if answer == "":
            logger.info(f"Writing calibration file associated with the id {device.id} to the motors")
            # Preserve drive_mode from file while writing offsets/limits + locking EEPROM
            persist_and_verify_calibration(
                bus,
                device.calibration,
                lock_eeprom=cfg.lock_eeprom_after_calibrate,
            )
            print(f"Calibration verified in motor EEPROM from {device.calibration_fpath}")
            return

    full_turn = [m for m in cfg.full_turn_motors if m in target_motors]
    inverted = [m for m in cfg.inverted_motors if m in target_motors]

    print(EXTENDED_HOMING_DIAGRAM)
    print(f"Calibrating {device} (id={device.id}) | joints={target_motors}")
    if full_turn:
        print(f"  Full-turn joints (0..4095 automatic): {full_turn}")
    if inverted:
        print(f"  Inverted joints (drive_mode=1):       {inverted}")
    print("  Tip: Hold base_pan in the middle of its safe cable/body arc before pressing ENTER.")

    recorded_cal = bus.record_calibration(
        "position",
        full_turn_motors=full_turn,
        inverted_motors=inverted,
        motors=target_motors,
    )

    if target_motors != motor_names:
        # Merge partial recalibration into existing bus calibration
        base_cal = dict(device.calibration) if set(device.calibration) == set(motor_names) else bus.read_calibration()
        for m in motor_names:
            if m not in recorded_cal and m not in base_cal:
                raise RuntimeError(
                    f"Cannot merge partial calibration: motor '{m}' has no existing calibration."
                )
        merged: dict[str, MotorCalibration] = {}
        for m in motor_names:
            if m in recorded_cal:
                merged[m] = recorded_cal[m]
            else:
                prev = base_cal[m]
                dm = DriveMode.INVERTED.value if m in cfg.inverted_motors else prev.drive_mode
                merged[m] = MotorCalibration(
                    id=bus.motors[m].id,
                    drive_mode=dm,
                    homing_offset=int(prev.homing_offset),
                    range_min=int(prev.range_min),
                    range_max=int(prev.range_max),
                )
        device.calibration = merged
    else:
        device.calibration = recorded_cal

    persist_and_verify_calibration(
        bus,
        device.calibration,
        lock_eeprom=cfg.lock_eeprom_after_calibrate,
    )
    device._save_calibration()
    print("Calibration saved and verified in EEPROM ->", device.calibration_fpath)

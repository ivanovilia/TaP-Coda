#!/usr/bin/env python3
"""Preflight & hardware diagnostic for VLA_Bot 2x 7-DOF LeRobot setup.

Usage:
    python scripts/check_hardware.py                 # full environment + config + calibration check
    python scripts/check_hardware.py --discover      # also print discovered USB serial & camera paths
    python scripts/check_hardware.py --ping          # also ping servo IDs 1..7 on configured ports
    python scripts/check_hardware.py --strict        # exit 1 on warnings as well as failures
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _status(tag: str, msg: str) -> None:
    colours = {"OK": "\033[32m", "WARN": "\033[33m", "FAIL": "\033[31m", "INFO": "\033[36m"}
    reset = "\033[0m"
    use_colour = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None
    prefix = f"{colours.get(tag, '')}[{tag:4s}]{reset}" if use_colour else f"[{tag:4s}]"
    print(f"  {prefix} {msg}")


def check_env_and_plugin() -> tuple[int, int]:
    fails = warns = 0
    print("=== 1. Python, LeRobot & Plugin Registration ===")
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    conda_env = os.environ.get("CONDA_DEFAULT_ENV", "")
    _status(
        "OK" if sys.version_info >= (3, 10) else "FAIL",
        f"Python {py_ver} ({sys.executable})" + (f" [conda: {conda_env}]" if conda_env else ""),
    )
    if sys.version_info < (3, 10):
        fails += 1

    py_path = os.environ.get("PYTHONPATH", "")
    if "/opt/ros" in py_path:
        _status("WARN", f"PYTHONPATH contains ROS paths ({py_path}); use ./run.sh or `unset PYTHONPATH`")
        warns += 1
    else:
        _status("OK", "No ROS PYTHONPATH conflict")

    for mod_name, label, req in (
        ("yaml", "PyYAML", True),
        ("numpy", "NumPy", True),
        ("draccus", "draccus", True),
        ("lerobot", "LeRobot", True),
        ("torch", "PyTorch", False),
        ("cv2", "OpenCV", False),
        ("pyrealsense2", "pyrealsense2 (RealSense overhead camera)", False),
    ):
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "installed")
            extra = ""
            if mod_name == "torch":
                cuda = mod.cuda.is_available()
                extra = f" (CUDA: {mod.cuda.get_device_name(0) if cuda else 'CPU only'})"
            _status("OK", f"{label}: {ver}{extra}")
        except ImportError:
            _status("FAIL" if req else "WARN", f"{label} ({mod_name}) not installed")
            if req:
                fails += 1
            else:
                warns += 1

    try:
        from lerobot.motors import Motor, MotorNormMode
        from lerobot_robot_vla_arms.motor_bus import SerialMotorsBus
        from lerobot.robots.config import RobotConfig
        from lerobot.teleoperators.config import TeleoperatorConfig
        from lerobot.utils.import_utils import register_third_party_plugins

        register_third_party_plugins()
        import lerobot_robot_vla_arms  # noqa: F401

        robot_types = set(RobotConfig.get_known_choices().keys())
        teleop_types = set(TeleoperatorConfig.get_known_choices().keys())
        need_r = {"extended_so101_follower", "bi_extended_so101_follower"}
        need_t = {"extended_so101_leader", "bi_extended_so101_leader"}
        if need_r.issubset(robot_types) and need_t.issubset(teleop_types):
            _status("OK", f"Plugin registered: robots={sorted(need_r)}, teleops={sorted(need_t)}")
        else:
            _status("FAIL", f"Plugin types missing! Run `./install.sh` (pip install -e . --no-deps)")
            fails += 1

        bus = SerialMotorsBus(
            port="/dev/null", motors={"base_pan": Motor(7, "sts3215", MotorNormMode.DEGREES)}
        )
        req_regs = (
            "P_Coefficient",
            "D_Coefficient",
            "I_Coefficient",
            "Acceleration",
            "Goal_Velocity",
            "CW_Dead_Zone",
            "CCW_Dead_Zone",
            "Lock",
            "Homing_Offset",
            "Min_Position_Limit",
            "Max_Position_Limit",
        )
        missing_regs = [r for r in req_regs if not bus._has_register("base_pan", r)]
        if missing_regs:
            _status("FAIL", f"Missing STS3215 registers: {missing_regs}")
            fails += 1
        else:
            _status("OK", "STS3215 control table verified (PID, Acceleration, Dead_Zone, Lock, Calibration)")
    except Exception as exc:
        _status("FAIL", f"Plugin/register check failed: {exc}")
        fails += 1

    return fails, warns


def check_permissions() -> tuple[int, int]:
    fails = warns = 0
    print("\n=== 2. OS & Permissions ===")
    _status("INFO", f"Platform: {platform.system()} {platform.release()}")
    if platform.system() != "Linux":
        return fails, warns

    if shutil.which("v4l2-ctl"):
        _status("OK", "v4l2-ctl installed")
    else:
        _status("WARN", "v4l2-ctl not installed (`sudo apt install v4l-utils`)")
        warns += 1

    try:
        import grp
        import pwd

        user = pwd.getpwuid(os.getuid()).pw_name
        gids = set(os.getgroups()) | {os.getgid()}
        for grp_name in ("dialout", "video"):
            g = grp.getgrnam(grp_name)
            if g.gr_gid in gids or user in g.gr_mem:
                _status("OK", f"User '{user}' is in '{grp_name}' group")
            else:
                _status("WARN", f"User '{user}' not in '{grp_name}' (`sudo usermod -aG {grp_name} $USER`)")
                warns += 1
    except Exception:
        pass

    rules = Path("/etc/udev/rules.d/99-vla-bot.rules")
    if rules.is_file():
        named = sorted(p.name for p in Path("/dev/vla_bot").glob("*")) if Path("/dev/vla_bot").is_dir() else []
        _status("OK", f"udev rules installed ({rules}); /dev/vla_bot: {named or 'no devices plugged'}")
    else:
        _status("WARN", "Persistent permissions not installed: ./run.sh scan --assign && ./run.sh permissions")
        warns += 1
    return fails, warns


def check_config_and_calibrations(config_path: str, *, discover: bool, ping: bool) -> tuple[int, int]:
    fails = warns = 0
    print("\n=== 3. Configuration & Calibrations ===")
    from lerobot_robot_vla_arms.bench_config import DEFAULT_LEROBOT_CONFIG_DIR, load_bench_config
    from scripts.find_ports import list_serial_by_id, list_v4l_by_id, ping_arm_servos

    try:
        cfg = load_bench_config(config_path)
        _status("OK", f"Loaded {cfg.path}")
    except Exception as exc:
        _status("FAIL", f"Invalid config: {exc}")
        return 1, warns

    lr_files = sorted(DEFAULT_LEROBOT_CONFIG_DIR.glob("*.yaml"))
    if lr_files:
        _status("OK", f"{len(lr_files)} generated LeRobot config(s) in {DEFAULT_LEROBOT_CONFIG_DIR}")
    else:
        _status("WARN", "No generated configs in config/lerobot/ yet — run `python scripts/make_lerobot_config.py`")
        warns += 1

    for role in ("left_follower", "right_follower", "left_leader", "right_leader"):
        arm = cfg.get_arm(role)
        expected_joints = arm.joint_names(use_degrees=cfg.use_degrees)
        cal_file = cfg.calibration_file_for(role)
        if cal_file.is_file():
            data = json.loads(cal_file.read_text(encoding="utf-8"))
            if list(data.keys()) == expected_joints or set(data.keys()) == set(expected_joints):
                _status("OK", f"{role:15s} calibration OK ({len(data)} joints): {cal_file}")
            else:
                _status(
                    "WARN",
                    f"{role:15s} calibration joints {list(data.keys())} != expected {expected_joints}",
                )
                warns += 1
        else:
            _status(
                "WARN",
                f"{role:15s} NOT CALIBRATED YET (missing {cal_file.name}) -> run `python scripts/calibrate.py {role.replace('_', '-')}`",
            )
            warns += 1

    print("\n=== 4. Hardware Ports ===")
    for role in ("left_follower", "right_follower", "left_leader", "right_leader"):
        arm = cfg.get_arm(role)
        p = Path(arm.port)
        if p.exists():
            if os.access(p, os.R_OK | os.W_OK):
                _status("OK", f"{role:15s} connected at {arm.port} -> {os.path.realpath(arm.port)}")
                if ping:
                    expected_ids = tuple(m.id for m in __import__("lerobot_robot_vla_arms").build_motors_dict(arm, use_degrees=cfg.use_degrees).values())
                    found_ids = ping_arm_servos(arm.port, expected_ids=expected_ids)
                    tag = "OK" if set(found_ids) == set(expected_ids) else "WARN"
                    _status(tag, f"  servos responding on {role}: {found_ids} (expected {list(expected_ids)})")
                    if tag != "OK":
                        warns += 1
            else:
                _status("FAIL", f"{role:15s} permission denied at {arm.port}")
                fails += 1
        else:
            _status("WARN", f"{role:15s} unplugged ({arm.port})")
            warns += 1

    rs_serials: set[str] | None = None
    for key, spec in cfg.cameras.items():
        if not spec.enabled:
            _status("INFO", f"camera {key:11s} disabled in config (enable via ./run.sh scan --assign)")
            continue
        if spec.backend == "realsense":
            if rs_serials is None:
                from lerobot_robot_vla_arms.devices import discover_realsense

                rs_serials = {r.serial for r in discover_realsense()}
            if spec.path_or_serial in rs_serials:
                _status("OK", f"camera {key:11s} RealSense {spec.path_or_serial} connected (depth={'on' if spec.use_depth else 'off'})")
            else:
                _status("WARN", f"camera {key:11s} RealSense {spec.path_or_serial} not found (seen: {sorted(rs_serials) or 'none'})")
                warns += 1
            continue
        cp = Path(spec.path_or_serial)
        if spec.path_or_serial.isdigit() or (cp.exists() and os.access(cp, os.R_OK | os.W_OK)):
            _status("OK", f"camera {key:11s} {spec.path_or_serial} -> {os.path.realpath(spec.path_or_serial)}")
        elif cp.exists():
            _status("FAIL", f"camera {key:11s} permission denied at {spec.path_or_serial}")
            fails += 1
        else:
            _status("WARN", f"camera {key:11s} unplugged ({spec.path_or_serial})")
            warns += 1

    if discover:
        print("\n=== 5. Discovered USB Devices ===")
        serials = list_serial_by_id()
        if serials:
            for s in serials:
                _status("INFO", f"serial: {s} -> {os.path.realpath(s)}")
                if ping and os.access(s, os.R_OK | os.W_OK):
                    _status("INFO", f"  servo IDs: {ping_arm_servos(s)}")
        else:
            _status("INFO", "No /dev/serial/by-id devices currently plugged in")
        for v in list_v4l_by_id():
            _status("INFO", f"camera: {v} -> {os.path.realpath(v)}")

    return fails, warns


def main() -> None:
    from lerobot_robot_vla_arms.bench_config import DEFAULT_CONFIG_PATH

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    p.add_argument("--discover", action="store_true", help="List all plugged-in /dev/serial/by-id & /dev/v4l/by-id devices")
    p.add_argument("--ping", action="store_true", help="Ping STS3215 servo IDs 1..7 on connected serial ports")
    p.add_argument("--strict", action="store_true", help="Exit 1 on warnings too")
    args = p.parse_args()

    f1, w1 = check_env_and_plugin()
    f2, w2 = check_permissions()
    f3, w3 = check_config_and_calibrations(args.config, discover=args.discover, ping=args.ping)

    fails = f1 + f2 + f3
    warns = w1 + w2 + w3
    print(f"\nSummary: {fails} failure(s), {warns} warning(s).")
    if fails > 0 or (args.strict and warns > 0):
        sys.exit(1)


if __name__ == "__main__":
    main()

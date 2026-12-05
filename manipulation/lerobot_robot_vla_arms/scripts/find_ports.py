#!/usr/bin/env python3
"""Interactive USB port finder & mapper for 2x follower + 2x leader arms.

Modes:
    # List currently connected /dev/serial/by-id and /dev/v4l/by-id devices (and ping servos):
    python scripts/find_ports.py --list --ping

    # Interactive step-by-step wizard (unplug/replug each arm to bind its /dev/serial/by-id path,
    # save to config/robot.yaml, and regenerate standard LeRobot configs):
    python scripts/find_ports.py --interactive
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lerobot.motors import Motor, MotorNormMode
from lerobot_robot_vla_arms.motor_bus import SerialMotorsBus

from lerobot_robot_vla_arms.bench_config import DEFAULT_CONFIG_PATH, resolve_path

ARM_ROLES = (
    ("left_follower", "LEFT FOLLOWER (12 V, on robot left)"),
    ("right_follower", "RIGHT FOLLOWER (12 V, on robot right)"),
    ("left_leader", "LEFT LEADER (5 V, operator left)"),
    ("right_leader", "RIGHT LEADER (5 V, operator right)"),
)


def list_serial_by_id() -> list[str]:
    d = Path("/dev/serial/by-id")
    if not d.is_dir():
        return []
    return sorted(str(p) for p in d.iterdir())


def list_v4l_by_id() -> list[str]:
    d = Path("/dev/v4l/by-id")
    if not d.is_dir():
        return []
    return sorted(str(p) for p in d.glob("*-video-index0"))


def ping_arm_servos(port: str, expected_ids: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7)) -> list[int]:
    real_port = os.path.realpath(port)
    motors = {f"m{i}": Motor(i, "sts3215", MotorNormMode.DEGREES) for i in expected_ids}
    bus = SerialMotorsBus(port=real_port, motors=motors)
    found: list[int] = []
    try:
        bus._connect(handshake=False)
        for i in expected_ids:
            try:
                model = bus.ping(i, num_retry=1)
                if model is not None:
                    found.append(i)
            except Exception:
                pass
    except Exception as exc:
        print(f"    [WARN] Could not open {port} ({real_port}): {exc}")
    finally:
        if bus.is_connected:
            bus.disconnect(disable_torque=False)
    return found


def print_discovered(*, ping: bool = False) -> None:
    serials = list_serial_by_id()
    print("=== USB Serial Ports (/dev/serial/by-id) ===")
    if not serials:
        print("  (none found — check USB cables and power)")
    for s in serials:
        real = os.path.realpath(s)
        rw = "rw" if os.access(s, os.R_OK | os.W_OK) else "NO PERMISSION (sudo chmod a+rw /dev/ttyACM* /dev/ttyUSB*)"
        print(f"  {s} -> {real} [{rw}]")
        if ping and os.access(s, os.R_OK | os.W_OK):
            ids = ping_arm_servos(s)
            print(f"    STS3215 IDs responding: {ids if ids else 'none (not a Feetech bus or unpowered)'}")

    cams = list_v4l_by_id()
    print("\n=== V4L2 Cameras (/dev/v4l/by-id/*-video-index0) ===")
    if not cams:
        print("  (none found)")
    for c in cams:
        print(f"  {c} -> {os.path.realpath(c)}")

    try:
        import pyrealsense2 as rs  # type: ignore

        ctx = rs.context()
        devs = list(ctx.query_devices())
        if devs:
            print("\n=== Intel RealSense Cameras ===")
            for dev in devs:
                print(
                    f"  {dev.get_info(rs.camera_info.name)} "
                    f"(serial: {dev.get_info(rs.camera_info.serial_number)})"
                )
    except ImportError:
        pass


def interactive_wizard(cfg_path: Path, roles_filter: list[str] | None = None) -> None:
    if not sys.stdin.isatty():
        raise SystemExit("--interactive requires an interactive terminal.")

    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    devices = raw.setdefault("devices", {})

    selected_roles = [r for r in ARM_ROLES if not roles_filter or r[0] in roles_filter]
    print("Interactive USB port mapping (uses persistent /dev/serial/by-id/ symlinks).")
    print("Press ENTER on any step to skip that arm and keep its current port.\n")

    assigned: dict[str, str] = {}
    for role, label in selected_roles:
        current_port = (devices.get(role) or {}).get("port", "")
        print(f"--- {label} ---")
        print(f"  Current port in {cfg_path.name}: {current_port}")
        ans = input(
            "  Ensure this arm's USB cable is PLUGGED IN, then press ENTER (or type 's' + ENTER to skip): "
        ).strip().lower()
        if ans == "s":
            print("  Skipped.\n")
            continue

        before = set(list_serial_by_id())
        if not before:
            print("  [WARN] /dev/serial/by-id/ is empty right now. Plug in the USB cable first!")
            input("  Plug in the USB cable now and press ENTER...")
            after_plug = set(list_serial_by_id())
            if len(after_plug) == 1:
                detected = next(iter(after_plug))
                devices.setdefault(role, {})["port"] = detected
                assigned[role] = detected
                print(f"  [OK] Detected {role} -> {detected}\n")
                continue
            before = after_plug

        input("  Now UNPLUG ONLY this arm's USB cable and press ENTER...")
        time.sleep(0.5)
        after_unplug = set(list_serial_by_id())
        removed = sorted(before - after_unplug)

        if len(removed) != 1:
            print(f"  [WARN] Expected 1 removed port, saw {removed}. Replug cable and try again if needed.\n")
            input("  Replug the USB cable and press ENTER...")
            continue

        detected = removed[0]
        input(f"  Found: {detected}\n  REPLUG the USB cable now and press ENTER...")
        time.sleep(1.0)
        if not Path(detected).exists():
            print(f"  [WARN] {detected} did not reappear yet; waiting 2 s...")
            time.sleep(2.0)

        if Path(detected).exists() and os.access(detected, os.R_OK | os.W_OK):
            ids = ping_arm_servos(detected)
            print(f"  Servos responding on {detected}: {ids}")
            if ids and 7 not in ids:
                print("  [NOTE] Motor ID 7 (base_pan) did not reply — run `python scripts/setup_motors.py` if new.")

        devices.setdefault(role, {})["port"] = detected
        assigned[role] = detected
        print(f"  [OK] Bound {role} -> {detected}\n")

    if assigned:
        cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8")
        print(f"[OK] Saved updated port(s) to {cfg_path}:")
        for r, p in assigned.items():
            print(f"  {r}: {p}")
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "make_lerobot_config.py"), "--config", str(cfg_path)],
            check=True,
        )
    else:
        print("No changes made.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    p.add_argument("--list", action="store_true", help="List connected USB serial & camera devices")
    p.add_argument("--ping", action="store_true", help="With --list: ping Feetech servo IDs 1..7 on each serial port")
    p.add_argument("--interactive", action="store_true", help="Run unplug/replug wizard and update config/robot.yaml")
    p.add_argument(
        "--role",
        action="append",
        choices=[r[0] for r in ARM_ROLES],
        help="With --interactive: map only specific arm role(s)",
    )
    args = p.parse_args()

    if args.interactive:
        interactive_wizard(resolve_path(args.config), args.role)
    else:
        print_discovered(ping=args.ping)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Scan every VLA_Bot device on this laptop and (optionally) bind them to roles in config/robot.yaml.

Devices: 4 Feetech arm buses (left/right follower 12 V, left/right leader 5 V), 2 UVC wrist cameras
(global shutter) and 1 Intel RealSense overhead camera.

Examples:
    # 1. Just list what is connected (serial buses with servo IDs + supply voltage, cameras, RealSense):
    python scripts/scan_devices.py

    # 2. Guided binding - no unplugging needed:
    #    arms are identified by "move this arm now", wrist cameras by "cover this lens now",
    #    RealSense by its serial. Saves config/robot.yaml + config/device_identity.yaml and
    #    regenerates config/lerobot/*.yaml.
    python scripts/scan_devices.py --assign

    # Only re-bind some roles (e.g. after replacing the right wrist camera):
    python scripts/scan_devices.py --assign --only right_wrist

    # Machine-readable output:
    python scripts/scan_devices.py --json

After binding, install persistent names + permissions once (needs sudo):
    sudo ./scripts/install_permissions.sh
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lerobot_robot_vla_arms.devices import (  # noqa: E402
    ARM_ROLES,
    SerialPort,
    VideoCamera,
    classify_arm_voltage,
    discover_realsense,
    discover_serial_ports,
    discover_v4l_cameras,
    lsusb_realsense_present,
    pick_covered_camera,
    pick_moved_device,
)

DEFAULT_CONFIG = REPO_ROOT / "config" / "robot.yaml"
IDENTITY_FILE = REPO_ROOT / "config" / "device_identity.yaml"
SERVO_IDS = (1, 2, 3, 4, 5, 6, 7)

ARM_LABELS = {
    "left_follower": "LEFT FOLLOWER (12 V, robot's left arm)",
    "right_follower": "RIGHT FOLLOWER (12 V, robot's right arm)",
    "left_leader": "LEFT LEADER (5 V, operator's left hand)",
    "right_leader": "RIGHT LEADER (5 V, operator's right hand)",
}
WRIST_ROLES = ("left_wrist", "right_wrist")


# ----------------------------------------------------------------------------- motor bus access
class RawBus:
    """Minimal read-only Feetech bus (no calibration, never touches torque)."""

    def __init__(self, port: str, ids: tuple[int, ...] = SERVO_IDS):
        from lerobot.motors import Motor, MotorNormMode
        from lerobot_robot_vla_arms.motor_bus import SerialMotorsBus

        self.port = port
        self.ids = ids
        motors = {f"m{i}": Motor(i, "sts3215", MotorNormMode.DEGREES) for i in ids}
        self.bus = SerialMotorsBus(port=os.path.realpath(port), motors=motors)
        self.found: list[int] = []

    def open(self) -> None:
        self.bus._connect(handshake=False)

    def close(self) -> None:
        try:
            if self.bus.is_connected:
                self.bus.disconnect(disable_torque=False)
        except Exception:
            pass

    def ping_all(self) -> list[int]:
        self.found = []
        for i in self.ids:
            try:
                if self.bus.ping(i, num_retry=1) is not None:
                    self.found.append(i)
            except Exception:
                pass
        return self.found

    def voltage_dv(self) -> int | None:
        for i in self.found:
            try:
                return int(self.bus.read("Present_Voltage", f"m{i}", normalize=False))
            except Exception:
                continue
        return None

    def positions(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for i in self.found:
            try:
                out[f"m{i}"] = float(self.bus.read("Present_Position", f"m{i}", normalize=False))
            except Exception:
                pass
        return out


def probe_ports(ports: list[SerialPort], *, verbose: bool = True) -> dict[str, RawBus]:
    """Ping servos and read supply voltage on every serial port. Returns open buses with servos."""
    try:
        import lerobot.motors  # noqa: F401
    except ImportError:
        print("  [WARN] LeRobot not importable here; skipping servo ping (run via ./run.sh scan).")
        return {}
    buses: dict[str, RawBus] = {}
    for p in ports:
        if not os.access(p.dev, os.R_OK | os.W_OK):
            if verbose:
                print(f"  [WARN] no read/write permission on {p.dev}; run: sudo ./scripts/install_permissions.sh")
            continue
        rb = RawBus(p.stable_path)
        try:
            rb.open()
            p.servo_ids = rb.ping_all()
            p.voltage_dv = rb.voltage_dv()
            p.kind = classify_arm_voltage(p.voltage_dv) if p.servo_ids else "unknown"
        except Exception as exc:
            if verbose:
                print(f"  [WARN] could not open {p.stable_path}: {exc}")
            rb.close()
            continue
        if p.servo_ids:
            buses[p.dev] = rb
        else:
            rb.close()
    return buses


# ----------------------------------------------------------------------------- printing
def print_inventory(ports: list[SerialPort], cams: list[VideoCamera], rs_cams: list, cfg_raw: dict) -> None:
    devices = cfg_raw.get("devices") or {}
    configured = {os.path.realpath(str((devices.get(r) or {}).get("port", ""))): r for r in ARM_ROLES}
    print("=== Arm buses (USB serial) ===")
    if not ports:
        print("  (none) - check USB cables / arm power")
    for p in ports:
        role = configured.get(p.dev, "")
        volts = f"{p.voltage_dv / 10:.1f} V" if p.voltage_dv else "? V"
        ids = ",".join(map(str, p.servo_ids)) or "-"
        print(f"  {p.stable_path}")
        print(f"      dev={p.dev} usb={p.vendor_id}:{p.model_id} serial={p.serial or '-'} port={p.id_path or '-'}")
        print(f"      servos=[{ids}] supply={volts} -> looks like {p.kind.upper()}" + (f" | configured as {role}" if role else ""))
        if p.servo_ids and 7 not in p.servo_ids:
            print("      [NOTE] servo ID 7 (base_pan) missing: ./run.sh setup-motors <arm> --only-base-pan")

    feeds = (cfg_raw.get("cameras") or {}).get("feeds") or {}
    cam_cfg = {os.path.realpath(str(v.get("path_or_serial", ""))): k for k, v in feeds.items() if v.get("backend", "opencv") == "opencv"}
    print("\n=== UVC cameras (capture nodes) ===")
    if not cams:
        print("  (none)")
    for c in cams:
        role = cam_cfg.get(c.dev, "")
        print(f"  {c.stable_path}")
        print(
            f"      dev={c.dev} name='{c.name}' usb={c.vendor_id}:{c.model_id} serial={c.serial or '-'} port={c.id_path or '-'}"
            + (" [identical camera present -> pinned by USB port]" if c.duplicate_identity else "")
            + (f" | configured as {role}" if role else "")
        )

    print("\n=== Intel RealSense ===")
    if rs_cams:
        rs_cfg = {str(v.get("path_or_serial", "")): k for k, v in feeds.items() if v.get("backend") == "realsense"}
        for r in rs_cams:
            role = rs_cfg.get(r.serial, "")
            usb = f" USB {r.usb_type}" if r.usb_type else ""
            warn = "  [WARN] running on USB 2 - use a USB 3 port/cable" if r.usb_type.startswith("2") else ""
            print(f"  {r.name} serial={r.serial} fw={r.firmware}{usb}" + (f" | configured as {role}" if role else "") + warn)
    elif lsusb_realsense_present():
        print("  RealSense on the USB bus but pyrealsense2 is missing: pip install pyrealsense2 (in the lerobot env)")
    else:
        print("  (none)")


# ----------------------------------------------------------------------------- assignment wizard
def ask(prompt: str) -> str:
    try:
        print(prompt, end=" ", flush=True)
        return input().strip()
    except EOFError:
        raise SystemExit("Device assignment needs an interactive terminal.") from None


def choose_from(options: list[str], prompt: str) -> int | None:
    for i, o in enumerate(options, 1):
        print(f"    [{i}] {o}")
    ans = ask(f"  {prompt} (number, ENTER = skip): ")
    if ans.isdigit() and 1 <= int(ans) <= len(options):
        return int(ans) - 1
    return None


def assign_arms(ports: list[SerialPort], buses: dict[str, RawBus], roles: list[str], seconds: float) -> dict[str, SerialPort]:
    by_dev = {p.dev: p for p in ports}
    free = {dev: rb for dev, rb in buses.items()}
    result: dict[str, SerialPort] = {}
    if not free:
        print("  [FAIL] No serial bus answered a servo ping - power the arms and check cables.")
        return result
    print("\nArms: all buses are read-only (torque is never enabled).")
    for role in roles:
        if not free:
            break
        print(f"\n--- {ARM_LABELS[role]} ---")
        while True:
            label = role.replace("_", " ").upper()
            ask(f"  Keep the arms still and press ENTER when ready to move the {label}.")
            baseline = {dev: rb.positions() for dev, rb in free.items()}
            print(f"  Move the {label} now for {seconds:g} seconds.", flush=True)
            samples = []
            t_end = time.monotonic() + seconds
            while time.monotonic() < t_end:
                samples.append({dev: rb.positions() for dev, rb in free.items()})
                time.sleep(0.05)
            dev, scores = pick_moved_device(baseline, samples)
            pretty = ", ".join(f"{by_dev[d].stable_path.split('/')[-1]}={s:.0f}" for d, s in scores.items())
            if dev is None:
                print(f"  [WARN] Could not tell which arm moved (motion ticks: {pretty}).")
                ans = ask("  [r]etry, pick [m]anually, or [s]kip? ").lower()
                if ans == "m":
                    opts = list(free)
                    idx = choose_from([by_dev[d].stable_path for d in opts], "Which port is it?")
                    dev = opts[idx] if idx is not None else None
                elif ans == "s":
                    break
                else:
                    continue
            if dev is None:
                break
            port = by_dev[dev]
            want = "follower" if "follower" in role else "leader"
            if port.kind not in ("unknown", want):
                print(f"  [WARN] {port.stable_path} reads {port.voltage_dv / 10:.1f} V which looks like a {port.kind.upper()}, not a {want.upper()}!")
                if ask("  Bind it anyway? [y/N] ").lower() != "y":
                    continue
            result[role] = port
            free.pop(dev)
            print(f"  [OK] {role} -> {port.stable_path}")
            break
    return result


def _mean_brightness(frame) -> float:
    import numpy as np

    return float(np.asarray(frame, dtype=np.float32).mean())


def assign_wrist_cameras(cams: list[VideoCamera], roles: list[str], width: int, height: int) -> dict[str, VideoCamera]:
    result: dict[str, VideoCamera] = {}
    if not cams or not roles:
        return result
    try:
        import cv2
    except ImportError:
        print("  [WARN] OpenCV missing; choose wrist cameras manually.")
        cv2 = None

    caps: dict[str, Any] = {}
    if cv2 is not None:
        for c in cams:
            cap = cv2.VideoCapture(c.dev, cv2.CAP_V4L2)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if cap.isOpened():
                caps[c.dev] = cap
            else:
                print(f"  [WARN] cannot open {c.stable_path}")

    def brightness() -> dict[str, float]:
        vals: dict[str, list[float]] = {d: [] for d in caps}
        for _ in range(8):
            for d, cap in caps.items():
                ok, frame = cap.read()
                if ok and frame is not None:
                    vals[d].append(_mean_brightness(frame))
        return {d: sum(v) / len(v) for d, v in vals.items() if v}

    by_dev = {c.dev: c for c in cams}
    free = [c.dev for c in cams]
    try:
        for role in roles:
            if not free:
                break
            print(f"\n--- {role.replace('_', ' ').upper()} camera ---")
            chosen: str | None = None
            if caps:
                for _ in range(3):
                    base = {d: b for d, b in brightness().items() if d in free}
                    ask(f"  Fully COVER the {role.replace('_', ' ')} camera lens with your hand, then press ENTER...")
                    cur = {d: b for d, b in brightness().items() if d in free}
                    chosen, drops = pick_covered_camera(base, cur)
                    ask("  Uncover the lens and press ENTER...")
                    if chosen:
                        break
                    print(f"  [WARN] no clear darkening ({ {by_dev[d].dev: round(v, 2) for d, v in drops.items()} }); retrying.")
            if chosen is None:
                idx = choose_from([f"{by_dev[d].stable_path} ({by_dev[d].name})" for d in free], f"Which one is {role}?")
                chosen = free[idx] if idx is not None else None
            if chosen:
                result[role] = by_dev[chosen]
                free.remove(chosen)
                print(f"  [OK] {role} -> {by_dev[chosen].stable_path}")
    finally:
        for cap in caps.values():
            cap.release()
    return result


# ----------------------------------------------------------------------------- persistence
def save_assignment(
    cfg_path: Path,
    arms: dict[str, SerialPort],
    wrists: dict[str, VideoCamera],
    top: Any | None,
    top_uvc: VideoCamera | None,
) -> None:
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    devices = raw.setdefault("devices", {})
    for role, port in arms.items():
        devices.setdefault(role, {})["port"] = port.stable_path
    feeds = raw.setdefault("cameras", {}).setdefault("feeds", {})
    for role, cam in wrists.items():
        f = feeds.setdefault(role, {"attach_to": role.split("_")[0], "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "warmup_s": 3, "rotation": 0})
        f.update({"enabled": True, "backend": "opencv", "path_or_serial": cam.stable_path, "model": cam.name})
    if top is not None:
        f = feeds.setdefault("top", {"attach_to": "top", "width": 640, "height": 480, "fps": 30, "rotation": 0, "use_depth": False})
        f.update({"enabled": True, "backend": "realsense", "path_or_serial": top.serial, "model": top.name, "fourcc": None, "warmup_s": int(f.get("warmup_s", 2) or 2)})
    elif top_uvc is not None:
        f = feeds.setdefault("top", {"attach_to": "top", "width": 640, "height": 480, "fps": 30, "rotation": 0})
        f.update({"enabled": True, "backend": "opencv", "path_or_serial": top_uvc.stable_path, "model": top_uvc.name, "fourcc": "MJPG", "use_depth": False})
    backup = cfg_path.with_suffix(".yaml.bak")
    backup.write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"\n[OK] Saved bindings to {cfg_path} (backup: {backup.name})")

    ident = yaml.safe_load(IDENTITY_FILE.read_text(encoding="utf-8")) if IDENTITY_FILE.is_file() else {}
    ident = ident or {}
    ident.setdefault("arms", {}).update({r: _identity(p) for r, p in arms.items()})
    ident.setdefault("cameras", {}).update({r: _identity(c) for r, c in wrists.items()})
    if top_uvc is not None:
        ident["cameras"]["top"] = _identity(top_uvc)
    if top is not None:
        ident["realsense"] = {"top": top.to_dict()}
    ident["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    IDENTITY_FILE.write_text(yaml.safe_dump(ident, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"[OK] Saved USB identities for udev rules to {IDENTITY_FILE}")


def _identity(dev: SerialPort | VideoCamera) -> dict:
    d = dev.to_dict()
    for k in ("servo_ids", "voltage_dv", "kind"):
        d.pop(k, None)
    return d


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--assign", action="store_true", help="Interactive role binding (move arm / cover lens)")
    p.add_argument("--only", action="append", default=[], help="With --assign: only these roles (repeatable)")
    p.add_argument("--no-ping", action="store_true", help="Do not open serial buses (listing only)")
    p.add_argument("--move-seconds", type=float, default=3.0, help="Sampling window while you move an arm")
    p.add_argument("--top-uvc", action="store_true", help="Overhead camera is a UVC webcam, not a RealSense")
    p.add_argument("--json", action="store_true", help="Print inventory as JSON and exit")
    args = p.parse_args()

    cfg_path = Path(os.path.expanduser(args.config)).resolve()
    cfg_raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    ports = discover_serial_ports()
    cams = discover_v4l_cameras()
    rs_cams = discover_realsense()
    buses = {} if args.no_ping else probe_ports(ports, verbose=not args.json)

    try:
        if args.json:
            print(json.dumps({"serial": [x.to_dict() for x in ports], "uvc": [x.to_dict() for x in cams], "realsense": [x.to_dict() for x in rs_cams]}, indent=2))
            return
        print_inventory(ports, cams, rs_cams, cfg_raw or {})
        if not args.assign:
            print("\nNext: ./run.sh scan --assign   (bind roles)   then   sudo ./scripts/install_permissions.sh")
            return
        if not sys.stdin.isatty():
            raise SystemExit("--assign needs an interactive terminal")

        only = set(args.only)
        arm_roles = [r for r in ARM_ROLES if not only or r in only]
        wrist_roles = [r for r in WRIST_ROLES if not only or r in only]
        want_top = not only or "top" in only

        arms = assign_arms(ports, buses, arm_roles, args.move_seconds) if arm_roles else {}
        for rb in buses.values():
            rb.close()
        buses = {}

        top_rs = None
        top_uvc = None
        uvc_pool = list(cams)
        if want_top:
            if args.top_uvc or not rs_cams:
                if not args.top_uvc:
                    print("\n[WARN] No RealSense found; the overhead camera can be a UVC camera instead.")
                if uvc_pool:
                    got = assign_wrist_cameras(uvc_pool, ["top"], 640, 480)
                    top_uvc = got.get("top")
                    if top_uvc:
                        uvc_pool = [c for c in uvc_pool if c.dev != top_uvc.dev]
            elif len(rs_cams) == 1:
                top_rs = rs_cams[0]
                print(f"\n[OK] top -> RealSense {top_rs.name} (serial {top_rs.serial})")
            else:
                idx = choose_from([f"{r.name} {r.serial}" for r in rs_cams], "Which RealSense is the overhead camera?")
                top_rs = rs_cams[idx] if idx is not None else None

        wrists = assign_wrist_cameras(uvc_pool, wrist_roles, 640, 480)

        if not (arms or wrists or top_rs or top_uvc):
            print("Nothing bound; config unchanged.")
            return
        save_assignment(cfg_path, arms, wrists, top_rs, top_uvc)
        subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "make_lerobot_config.py"), "--config", str(cfg_path)], check=False)
        print("\nNext steps:\n  sudo ./scripts/install_permissions.sh      # persistent /dev/vla_bot/* names + permissions")
        print("  ./run.sh cameras                         # live preview of all cameras")
        print("  ./run.sh teleop --read-only               # check arm angles with torque OFF")
    finally:
        for rb in buses.values():
            rb.close()


if __name__ == "__main__":
    main()

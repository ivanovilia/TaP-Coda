"""Hardware discovery and persistent udev rules for VLA_Bot (4 arms + wrist cameras + RealSense).

Everything here is pure Python on top of ``/dev``, ``/sys`` and ``udevadm`` so it can be unit
tested without hardware (pass fake ``udev_props`` / directory roots) and run *before* LeRobot is
installed. Motor-bus access lives in ``scripts/scan_devices.py``.

Identity rules used throughout:
  * Arms (Feetech bus adapters, CH343/CH340/FTDI) are identified by USB serial number when it
    is present and unique, otherwise by the physical USB port (``ID_PATH``).
  * UVC cameras are identified the same way. Two identical global-shutter cameras often report
    the *same* serial (or none), so they automatically fall back to the physical port: keep each
    wrist camera plugged into the same USB port after running the scan.
  * RealSense cameras are identified by their RealSense serial number (pyrealsense2).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Mapping

REALSENSE_VENDOR = "8086"
UDEV_SYMLINK_DIR = "vla_bot"  # -> /dev/vla_bot/<name>
DEFAULT_RULES_PATH = Path("/etc/udev/rules.d/99-vla-bot.rules")

ARM_ROLES = ("left_follower", "right_follower", "left_leader", "right_leader")
CAMERA_ROLES = ("top", "left_wrist", "right_wrist")

# Present_Voltage (STS3215 register 62) is reported in 0.1 V. Followers run at 12 V, leaders at 5 V.
FOLLOWER_MIN_DECIVOLT = 90
LEADER_MAX_DECIVOLT = 80

UdevPropsFn = Callable[[str], dict[str, str]]


# ----------------------------------------------------------------------------- udev helpers
def parse_udev_properties(text: str) -> dict[str, str]:
    props: dict[str, str] = {}
    for line in text.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            props[k.strip()] = v.strip()
    return props


def udevadm_properties(dev: str) -> dict[str, str]:
    """``udevadm info -q property -n <dev>`` as a dict (empty if udevadm is unavailable)."""
    if not shutil.which("udevadm"):
        return {}
    try:
        out = subprocess.run(
            ["udevadm", "info", "-q", "property", "-n", dev], capture_output=True, text=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    return parse_udev_properties(out.stdout) if out.returncode == 0 else {}


# ----------------------------------------------------------------------------- data classes
@dataclass
class SerialPort:
    dev: str  # /dev/ttyACM0
    by_id: str | None = None  # /dev/serial/by-id/usb-1a86_..-if00
    by_path: str | None = None
    vendor_id: str = ""
    model_id: str = ""
    serial: str = ""
    id_path: str = ""
    vendor: str = ""
    model: str = ""
    # Filled by the motor scan (scripts/scan_devices.py):
    servo_ids: list[int] = field(default_factory=list)
    voltage_dv: int | None = None
    kind: str = "unknown"  # follower | leader | unknown

    @property
    def stable_path(self) -> str:
        return self.by_id or self.by_path or self.dev

    def to_dict(self) -> dict:
        d = asdict(self)
        d["stable_path"] = self.stable_path
        return d


@dataclass
class VideoCamera:
    dev: str  # /dev/video0 (capture node, index 0)
    by_id: str | None = None
    by_path: str | None = None
    name: str = ""
    vendor_id: str = ""
    model_id: str = ""
    serial: str = ""
    id_path: str = ""
    duplicate_identity: bool = False  # another camera reports the same vendor:model:serial

    @property
    def stable_path(self) -> str:
        # by-id is only stable if it is unique; identical cameras collide there.
        if self.by_id and not self.duplicate_identity:
            return self.by_id
        return self.by_path or self.by_id or self.dev

    def to_dict(self) -> dict:
        d = asdict(self)
        d["stable_path"] = self.stable_path
        return d


@dataclass
class RealSenseCamera:
    serial: str
    name: str = ""
    firmware: str = ""
    usb_type: str = ""
    product_id: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


# ----------------------------------------------------------------------------- discovery
def _links_by_target(link_dir: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if link_dir.is_dir():
        for p in sorted(link_dir.iterdir()):
            out.setdefault(os.path.realpath(p), str(p))
    return out


def discover_serial_ports(
    *,
    dev_root: Path = Path("/dev"),
    udev_props: UdevPropsFn = udevadm_properties,
) -> list[SerialPort]:
    by_id = _links_by_target(dev_root / "serial" / "by-id")
    by_path = _links_by_target(dev_root / "serial" / "by-path")
    devs = sorted({*by_id.keys(), *by_path.keys()} | {str(p) for p in dev_root.glob("ttyACM*")} | {str(p) for p in dev_root.glob("ttyUSB*")})
    ports: list[SerialPort] = []
    for dev in devs:
        props = udev_props(dev)
        ports.append(
            SerialPort(
                dev=dev,
                by_id=by_id.get(dev),
                by_path=by_path.get(dev),
                vendor_id=props.get("ID_VENDOR_ID", "") or props.get("ID_USB_VENDOR_ID", ""),
                model_id=props.get("ID_MODEL_ID", "") or props.get("ID_USB_MODEL_ID", ""),
                serial=props.get("ID_SERIAL_SHORT", "") or props.get("ID_USB_SERIAL_SHORT", ""),
                id_path=props.get("ID_PATH", ""),
                vendor=props.get("ID_VENDOR", ""),
                model=props.get("ID_MODEL", ""),
            )
        )
    return ports


def _read_text(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def discover_v4l_cameras(
    *,
    dev_root: Path = Path("/dev"),
    sys_root: Path = Path("/sys/class/video4linux"),
    udev_props: UdevPropsFn = udevadm_properties,
    include_realsense: bool = False,
) -> list[VideoCamera]:
    """UVC capture nodes (``index == 0``). RealSense V4L nodes are skipped unless requested."""
    by_id = _links_by_target(dev_root / "v4l" / "by-id")
    by_path = _links_by_target(dev_root / "v4l" / "by-path")
    cams: list[VideoCamera] = []
    for node in sorted(dev_root.glob("video*"), key=lambda p: int(re.sub(r"\D", "", p.name) or 0)):
        dev = str(node)
        sys_dir = sys_root / node.name
        index = _read_text(sys_dir / "index")
        if index and index != "0":
            continue  # metadata / secondary nodes
        props = udev_props(dev)
        caps = props.get("ID_V4L_CAPABILITIES", "")
        if caps and "capture" not in caps:
            continue
        vendor_id = props.get("ID_VENDOR_ID", "") or props.get("ID_USB_VENDOR_ID", "")
        if vendor_id.lower() == REALSENSE_VENDOR and not include_realsense:
            continue
        cams.append(
            VideoCamera(
                dev=dev,
                by_id=by_id.get(dev),
                by_path=by_path.get(dev),
                name=props.get("ID_V4L_PRODUCT", "") or _read_text(sys_dir / "name"),
                vendor_id=vendor_id,
                model_id=props.get("ID_MODEL_ID", "") or props.get("ID_USB_MODEL_ID", ""),
                serial=props.get("ID_SERIAL_SHORT", "") or props.get("ID_USB_SERIAL_SHORT", ""),
                id_path=props.get("ID_PATH", ""),
            )
        )
    mark_duplicate_identities(cams)
    return cams


def mark_duplicate_identities(cams: list[VideoCamera]) -> None:
    keys = [(c.vendor_id, c.model_id, c.serial) for c in cams]
    counts = Counter(keys)
    for cam, key in zip(cams, keys):
        cam.duplicate_identity = counts[key] > 1 or not cam.serial


def discover_realsense() -> list[RealSenseCamera]:
    """RealSense devices via pyrealsense2 (empty list if not installed / none connected)."""
    try:
        import pyrealsense2 as rs  # type: ignore
    except ImportError:
        return []
    found: list[RealSenseCamera] = []
    try:
        for dev in rs.context().query_devices():
            def info(field_name: str) -> str:
                f = getattr(rs.camera_info, field_name, None)
                try:
                    return str(dev.get_info(f)) if f is not None and dev.supports(f) else ""
                except RuntimeError:
                    return ""

            found.append(
                RealSenseCamera(
                    serial=info("serial_number"),
                    name=info("name"),
                    firmware=info("firmware_version"),
                    usb_type=info("usb_type_descriptor"),
                    product_id=info("product_id"),
                )
            )
    except RuntimeError:
        pass
    return found


def lsusb_realsense_present() -> bool:
    """Fallback when pyrealsense2 is missing: is any Intel 8086:0Axx/0Bxx device on the bus?"""
    usb = Path("/sys/bus/usb/devices")
    if not usb.is_dir():
        return False
    for d in usb.iterdir():
        if _read_text(d / "idVendor").lower() == REALSENSE_VENDOR and _read_text(d / "idProduct").lower()[:2] in ("0a", "0b"):
            return True
    return False


# ----------------------------------------------------------------------------- classification
def classify_arm_voltage(decivolts: int | None) -> str:
    if decivolts is None or decivolts <= 0:
        return "unknown"
    if decivolts >= FOLLOWER_MIN_DECIVOLT:
        return "follower"
    if decivolts <= LEADER_MAX_DECIVOLT:
        return "leader"
    return "unknown"


def pick_moved_device(
    baseline: Mapping[str, Mapping[str, float]],
    samples: Iterable[Mapping[str, Mapping[str, float]]],
    *,
    min_motion: float = 120.0,
    dominance: float = 2.0,
) -> tuple[str | None, dict[str, float]]:
    """Return the bus whose joints moved the most compared to ``baseline``.

    ``baseline`` / each sample: ``{port: {motor: raw_position}}``. The score of a port is the
    largest single-joint excursion seen (raw encoder ticks, 4096 = one turn). The winner must
    move at least ``min_motion`` ticks and ``dominance`` x more than the runner-up, otherwise
    ``None`` is returned (nothing moved, or two arms moved together).
    """
    scores = {port: 0.0 for port in baseline}
    for sample in samples:
        for port, pos in sample.items():
            base = baseline.get(port) or {}
            for motor, val in pos.items():
                if motor in base:
                    diff = abs(float(val) - float(base[motor]))
                    diff = min(diff, 4096.0 - diff) if diff > 2048 else diff  # wrap-around
                    scores[port] = max(scores.get(port, 0.0), diff)
    if not scores:
        return None, scores
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_port, best = ranked[0]
    runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
    if best < min_motion or best < dominance * runner_up:
        return None, scores
    return best_port, scores


def pick_covered_camera(
    baseline_brightness: Mapping[str, float],
    current_brightness: Mapping[str, float],
    *,
    min_drop: float = 0.45,
) -> tuple[str | None, dict[str, float]]:
    """Return the camera whose mean brightness dropped the most (lens covered by a hand).

    ``min_drop`` is the relative drop required (0.45 = 45 % darker than its baseline).
    """
    drops: dict[str, float] = {}
    for key, base in baseline_brightness.items():
        cur = current_brightness.get(key)
        if cur is None or base <= 1e-3:
            continue
        drops[key] = max(0.0, (base - cur) / base)
    if not drops:
        return None, drops
    ranked = sorted(drops.items(), key=lambda kv: kv[1], reverse=True)
    best_key, best = ranked[0]
    runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
    if best < min_drop or (runner_up > 0 and best < 1.5 * runner_up):
        return None, drops
    return best_key, drops


# ----------------------------------------------------------------------------- udev rules
def _q(v: str) -> str:
    return v.replace('"', "")


def _identity_match(vendor_id: str, model_id: str, serial: str, id_path: str, *, unique_serial: bool) -> str:
    parts: list[str] = []
    if vendor_id:
        parts.append(f'ATTRS{{idVendor}}=="{_q(vendor_id)}"')
    if model_id:
        parts.append(f'ATTRS{{idProduct}}=="{_q(model_id)}"')
    if serial and unique_serial:
        parts.append(f'ATTRS{{serial}}=="{_q(serial)}"')
    elif id_path:
        parts.append(f'ENV{{ID_PATH}}=="{_q(id_path)}"')
    else:
        raise ValueError("device has neither a unique serial number nor an ID_PATH; cannot pin it")
    return ", ".join(parts)


def serial_rule(name: str, port: SerialPort, *, unique_serial: bool = True, mode: str = "0666") -> str:
    match = _identity_match(port.vendor_id, port.model_id, port.serial, port.id_path, unique_serial=unique_serial)
    line = (
        f'SUBSYSTEM=="tty", {match}, SYMLINK+="{UDEV_SYMLINK_DIR}/{name}", '
        f'MODE="{mode}", GROUP="dialout", ENV{{ID_MM_DEVICE_IGNORE}}="1"'
    )
    if port.vendor_id.lower() == "0403":  # FTDI: 1 ms latency timer makes 7-servo sync reads reliable
        line += ', ATTR{device/latency_timer}="1"'
    return line


def camera_rule(name: str, cam: VideoCamera, *, mode: str = "0666") -> str:
    match = _identity_match(cam.vendor_id, cam.model_id, cam.serial, cam.id_path, unique_serial=not cam.duplicate_identity)
    return (
        f'SUBSYSTEM=="video4linux", KERNEL=="video*", ATTR{{index}}=="0", {match}, '
        f'SYMLINK+="{UDEV_SYMLINK_DIR}/cam_{name}", MODE="{mode}", GROUP="video"'
    )


REALSENSE_RULES = """\
# Intel RealSense (all D4xx/L5xx, vendor 8086, product 0Axx/0Bxx): user access for librealsense/pyrealsense2
SUBSYSTEMS=="usb", ATTRS{idVendor}=="8086", ATTRS{idProduct}=="0[ab]*", MODE:="0666", GROUP:="plugdev"
SUBSYSTEM=="video4linux", ATTRS{idVendor}=="8086", ATTRS{idProduct}=="0[ab]*", MODE:="0666", GROUP:="video"
KERNEL=="hidraw*", ATTRS{idVendor}=="8086", ATTRS{idProduct}=="0[ab]*", MODE:="0666", GROUP:="plugdev"
KERNEL=="iio*", ATTRS{idVendor}=="8086", ATTRS{idProduct}=="0[ab]*", MODE:="0777", GROUP:="plugdev"
"""

GENERIC_RULES = """\
# Any USB-serial adapter used for Feetech buses: user access + keep ModemManager away from it
SUBSYSTEM=="tty", KERNEL=="ttyACM[0-9]*|ttyUSB[0-9]*", MODE="0666", GROUP="dialout", ENV{ID_MM_DEVICE_IGNORE}="1"
# Any UVC camera: user access
SUBSYSTEM=="video4linux", KERNEL=="video[0-9]*", MODE="0666", GROUP="video"
"""


def build_udev_rules(
    arms: Mapping[str, SerialPort],
    cameras: Mapping[str, VideoCamera],
    *,
    all_serial_ports: Iterable[SerialPort] = (),
    include_realsense: bool = True,
    include_generic: bool = True,
    header: str = "",
) -> str:
    """Rules file text: named symlinks ``/dev/vla_bot/<role>`` + permissions for all devices."""
    devs_by_identity: dict[tuple[str, str, str], set[str]] = {}
    for p in [*all_serial_ports, *arms.values()]:
        if p.serial:
            devs_by_identity.setdefault((p.vendor_id, p.model_id, p.serial), set()).add(p.dev)
    lines: list[str] = [
        "# VLA_Bot (household robot) persistent device names and permissions.",
        "# Generated by tools/lerobot_staff/scripts/make_udev_rules.py - re-run the scan + install to update.",
    ]
    if header:
        lines += [f"# {h}" for h in header.splitlines()]
    lines.append("")
    if include_generic:
        lines.append(GENERIC_RULES)
    if arms:
        lines.append("# --- Arms (Feetech STS3215 buses) ---")
        for role, port in arms.items():
            key = (port.vendor_id, port.model_id, port.serial)
            unique = bool(port.serial) and len(devs_by_identity.get(key, set())) == 1
            lines.append(serial_rule(role, port, unique_serial=unique))
        lines.append("")
    if cameras:
        lines.append("# --- UVC cameras (identical cameras are pinned to their physical USB port) ---")
        for role, cam in cameras.items():
            lines.append(camera_rule(role, cam))
        lines.append("")
    if include_realsense:
        lines.append(REALSENSE_RULES)
    return "\n".join(lines).rstrip() + "\n"


def symlink_for(role: str, *, camera: bool = False) -> str:
    return f"/dev/{UDEV_SYMLINK_DIR}/{'cam_' if camera else ''}{role}"


def find_port_for_path(path: str, ports: Iterable[SerialPort]) -> SerialPort | None:
    real = os.path.realpath(path)
    for p in ports:
        if path in (p.dev, p.by_id, p.by_path) or real == p.dev:
            return p
    return None


def find_camera_for_path(path: str, cams: Iterable[VideoCamera]) -> VideoCamera | None:
    real = os.path.realpath(path)
    for c in cams:
        if path in (c.dev, c.by_id, c.by_path) or real == c.dev:
            return c
    return None

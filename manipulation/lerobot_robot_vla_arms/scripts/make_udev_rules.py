#!/usr/bin/env python3
"""Generate udev rules for persistent VLA_Bot device names and permissions.

Creates ``/dev/vla_bot/<role>`` symlinks (``left_follower``, ``right_follower``, ``left_leader``,
``right_leader``, ``cam_left_wrist``, ``cam_right_wrist``, ``cam_top`` if the top camera is UVC)
plus read/write access for every Feetech bus adapter, UVC camera and Intel RealSense.

Identity comes from ``config/device_identity.yaml`` (written by ``scan_devices.py --assign``);
roles missing there are resolved from the paths in ``config/robot.yaml`` if the device is
plugged in right now.

    python scripts/make_udev_rules.py                    # print rules to stdout
    python scripts/make_udev_rules.py --out /tmp/99-vla-bot.rules
    python scripts/make_udev_rules.py --use-symlinks     # rewrite robot.yaml to /dev/vla_bot/* paths

Installing needs root; use ``sudo ./scripts/install_permissions.sh`` which calls this script.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lerobot_robot_vla_arms.devices import (  # noqa: E402
    ARM_ROLES,
    SerialPort,
    VideoCamera,
    build_udev_rules,
    discover_serial_ports,
    discover_v4l_cameras,
    find_camera_for_path,
    find_port_for_path,
    symlink_for,
)

DEFAULT_CONFIG = REPO_ROOT / "config" / "robot.yaml"
IDENTITY_FILE = REPO_ROOT / "config" / "device_identity.yaml"

_SERIAL_FIELDS = {f for f in SerialPort.__dataclass_fields__}
_CAM_FIELDS = {f for f in VideoCamera.__dataclass_fields__}


def _from_dict(cls, fields, d: dict):
    return cls(**{k: v for k, v in (d or {}).items() if k in fields})


def resolve_devices(cfg_raw: dict, ident: dict) -> tuple[dict[str, SerialPort], dict[str, VideoCamera], list[SerialPort], list[str]]:
    notes: list[str] = []
    live_ports = discover_serial_ports()
    live_cams = discover_v4l_cameras()
    arms: dict[str, SerialPort] = {}
    cams: dict[str, VideoCamera] = {}

    devices = cfg_raw.get("devices") or {}
    for role in ARM_ROLES:
        if role in (ident.get("arms") or {}):
            arms[role] = _from_dict(SerialPort, _SERIAL_FIELDS, ident["arms"][role])
            continue
        path = str((devices.get(role) or {}).get("port", ""))
        found = find_port_for_path(path, live_ports) if path else None
        if found:
            arms[role] = found
        else:
            notes.append(f"{role}: not in device_identity.yaml and {path or '(no port)'} is not connected -> no named rule")

    feeds = (cfg_raw.get("cameras") or {}).get("feeds") or {}
    for role, spec in feeds.items():
        if (spec or {}).get("backend", "opencv") != "opencv":
            continue
        if role in (ident.get("cameras") or {}):
            cams[role] = _from_dict(VideoCamera, _CAM_FIELDS, ident["cameras"][role])
            continue
        path = str(spec.get("path_or_serial", ""))
        found = find_camera_for_path(path, live_cams) if path else None
        if found:
            cams[role] = found
        elif spec.get("enabled", True):
            notes.append(f"camera {role}: {path} is not connected -> no named rule")
    return arms, cams, live_ports, notes


def rewrite_config_to_symlinks(cfg_path: Path, arms: dict, cams: dict) -> None:
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    for role in arms:
        raw.setdefault("devices", {}).setdefault(role, {})["port"] = symlink_for(role)
    feeds = raw.setdefault("cameras", {}).setdefault("feeds", {})
    for role in cams:
        if role in feeds:
            feeds[role]["path_or_serial"] = symlink_for(role, camera=True)
    cfg_path.with_suffix(".yaml.bak").write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"[OK] {cfg_path} now uses /dev/vla_bot/* paths (backup: robot.yaml.bak)", file=sys.stderr)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--identity", default=str(IDENTITY_FILE))
    p.add_argument("--out", help="Write rules to this file instead of stdout")
    p.add_argument("--no-realsense", action="store_true", help="Skip generic Intel RealSense permission rules")
    p.add_argument("--use-symlinks", action="store_true", help="Rewrite robot.yaml device paths to /dev/vla_bot/*")
    args = p.parse_args()

    cfg_path = Path(args.config).expanduser().resolve()
    cfg_raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    ident_path = Path(args.identity).expanduser()
    ident = (yaml.safe_load(ident_path.read_text(encoding="utf-8")) if ident_path.is_file() else {}) or {}

    arms, cams, live_ports, notes = resolve_devices(cfg_raw, ident)
    for n in notes:
        print(f"[WARN] {n}", file=sys.stderr)

    if args.use_symlinks:
        rewrite_config_to_symlinks(cfg_path, arms, cams)
        return

    text = build_udev_rules(arms, cams, all_serial_ports=live_ports, include_realsense=not args.no_realsense)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"[OK] wrote {args.out} ({len(arms)} arms, {len(cams)} UVC cameras named)", file=sys.stderr)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()

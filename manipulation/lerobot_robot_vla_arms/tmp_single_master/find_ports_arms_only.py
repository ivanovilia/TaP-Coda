#!/usr/bin/env python3
"""Interactive USB port finder for temporary bench: 2x 7-DOF followers + 1x 6-DOF master.

Usage:
    ./run.sh tmp-ports --list --ping
    ./run.sh tmp-ports --interactive
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

TMP_DIR = Path(__file__).resolve().parent
REPO_ROOT = TMP_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lerobot_robot_vla_arms.bench_config import DEFAULT_CONFIG_PATH, resolve_path
from scripts.find_ports import list_serial_by_id, ping_arm_servos
from tmp_single_master.make_tmp_configs import DEFAULT_TMP_CFG

DEVICES_3 = (
    ("left", "LEFT FOLLOWER (12 V, 7 motors: IDs 1..6 + base_pan ID 7)", (1, 2, 3, 4, 5, 6, 7)),
    ("right", "RIGHT FOLLOWER (12 V, 7 motors: IDs 1..6 + base_pan ID 7)", (1, 2, 3, 4, 5, 6, 7)),
    ("master", "SINGLE STOCK MASTER (5 V, 6 motors: IDs 1..6, NO base_pan)", (1, 2, 3, 4, 5, 6)),
)


def interactive_map_three(tmp_cfg_path: Path, main_cfg_path: Path) -> None:
    if not sys.stdin.isatty():
        raise SystemExit("--interactive requires an interactive terminal (`ssh -t robot-pc`).")

    raw = yaml.safe_load(tmp_cfg_path.read_text(encoding="utf-8")) or {}
    followers = raw.setdefault("followers", {})
    master = raw.setdefault("master", {})

    print("=== Temporary Bench Port Setup (2x 7-DOF Followers + 1x 6-DOF Master) ===")
    print("Press ENTER to detect via unplug/replug, or 's' + ENTER to skip a device.\n")

    assigned: dict[str, str] = {}
    for key, label, expected_ids in DEVICES_3:
        cur = master.get("port", "") if key == "master" else (followers.get(key) or {}).get("port", "")
        print(f"--- {label} ---")
        print(f"  Current port: {cur}")
        ans = input("  Ensure USB cable is PLUGGED IN and press ENTER ('s' to skip): ").strip().lower()
        if ans == "s":
            print("  Skipped.\n")
            continue

        before = set(list_serial_by_id())
        if not before:
            input("  /dev/serial/by-id/ is empty — plug in the USB cable now and press ENTER...")
            after_plug = set(list_serial_by_id())
            if len(after_plug) == 1:
                detected = next(iter(after_plug))
                assigned[key] = detected
                print(f"  [OK] Detected {key} -> {detected}\n")
                continue
            before = after_plug

        input("  Now UNPLUG ONLY this USB cable and press ENTER...")
        time.sleep(0.5)
        removed = sorted(before - set(list_serial_by_id()))
        if len(removed) != 1:
            print(f"  [WARN] Expected 1 removed port, got {removed}. Replug cable and retry if needed.\n")
            input("  Replug USB cable and press ENTER...")
            continue

        detected = removed[0]
        input(f"  Found: {detected}\n  REPLUG the USB cable now and press ENTER...")
        time.sleep(1.0)
        if Path(detected).exists() and os.access(detected, os.R_OK | os.W_OK):
            found = ping_arm_servos(detected, expected_ids=expected_ids)
            print(f"  Responding STS3215 IDs: {found} (expected {list(expected_ids)})")
        assigned[key] = detected
        print(f"  [OK] Bound {key} -> {detected}\n")

    if not assigned:
        print("No ports changed.")
        return

    for side in ("left", "right"):
        if side in assigned:
            followers.setdefault(side, {})["port"] = assigned[side]
    if "master" in assigned:
        master["port"] = assigned["master"]

    tmp_cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"[OK] Saved ports to {tmp_cfg_path}")

    # Also keep follower ports synced in permanent config/robot.yaml so you won't repeat later!
    if main_cfg_path.is_file() and ("left" in assigned or "right" in assigned):
        main_raw = yaml.safe_load(main_cfg_path.read_text(encoding="utf-8")) or {}
        devs = main_raw.setdefault("devices", {})
        if "left" in assigned:
            devs.setdefault("left_follower", {})["port"] = assigned["left"]
        if "right" in assigned:
            devs.setdefault("right_follower", {})["port"] = assigned["right"]
        main_cfg_path.write_text(yaml.safe_dump(main_raw, sort_keys=False, allow_unicode=True), encoding="utf-8")
        subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "make_lerobot_config.py")], check=True)

    subprocess.run([sys.executable, str(TMP_DIR / "make_tmp_configs.py"), "--config", str(tmp_cfg_path)], check=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default=str(DEFAULT_TMP_CFG))
    p.add_argument("--main-config", default=str(DEFAULT_CONFIG_PATH))
    p.add_argument("--list", action="store_true", help="List connected USB serial ports")
    p.add_argument("--ping", action="store_true", help="With --list: ping servo IDs 1..7")
    p.add_argument("--interactive", action="store_true", help="Interactive unplug/replug wizard for 3 ports")
    args = p.parse_args()

    if args.interactive:
        interactive_map_three(resolve_path(args.config), resolve_path(args.main_config))
    else:
        serials = list_serial_by_id()
        print("=== Connected USB Serial Ports (/dev/serial/by-id) ===")
        if not serials:
            print("  (none)")
        for s in serials:
            real = os.path.realpath(s)
            print(f"  {s} -> {real}")
            if args.ping and os.access(s, os.R_OK | os.W_OK):
                print(f"    STS3215 IDs responding: {ping_arm_servos(s)}")


if __name__ == "__main__":
    main()

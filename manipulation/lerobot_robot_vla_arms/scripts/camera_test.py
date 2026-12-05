#!/usr/bin/env python3
"""Camera-only check: open every enabled camera from config/robot.yaml exactly as recording will
(LeRobot camera classes, same resolution/FPS/fourcc, RealSense depth if enabled), show a labelled
live mosaic and report the real frame rate. No arm is opened.

    python scripts/camera_test.py                     # live window, q / Esc to quit, s = snapshot
    python scripts/camera_test.py --depth             # force RealSense depth on (just for this run)
    python scripts/camera_test.py --only left_wrist   # one camera
    python scripts/camera_test.py --seconds 10 --no-window   # headless FPS check (SSH)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lerobot_robot_vla_arms.bench_config import DEFAULT_CONFIG_PATH, load_bench_config  # noqa: E402
from lerobot_robot_vla_arms.viz import MosaicWindow  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    p.add_argument("--only", action="append", default=[], help="Camera key(s) to open (default: all enabled)")
    p.add_argument("--all", action="store_true", help="Also open cameras marked enabled: false")
    depth = p.add_mutually_exclusive_group()
    depth.add_argument("--depth", dest="depth", action="store_true", default=None, help="Force RealSense depth on")
    depth.add_argument("--no-depth", dest="depth", action="store_false", help="Force RealSense depth off")
    p.add_argument("--seconds", type=float, default=0.0, help="Stop after N seconds (0 = until q)")
    p.add_argument("--no-window", action="store_true", help="Headless: print FPS only")
    p.add_argument("--snapshot-dir", default=str(REPO_ROOT / "runs" / "snapshots"))
    args = p.parse_args()

    from lerobot.cameras import make_cameras_from_configs

    cfg = load_bench_config(args.config)
    specs = {k: s for k, s in cfg.cameras.items() if (s.enabled or args.all) and (not args.only or k in args.only)}
    if not specs:
        raise SystemExit("No cameras selected. Enable them in config/robot.yaml (./run.sh scan --assign) or pass --all.")
    for s in specs.values():
        if args.depth is not None and s.backend == "realsense":
            s.use_depth = bool(args.depth)

    if any(s.backend == "opencv" for s in specs.values()) and cfg.camera_lock_script.is_file():
        subprocess.run(["bash", str(cfg.camera_lock_script), str(cfg.path)], check=False)

    cams = make_cameras_from_configs({k: s.to_lerobot_config() for k, s in specs.items()})
    opened = {}
    for key, cam in cams.items():
        t0 = time.perf_counter()
        try:
            cam.connect()
            opened[key] = cam
            print(f"[OK]   {key:12s} {specs[key].backend:9s} {specs[key].path_or_serial} ({time.perf_counter() - t0:.1f}s)")
        except Exception as exc:  # keep going so the other cameras can still be checked
            print(f"[FAIL] {key:12s} {specs[key].backend:9s} {specs[key].path_or_serial}: {exc}")
    if not opened:
        raise SystemExit(1)

    win = MosaicWindow("VLA_Bot cameras", enabled=not args.no_window)
    counts = {k: 0 for k in opened}
    last_ts: dict[str, float] = {}
    t_start = time.monotonic()
    t_report = t_start
    fps_txt = ""
    snap_dir = Path(args.snapshot_dir)
    try:
        while True:
            frames: list[tuple[str, object]] = []
            for key, cam in opened.items():
                try:
                    frame = cam.async_read(timeout_ms=500)
                    frames.append((key, frame))
                    counts[key] += 1
                    if getattr(cam, "use_depth", False):
                        frames.append((f"{key}_depth", cam.read_latest_depth() if hasattr(cam, "read_latest_depth") else cam.async_read_depth()))
                except Exception as exc:
                    last_ts.setdefault(f"err_{key}", 0)
                    if time.monotonic() - last_ts[f"err_{key}"] > 2:
                        print(f"[WARN] {key}: {exc}")
                        last_ts[f"err_{key}"] = time.monotonic()
            now = time.monotonic()
            if now - t_report >= 2.0:
                dt = now - t_report
                fps_txt = "  ".join(f"{k}:{c / dt:4.1f}fps" for k, c in counts.items())
                print(fps_txt)
                counts = {k: 0 for k in opened}
                t_report = now
            key = win.show(frames, status_lines=[fps_txt or "measuring fps...", "q/Esc quit   s snapshot"])
            if key in ("q", "\x1b"):
                break
            if key == "s":
                import cv2

                from lerobot_robot_vla_arms.viz import to_bgr_tile

                snap_dir.mkdir(parents=True, exist_ok=True)
                stamp = time.strftime("%Y%m%d-%H%M%S")
                for k, f in frames:
                    path = snap_dir / f"{stamp}_{k}.png"
                    cv2.imwrite(str(path), f if k.endswith("_depth") else to_bgr_tile(k, f, size=(f.shape[1], f.shape[0])))
                print(f"[OK] snapshots -> {snap_dir}/{stamp}_*.png")
            if args.seconds and now - t_start >= args.seconds:
                break
            if not win.enabled:
                time.sleep(0.005)
    except KeyboardInterrupt:
        pass
    finally:
        win.close()
        for cam in opened.values():
            try:
                cam.disconnect()
            except Exception:
                pass


if __name__ == "__main__":
    main()

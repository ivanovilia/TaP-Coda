#!/usr/bin/env python3
"""Record a bimanual (14-DOF) or single-arm (7-DOF) dataset using standard `lerobot-record`.

Examples:
    # Record 30 bimanual episodes using settings in config/robot.yaml:
    python scripts/record_dataset.py --task "Pick up the towel with both arms" --episodes 30

    # Also record the RealSense depth stream (uint16 mm, stored as a depth feature) for this session:
    python scripts/record_dataset.py --task "Put the cup on the shelf" --depth

    # Live video of all cameras while recording (Rerun viewer):
    python scripts/record_dataset.py --task "..." --display

    # Add more episodes to an existing dataset:
    python scripts/record_dataset.py --task "..." --resume

    # Dry-run: print exact standard `lerobot-record` command without opening hardware:
    python scripts/record_dataset.py --dry-run

Keyboard during `lerobot-record`: Right arrow = finish episode early, Left arrow = re-record the
episode, Esc = stop and save. Followers ease onto the leaders after connect (connect_sync_speed),
then track them at full speed.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lerobot_robot_vla_arms.bench_config import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_LEROBOT_CONFIG_DIR,
    DEFAULT_LOCK_SCRIPT,
    load_bench_config,
    resolve_path,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    p.add_argument("--repo-id", help="Override dataset.repo_id (e.g. local/vla_bimanual_pick)")
    p.add_argument("--root", help="Override dataset.root directory")
    p.add_argument("--task", help="Override dataset.single_task description")
    p.add_argument("--episodes", type=int, help="Override dataset.num_episodes")
    p.add_argument("--episode-time", type=float, help="Override dataset.episode_time_s")
    p.add_argument("--reset-time", type=float, help="Override dataset.reset_time_s")
    p.add_argument("--fps", type=int, help="Override dataset.fps")
    p.add_argument("--display", action="store_true", help="Enable Rerun live visualization (--display_data=true)")
    depth = p.add_mutually_exclusive_group()
    depth.add_argument("--depth", dest="depth", action="store_true", default=None,
                       help="Record RealSense depth too (overrides cameras.feeds.<key>.use_depth)")
    depth.add_argument("--no-depth", dest="depth", action="store_false", help="RGB only")
    p.add_argument("--resume", action="store_true", help="Resume recording into an existing dataset")
    p.add_argument("--push-to-hub", action="store_true", help="Push recorded dataset to Hugging Face Hub")
    p.add_argument("--dry-run", action="store_true", help="Print command and exit")
    args, extra = p.parse_known_args()

    cfg_path = resolve_path(args.config)
    cfg = load_bench_config(cfg_path)

    # Regenerate the standard LeRobot configs from robot.yaml. A --depth/--no-depth override is
    # applied to a session copy in runs/lerobot_session/ (robot.yaml itself stays unchanged).
    gen_cmd = [sys.executable, str(REPO_ROOT / "scripts" / "make_lerobot_config.py"), "--config", str(cfg_path)]
    lr_dir = DEFAULT_LEROBOT_CONFIG_DIR
    rs_keys = [k for k, s in cfg.cameras.items() if s.enabled and s.backend == "realsense"]
    if args.depth is not None and rs_keys:
        lr_dir = REPO_ROOT / "runs" / "lerobot_session"
        gen_cmd += ["--out-dir", str(lr_dir)]
        for key in rs_keys:
            gen_cmd += ["--camera-depth", f"{key}={'on' if args.depth else 'off'}"]
    elif args.depth:
        print("[WARN] --depth requested but no enabled RealSense camera in robot.yaml; recording RGB only")
    subprocess.run(gen_cmd, check=True, stdout=subprocess.DEVNULL if args.dry_run else None)

    if not args.dry_run and DEFAULT_LOCK_SCRIPT.is_file():
        subprocess.run(["bash", str(DEFAULT_LOCK_SCRIPT), str(cfg_path)], check=False)

    lr_cfg = lr_dir / "record_bimanual.yaml"
    bin_path = shutil.which("lerobot-record")
    cmd = [bin_path] if bin_path else [sys.executable, "-m", "lerobot.scripts.lerobot_record"]
    cmd.append(f"--config_path={lr_cfg}")

    if args.repo_id:
        cmd.append(f"--dataset.repo_id={args.repo_id}")

    # lerobot-record refuses to create a dataset in an existing directory: keep earlier sessions
    # safe by adding a timestamp suffix unless --resume was requested.
    root = resolve_path(args.root) if args.root else resolve_path(cfg.dataset.get("root", "~/datasets/vla_bimanual_tasks"))
    if root.exists() and not args.resume:
        new_root = root.with_name(f"{root.name}_{time.strftime('%Y%m%d_%H%M%S')}")
        print(f"[INFO] {root} already exists -> recording into {new_root} (use --resume to append instead)")
        root = new_root
    cmd.append(f"--dataset.root={root}")

    enabled = {k: s for k, s in cfg.cameras.items() if s.enabled}
    cam_desc = []
    for key, spec in enabled.items():
        d = spec.use_depth if args.depth is None or spec.backend != "realsense" else args.depth
        cam_desc.append(f"{key}({spec.backend}{'+depth' if d else ''})")
    print(f"[INFO] cameras: {', '.join(cam_desc) or 'NONE - enable them with ./run.sh scan --assign'}")
    if args.task:
        cmd.append(f"--dataset.single_task={args.task}")
    if args.episodes is not None:
        cmd.append(f"--dataset.num_episodes={args.episodes}")
    if args.episode_time is not None:
        cmd.append(f"--dataset.episode_time_s={args.episode_time}")
    if args.reset_time is not None:
        cmd.append(f"--dataset.reset_time_s={args.reset_time}")
    if args.fps is not None:
        cmd.append(f"--dataset.fps={args.fps}")
    if args.display:
        cmd.append("--display_data=true")
    if args.resume:
        cmd.append("--resume=true")
    if args.push_to_hub:
        cmd.append("--dataset.push_to_hub=true")

    cmd.extend(extra)
    print(">>> Running:", " ".join(cmd))
    if args.dry_run:
        return

    env = os.environ.copy()
    if not args.push_to_hub:
        env.setdefault("HF_HUB_OFFLINE", "1")
    subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    main()

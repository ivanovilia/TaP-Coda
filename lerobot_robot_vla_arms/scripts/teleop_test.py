#!/usr/bin/env python3
"""Safe teleoperation & joint testing for VLA_Bot (both 7-DOF arms or single arm).

Modes:
    # 1. Read-only live encoder/degree telemetry (TORQUE OFF, nothing moves — run right after calibration!):
    python scripts/teleop_test.py --read-only --arms both
    python scripts/teleop_test.py --read-only --arms left --followers-only

    # 2. Teleoperation (gentle startup sync, then the follower tracks the leader at full speed;
    #    joint position limits always enforced). Add --cameras for the live video mosaic:
    python scripts/teleop_test.py --arms both --cameras
    python scripts/teleop_test.py --arms left
    python scripts/teleop_test.py --arms right
    python scripts/teleop_test.py --rate-limit          # re-enable the per-tick vel/accel clamp
    python scripts/teleop_test.py --speed 120           # rate-limit to 120 deg/s

    # 3. Standard LeRobot `lerobot-teleoperate` CLI with generated draccus config:
    python scripts/teleop_test.py --standard --arms both
"""

from __future__ import annotations

import argparse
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
    load_bench_config,
)
from lerobot_robot_vla_arms.runtime import BimanualCell
from lerobot_robot_vla_arms.safety import LeaderSync, SafetyClamp, build_speed_scaled_safety
from lerobot_robot_vla_arms.viz import MosaicWindow


def run_standard_teleop(cfg_path: Path, arms: str, extra_args: list[str]) -> None:
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "make_lerobot_config.py"), "--config", str(cfg_path)],
        check=True,
    )
    yaml_map = {
        "both": "teleoperate_bimanual.yaml",
        "left": "teleoperate_left.yaml",
        "right": "teleoperate_right.yaml",
    }
    lr_cfg = DEFAULT_LEROBOT_CONFIG_DIR / yaml_map[arms]
    bin_path = shutil.which("lerobot-teleoperate")
    cmd = [bin_path] if bin_path else [sys.executable, "-m", "lerobot.scripts.lerobot_teleoperate"]
    cmd.extend([f"--config_path={lr_cfg}", *extra_args])
    print(">>> Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def run_read_only(cfg, arms: str, *, followers_only: bool, leaders_only: bool, hz: int) -> None:
    from scripts.persist_calibration import make_arm_device

    sides = ("left", "right") if arms == "both" else (arms,)
    devices: list[tuple[str, object]] = []
    for side in sides:
        if not leaders_only:
            devices.append((f"{side}_follower", make_arm_device(cfg, f"{side}_follower")))
        if not followers_only:
            devices.append((f"{side}_leader", make_arm_device(cfg, f"{side}_leader")))

    try:
        for role, dev in devices:
            dev.bus.connect()
            dev.bus.disable_torque()
            cal_state = "CALIBRATED" if (dev.calibration and dev.bus.is_calibrated) else "UNCALIBRATED/MISMATCH"
            print(f"[Connected] {role:15s} ({dev.config.port}) -> {cal_state}")

        print("\nStreaming live normalized positions (TORQUE OFF). Move joints by hand; Ctrl+C to stop.\n")
        period = 1.0 / max(1, hz)
        while True:
            t0 = time.perf_counter()
            lines: list[str] = []
            for role, dev in devices:
                use_norm = bool(dev.calibration and dev.bus.is_calibrated)
                pos = dev.bus.sync_read("Present_Position", normalize=use_norm, num_retry=2)
                formatted = " ".join(f"{k}:{v:6.1f}" for k, v in pos.items())
                lines.append(f"{role:14s} [{'deg/%' if use_norm else 'raw'}]: {formatted}")
            print(" | ".join(lines), end="\r", flush=True)
            time.sleep(max(0.0, period - (time.perf_counter() - t0)))
    except KeyboardInterrupt:
        print("\nStopped read-only monitor.")
    finally:
        for _, dev in devices:
            if dev.bus.is_connected:
                dev.bus.disconnect(disable_torque=False)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    p.add_argument("--arms", choices=("both", "left", "right"), default="both")
    p.add_argument("--hz", type=int, help="Control loop frequency (default from config/robot.yaml: 30)")
    p.add_argument("--speed", type=float, metavar="DEG_S", help="Max joint speed in deg/s (e.g. 120, 240, 360)")
    p.add_argument("--sync-speed", type=float, metavar="DEG_S", help="Startup alignment speed in deg/s (default: 60)")
    p.add_argument("--cameras", action="store_true", help="Also open enabled cameras and show the live video mosaic")
    p.add_argument("--no-window", action="store_true", help="With --cameras: open cameras but do not show a window")
    rl = p.add_mutually_exclusive_group()
    rl.add_argument("--rate-limit", dest="rate_limit", action="store_true", default=None,
                    help="Enforce per-tick velocity/accel limits from config (default: safety.teleop_rate_limit)")
    rl.add_argument("--no-rate-limit", dest="rate_limit", action="store_false",
                    help="Position limits only: follower tracks the leader at full speed")
    p.add_argument("--read-only", action="store_true", help="Torque-OFF live position monitor (safe right after calibration)")
    p.add_argument("--followers-only", action="store_true", help="With --read-only: read follower arm(s) only")
    p.add_argument("--leaders-only", action="store_true", help="With --read-only: read leader arm(s) only")
    p.add_argument("--standard", action="store_true", help="Delegate to standard `lerobot-teleoperate` CLI")
    args, extra = p.parse_known_args()

    cfg = load_bench_config(args.config)
    hz = args.hz or cfg.fps

    if args.standard:
        run_standard_teleop(cfg.path, args.arms, extra)
        return

    if args.read_only:
        run_read_only(
            cfg,
            args.arms,
            followers_only=args.followers_only,
            leaders_only=args.leaders_only,
            hz=min(hz, 15),
        )
        return

    rate_limit = cfg.teleop_rate_limit if args.rate_limit is None else bool(args.rate_limit)
    if args.speed is not None:
        rate_limit = True
    print(f"=== Teleop (arms={args.arms}, {hz} Hz, {'rate-limited' if rate_limit else 'full leader speed, position limits only'}) ===")
    print("NOTE: On Ctrl+C / q, follower torque turns OFF (arms go limp) — support arms before stopping!")

    eff_sync_speed = (
        float(args.sync_speed)
        if args.sync_speed is not None
        else (min(float(args.speed), max(45.0, 0.5 * float(args.speed))) if args.speed is not None else max(60.0, cfg.sync_speed))
    )
    cfg.safety.rate_limit = rate_limit
    cfg.safety = build_speed_scaled_safety(cfg.safety, hz=hz, speed_deg_s=args.speed)
    sync = LeaderSync(fps=hz, sync_speed=eff_sync_speed, tolerance=cfg.sync_tolerance, limits=cfg.safety.limits)
    period = 1.0 / max(1, hz)
    win = MosaicWindow("VLA_Bot teleop", enabled=args.cameras and not args.no_window)

    with BimanualCell(cfg, arms=args.arms, followers=True, leaders=True, cameras=args.cameras) as cell:
        init_obs = cell.get_observation()
        sync.reset({k: float(v) for k, v in init_obs.items() if k.endswith(".pos")})
        print(f"[Connected] Followers pinned to present pose; easing onto leaders at {eff_sync_speed:.0f} deg/s (SYNCING)...")
        tick = 0
        loop_hz = 0.0
        t_hz = time.perf_counter()
        try:
            while True:
                t0 = time.perf_counter()
                obs = cell.get_observation()
                f_pos = {k: float(v) for k, v in obs.items() if k.endswith(".pos")}
                l_pos = cell.get_leader_action()

                cmd, gap = sync.step(f_pos, l_pos)
                cell.send(cmd)

                state_tag = "LIVE" if sync.synced else f"SYNCING (max gap {gap:5.1f})"
                clamp_info = (
                    f" limited={list(cell.last_report.limited.keys())}" if cell.last_report.limited else ""
                )
                if tick % max(1, hz // 5) == 0:
                    print(f"[{state_tag}] {loop_hz:4.1f} Hz{clamp_info:35s}", end="\r", flush=True)

                if win.enabled:
                    key = win.show(obs, status_lines=[f"{state_tag}  {loop_hz:4.1f} Hz{clamp_info}", "q = quit (support the arms!)"])
                    if key in ("q", "\x1b"):
                        break

                tick += 1
                if tick % 30 == 0:
                    now = time.perf_counter()
                    loop_hz = 30.0 / max(1e-6, now - t_hz)
                    t_hz = now
                time.sleep(max(0.0, period - (time.perf_counter() - t0)))
        except KeyboardInterrupt:
            print("\nStopping teleop (releasing follower torque)...")
        finally:
            win.close()


if __name__ == "__main__":
    main()

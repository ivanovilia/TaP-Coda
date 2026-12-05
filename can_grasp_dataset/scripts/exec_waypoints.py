#!/usr/bin/env python3
"""Execute a JSON sequence of safety-clamped joint-space waypoints on one VLA_Bot follower arm.

Designed for Phase 4 drop-off trajectories (planned by `household_perception.dropoff_bridge`),
seamlessly preserving live holding grip & wrist_roll when starting from a held carry pose.

Examples:
    ./run.sh scripts/exec_waypoints.py --arm right --plan /tmp/drop_plan.json --dry-run
    ./run.sh scripts/exec_waypoints.py --arm right --plan /tmp/drop_plan.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

from vla_can_grasp.config import ACTION_KEYS, JOINTS, load_config
from vla_can_grasp.infer_fsm import GRIPPER, W_ROLL, VerticalMoveTo
from vla_can_grasp.loop import Ticker
from vla_can_grasp.motion import MoveTo, body_accels, joint_speeds


def _validate_waypoints(waypoints: list[dict[str, Any]], limits: dict[str, tuple[float, float]]) -> list[str]:
    problems: list[str] = []
    for idx, wp in enumerate(waypoints):
        name = wp.get("name", f"wp_{idx}")
        pose = wp.get("pose") or {}
        for k in ACTION_KEYS:
            if k not in pose:
                problems.append(f"{name}: missing key {k}")
                continue
            j = k.removesuffix(".pos")
            val = float(pose[k])
            if j in limits:
                lo, hi = limits[j]
                if val < lo - 1e-3 or val > hi + 1e-3:
                    problems.append(f"{name}: {j}={val:.2f} outside [{lo:.2f}, {hi:.2f}]")
    return problems


def _speeds_and_accels(cfg, speed_mode: str) -> tuple[dict[str, float], dict[str, float]]:
    if speed_mode == "empty":
        body_speed = max(float(cfg.fsm.move_speed), float(cfg.fsm.max_move_speed))
        body_accel = max(float(cfg.fsm.move_accel), 1500.0)
        grip_speed = max(float(cfg.fsm.gripper_speed), 240.0)
    else:
        body_speed = float(cfg.fsm.move_speed)
        body_accel = float(cfg.fsm.move_accel)
        grip_speed = float(cfg.fsm.gripper_speed)
    return joint_speeds(body_speed, grip_speed), body_accels(body_accel)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--arm", choices=["left", "right"], required=True)
    p.add_argument("--config", help="explicit YAML config path (overrides --arm)")
    p.add_argument("--plan", help="explicit JSON plan file containing {'waypoints': [...]}")
    p.add_argument("--name", help="saved trajectory name under config/trajectories/<name>.json")
    p.add_argument("--dry-run", action="store_true", help="validate all waypoints against safety limits without moving hardware")
    p.add_argument(
        "--squeeze-delta",
        type=float,
        default=3.5,
        help="extra gripper squeeze (units toward closed) when preserving live hold during carry moves (default: 3.5)",
    )
    p.add_argument(
        "--preserve-live-hold",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="preserve live measured gripper hold & wrist_roll on carry waypoints before release (default: True)",
    )
    p.add_argument("--keep-torque", action="store_true", help="keep torque ON after final waypoint")
    args = p.parse_args()

    cfg = load_config(args.config, arm=args.arm)
    if args.plan:
        plan_path = Path(args.plan).expanduser()
    elif args.name:
        plan_path = cfg.path.parent / "trajectories" / f"{args.name}.json"
    else:
        raise SystemExit("[FAIL] Pass either --name <traj> or --plan <file.json>.")
    if not plan_path.is_file():
        raise SystemExit(f"[FAIL] Trajectory file not found: {plan_path}")
    plan_data = json.loads(plan_path.read_text(encoding="utf-8"))
    waypoints: list[dict[str, Any]] = list(plan_data.get("waypoints") or [])
    if not waypoints:
        raise SystemExit("[FAIL] Plan JSON contains no waypoints.")

    problems = _validate_waypoints(waypoints, cfg.safety.limits)
    if problems:
        raise SystemExit("[FAIL] Waypoint safety validation failed:\n  " + "\n  ".join(problems))

    print(f"[{cfg.arm.side}] Plan validated: {len(waypoints)} waypoint(s): {[w.get('name') for w in waypoints]}")
    if args.dry_run:
        for i, wp in enumerate(waypoints):
            pose = wp["pose"]
            short = {j: round(float(pose[f"{j}.pos"]), 1) for j in JOINTS}
            print(
                f"  [{i+1}/{len(waypoints)}] {wp.get('name'):18s} mode={wp.get('speed_mode','carry'):5s} "
                f"vert={bool(wp.get('keep_vertical', False))} pause={float(wp.get('pause_s', 0.0)):.2f}s -> {short}"
            )
        print("[OK] Dry-run waypoint validation passed.")
        return

    from vla_can_grasp.hardware import RobotCell

    # Retry transient Feetech handshake hiccups (e.g. after long navigation) before failing
    cell = RobotCell(cfg, leader=False, cameras=False)
    for attempt in range(1, 4):
        try:
            cell.connect()
            break
        except RuntimeError as exc:
            cell.disconnect()
            if attempt >= 3:
                raise
            print(f"[{cfg.arm.side}] Connect attempt {attempt}/3 failed ({exc}); retrying in 0.5s...")
            time.sleep(0.5)

    try:
        ticker = Ticker(cfg.fps)
        obs = cell.get_observation()
        cur = {k: float(obs[k]) for k in ACTION_KEYS}

        # Preserve live squeeze & wrist_roll from the held object until a waypoint opens the gripper.
        live_roll = float(cur[W_ROLL])
        closed_is_low = cfg.fsm.grip_close < cfg.fsm.grip_open
        if closed_is_low:
            live_hold_grip = max(float(cfg.safety.limits["gripper"][0]), cur[GRIPPER] - abs(args.squeeze_delta))
        else:
            live_hold_grip = min(float(cfg.safety.limits["gripper"][1]), cur[GRIPPER] + abs(args.squeeze_delta))
        released = False

        for i, wp in enumerate(waypoints):
            name = str(wp.get("name", f"wp_{i}"))
            speed_mode = str(wp.get("speed_mode", "carry"))
            keep_vertical = bool(wp.get("keep_vertical", False))
            pause_s = max(0.0, float(wp.get("pause_s", 0.0)))
            target = {k: float(wp["pose"][k]) for k in ACTION_KEYS}

            # Detect gripper-release waypoint (target gripper moving toward open)
            is_release_wp = (
                (closed_is_low and target[GRIPPER] >= cfg.fsm.grip_open - 15.0)
                or ((not closed_is_low) and target[GRIPPER] <= cfg.fsm.grip_open + 15.0)
            )
            if is_release_wp:
                released = True

            if args.preserve_live_hold and not released and speed_mode == "carry":
                target[W_ROLL] = live_roll
                target[GRIPPER] = live_hold_grip
            elif args.preserve_live_hold and is_release_wp and speed_mode == "carry":
                target[W_ROLL] = live_roll

            speeds, accels = _speeds_and_accels(cfg, speed_mode)
            if keep_vertical and not released:
                move = VerticalMoveTo(
                    cur,
                    target,
                    speeds,
                    cfg.fps,
                    accels,
                    wrist_flex_limits=cfg.safety.limits["wrist_flex"],
                    keep_vertical=True,
                    lock_wrist_roll=True,
                    hold_gripper=target[GRIPPER],
                )
            else:
                move = MoveTo(cur, target, speeds, cfg.fps, accels)

            print(
                f"[{cfg.arm.side}] [{i+1}/{len(waypoints)}] {name} "
                f"(mode={speed_mode}, vert={keep_vertical and not released}, {move.duration_s:.2f}s)..."
            )
            while not move.done:
                cur = cell.send(move.next())
                ticker.wait()

            if pause_s > 0.0:
                pause_ticks = max(1, int(round(pause_s * cfg.fps)))
                for _ in range(pause_ticks):
                    cur = cell.send(cur)
                    ticker.wait()

        if args.keep_torque:
            cell.keep_torque_on_disconnect = True
    finally:
        cell.disconnect()
    print(f"[{cfg.arm.side}] Drop-off sequence complete (torque {'ON' if args.keep_torque else 'OFF'}).")


if __name__ == "__main__":
    main()

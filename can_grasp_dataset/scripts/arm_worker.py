#!/usr/bin/env python3
"""Persistent low-latency arm motion worker for `clean_kitchen_table`.

Imports LeRobot & `lerobot_robot_vla_arms` ONCE at startup (while Nav2 drives to the table),
eliminating the ~8 s per-invocation cold-start latency on Jetson Orin.

Safety invariant: every command connects the follower serial port, executes its safety-clamped
motion, and ALWAYS disconnects the serial port before replying (keeping torque ON only when
explicitly requested), so `infer_can_grasp.py` always has exclusive serial bus ownership.

Protocol: newline-delimited JSON on stdin -> one JSON response line on stdout.
Supported commands:
  {"cmd": "move_pose", "arms": ["right", "left"], "pose": "SCAN_WIDE", "keep_torque": true, "speed_scale": 0.85}
  {"cmd": "exec_trajectory", "arm": "right", "name": "sink_right", "dry_run": false}
  {"cmd": "exec_waypoints", "arm": "right", "waypoints": [...], "dry_run": false}
  {"cmd": "park", "arm": "right", "open": true}
  {"cmd": "quit"}
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time
from typing import Any

from vla_can_grasp.config import ACTION_KEYS, load_config
from vla_can_grasp.hardware import RobotCell
from vla_can_grasp.infer_fsm import GRIPPER, W_ROLL, VerticalMoveTo
from vla_can_grasp.loop import Ticker
from vla_can_grasp.motion import MoveTo, body_accels, joint_speeds

# Pre-import the heavy LeRobot follower class once at worker startup.
from lerobot_robot_vla_arms.extended_follower import ExtendedSOFollower, ExtendedSOFollowerConfig  # noqa: F401

_CFG_CACHE: dict[str, tuple[float, Any]] = {}


def _get_cfg(side: str):
    """Cached load_config(arm=side) that auto-reloads if arm_<side>.yaml mtime changes."""
    cached = _CFG_CACHE.get(side)
    if cached is not None:
        mtime, cfg = cached
        try:
            if cfg.path.stat().st_mtime == mtime:
                return cfg
        except OSError:
            pass
    cfg = load_config(arm=side)
    try:
        _CFG_CACHE[side] = (cfg.path.stat().st_mtime, cfg)
    except OSError:
        pass
    return cfg


def _connect_with_retry(cfg, attempts: int = 3) -> RobotCell:
    cell = RobotCell(cfg, leader=False, cameras=False)
    for attempt in range(1, attempts + 1):
        try:
            cell.connect()
            return cell
        except RuntimeError as exc:
            cell.disconnect()
            if attempt >= attempts:
                raise
            print(f"[{cfg.arm.side}] Connect attempt {attempt}/{attempts} failed ({exc}); retrying...", file=sys.stderr, flush=True)
            time.sleep(0.5)
    raise RuntimeError("unreachable")


def _move_single_arm_pose(side: str, pose_name: str, *, keep_torque: bool, speed_scale: float) -> dict[str, Any]:
    cfg = _get_cfg(side)
    if pose_name not in cfg.poses:
        return {"ok": False, "arm": side, "error": f"Pose {pose_name!r} not in {cfg.path}"}
    target = {k: float(cfg.poses[pose_name][k]) for k in ACTION_KEYS}

    cell = _connect_with_retry(cfg)
    try:
        ticker = Ticker(cfg.fps)
        obs = cell.get_observation()
        cur = {k: float(obs[k]) for k in ACTION_KEYS}
        body_speed = max(float(cfg.fsm.move_speed), float(cfg.fsm.max_move_speed) * speed_scale)
        body_accel = max(float(cfg.fsm.move_accel), 1500.0 * speed_scale)
        grip_speed = max(float(cfg.fsm.gripper_speed), 240.0 * speed_scale)
        move = MoveTo(cur, target, joint_speeds(body_speed, grip_speed), cfg.fps, body_accels(body_accel))
        while not move.done:
            cell.send(move.next())
            ticker.wait()
        time.sleep(0.04)
        if keep_torque:
            cell.keep_torque_on_disconnect = True
        return {"ok": True, "arm": side, "pose": pose_name, "duration_s": round(move.duration_s, 2)}
    finally:
        cell.disconnect()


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


def _exec_waypoints_impl(
    side: str,
    waypoints: list[dict[str, Any]],
    *,
    dry_run: bool = False,
    preserve_live_hold: bool = True,
    squeeze_delta: float = 3.5,
    keep_torque: bool = False,
) -> dict[str, Any]:
    cfg = _get_cfg(side)
    if not waypoints:
        return {"ok": False, "arm": side, "error": "empty waypoints"}
    problems = _validate_waypoints(waypoints, cfg.safety.limits)
    if problems:
        return {"ok": False, "arm": side, "error": "; ".join(problems)}
    if dry_run:
        return {"ok": True, "arm": side, "dry_run": True, "num_waypoints": len(waypoints)}

    cell = _connect_with_retry(cfg)
    try:
        ticker = Ticker(cfg.fps)
        obs = cell.get_observation()
        cur = {k: float(obs[k]) for k in ACTION_KEYS}

        live_roll = float(cur[W_ROLL])
        closed_is_low = cfg.fsm.grip_close < cfg.fsm.grip_open
        if closed_is_low:
            live_hold_grip = max(float(cfg.safety.limits["gripper"][0]), cur[GRIPPER] - abs(squeeze_delta))
        else:
            live_hold_grip = min(float(cfg.safety.limits["gripper"][1]), cur[GRIPPER] + abs(squeeze_delta))
        released = False

        for i, wp in enumerate(waypoints):
            name = str(wp.get("name", f"wp_{i}"))
            speed_mode = str(wp.get("speed_mode", "carry"))
            keep_vertical = bool(wp.get("keep_vertical", False))
            pause_s = max(0.0, float(wp.get("pause_s", 0.0)))
            target = {k: float(wp["pose"][k]) for k in ACTION_KEYS}

            is_release_wp = (
                (closed_is_low and target[GRIPPER] >= cfg.fsm.grip_open - 15.0)
                or ((not closed_is_low) and target[GRIPPER] <= cfg.fsm.grip_open + 15.0)
            )
            if is_release_wp:
                released = True

            if preserve_live_hold and not released and speed_mode == "carry":
                target[W_ROLL] = live_roll
                target[GRIPPER] = live_hold_grip
            elif preserve_live_hold and is_release_wp and speed_mode == "carry":
                target[W_ROLL] = live_roll

            if speed_mode == "empty":
                body_speed = max(float(cfg.fsm.move_speed), float(cfg.fsm.max_move_speed))
                body_accel = max(float(cfg.fsm.move_accel), 1500.0)
                grip_speed = max(float(cfg.fsm.gripper_speed), 240.0)
            else:
                body_speed = float(cfg.fsm.move_speed)
                body_accel = float(cfg.fsm.move_accel)
                grip_speed = float(cfg.fsm.gripper_speed)
            speeds, accels = joint_speeds(body_speed, grip_speed), body_accels(body_accel)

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
                f"[{side}] [{i+1}/{len(waypoints)}] {name} (mode={speed_mode}, {move.duration_s:.2f}s)...",
                file=sys.stderr,
                flush=True,
            )
            while not move.done:
                cur = cell.send(move.next())
                ticker.wait()

            if pause_s > 0.0:
                for _ in range(max(1, int(round(pause_s * cfg.fps)))):
                    cur = cell.send(cur)
                    ticker.wait()

        if keep_torque:
            cell.keep_torque_on_disconnect = True
        return {"ok": True, "arm": side, "num_waypoints": len(waypoints)}
    finally:
        cell.disconnect()


def _park_arm_impl(side: str, *, open_first: bool, open_pos: float = 60.0) -> dict[str, Any]:
    cfg = _get_cfg(side)
    if "HOME" not in cfg.poses:
        return {"ok": False, "arm": side, "error": f"HOME not in {cfg.path}"}
    cell = _connect_with_retry(cfg)
    try:
        ticker = Ticker(cfg.fps)
        obs = cell.get_observation()
        cur = {k: float(obs[k]) for k in ACTION_KEYS}
        body_speed = max(float(cfg.fsm.move_speed), float(cfg.fsm.max_move_speed) * 0.8)
        body_accel = max(float(cfg.fsm.move_accel), 1200.0)
        grip_speed = max(float(cfg.fsm.gripper_speed), 240.0)
        speeds, accels = joint_speeds(body_speed, grip_speed), body_accels(body_accel)

        if open_first:
            open_target = dict(cur)
            open_target[GRIPPER] = float(open_pos)
            mv = MoveTo(cur, open_target, speeds, cfg.fps, accels)
            while not mv.done:
                cur = cell.send(mv.next())
                ticker.wait()
            time.sleep(0.3)

        home_target = {k: float(cfg.poses["HOME"][k]) for k in ACTION_KEYS}
        mv = MoveTo(cur, home_target, speeds, cfg.fps, accels)
        while not mv.done:
            cell.send(mv.next())
            ticker.wait()
        time.sleep(0.1)
        return {"ok": True, "arm": side, "pose": "HOME"}
    finally:
        cell.disconnect()


def _handle(req: dict[str, Any]) -> dict[str, Any]:
    cmd = str(req.get("cmd", ""))
    t0 = time.perf_counter()
    try:
        if cmd == "move_pose":
            arms = [str(a) for a in (req.get("arms") or [req.get("arm", "right")])]
            pose = str(req.get("pose", "SCAN_WIDE"))
            keep_torque = bool(req.get("keep_torque", False))
            speed_scale = float(req.get("speed_scale", 0.95))
            if len(arms) > 1:
                with ThreadPoolExecutor(max_workers=len(arms)) as ex:
                    futs = [
                        ex.submit(_move_single_arm_pose, a, pose, keep_torque=keep_torque, speed_scale=speed_scale)
                        for a in arms
                    ]
                    results = [f.result() for f in futs]
            else:
                results = [_move_single_arm_pose(arms[0], pose, keep_torque=keep_torque, speed_scale=speed_scale)]
            ok = all(r.get("ok") for r in results)
            return {"ok": ok, "results": results, "elapsed_s": round(time.perf_counter() - t0, 2)}

        if cmd == "exec_trajectory":
            arm = str(req["arm"])
            name = str(req["name"])
            cfg = _get_cfg(arm)
            traj_path = cfg.path.parent / "trajectories" / f"{name}.json"
            if not traj_path.is_file():
                return {"ok": False, "error": f"Trajectory not found: {traj_path}"}
            data = json.loads(traj_path.read_text(encoding="utf-8"))
            res = _exec_waypoints_impl(
                arm,
                list(data.get("waypoints") or []),
                dry_run=bool(req.get("dry_run", False)),
                preserve_live_hold=bool(req.get("preserve_live_hold", True)),
                keep_torque=bool(req.get("keep_torque", False)),
            )
            res["trajectory"] = name
            res["elapsed_s"] = round(time.perf_counter() - t0, 2)
            return res

        if cmd == "exec_waypoints":
            arm = str(req["arm"])
            res = _exec_waypoints_impl(
                arm,
                list(req.get("waypoints") or []),
                dry_run=bool(req.get("dry_run", False)),
                preserve_live_hold=bool(req.get("preserve_live_hold", True)),
                keep_torque=bool(req.get("keep_torque", False)),
            )
            res["elapsed_s"] = round(time.perf_counter() - t0, 2)
            return res

        if cmd == "park":
            arm = str(req["arm"])
            res = _park_arm_impl(arm, open_first=bool(req.get("open", False)))
            res["elapsed_s"] = round(time.perf_counter() - t0, 2)
            return res

        if cmd == "ping":
            return {"ok": True, "pong": True}

        return {"ok": False, "error": f"unknown cmd: {cmd!r}"}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "elapsed_s": round(time.perf_counter() - t0, 2)}


def main() -> None:
    print(json.dumps({"ready": True}), flush=True)
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            print(json.dumps({"ok": False, "error": f"bad json: {exc}"}), flush=True)
            continue
        if req.get("cmd") == "quit":
            print(json.dumps({"ok": True, "bye": True}), flush=True)
            break
        resp = _handle(req)
        print(json.dumps(resp), flush=True)


if __name__ == "__main__":
    main()

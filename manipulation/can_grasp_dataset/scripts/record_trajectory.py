#!/usr/bin/env python3
"""Hand-guide (torque-OFF, no leader arm) to record a multi-waypoint drop-off trajectory.

Saves JSON trajectories under `config/trajectories/<name>.json` in the exact format
executed by `scripts/exec_waypoints.py` and `household_perception/dropoff_bridge.py`.

Controls while guiding the follower arm by hand (type + Enter):
    Enter / c   Capture CARRY waypoint (gentle speed, keeps holding object)
    v           Capture CARRY waypoint with vertical pitch lock (keep_vertical=True)
    o           Capture RELEASE here (safely moves here while holding, then opens gripper + pauses)
    e           Capture EMPTY/RETRACT waypoint (fast speed, gripper open, e.g. lift clear of rim)
    h           Append fast return to HOME, save trajectory, and exit
    u           Undo last captured waypoint
    d           Save trajectory as-is (without appending HOME) and exit
    q           Quit without saving

Examples:
    ./run.sh scripts/record_trajectory.py --arm right --name sink_right
    ./run.sh scripts/record_trajectory.py --arm right --name bin_right --force
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any

from vla_can_grasp.config import ACTION_KEYS, JOINTS, load_config
from vla_can_grasp.hardware import RobotCell
from vla_can_grasp.loop import Ticker, stdin_line

SHORT = {
    "base_pan": "base",
    "shoulder_pan": "pan",
    "shoulder_lift": "lift",
    "elbow_flex": "elbow",
    "wrist_flex": "wflex",
    "wrist_roll": "roll",
    "gripper": "grip",
}


def default_trajectories_dir(cfg_path: Path) -> Path:
    return cfg_path.parent / "trajectories"


def _outside_limits(pos: dict[str, float], limits: dict[str, tuple[float, float]]) -> list[str]:
    bad: list[str] = []
    for j, v in pos.items():
        if j in limits:
            lo, hi = limits[j]
            if v < lo or v > hi:
                bad.append(f"{SHORT[j]}={v:.1f} not in [{lo:.1f},{hi:.1f}]")
    return bad


def _pose_dict(pos: dict[str, float], *, gripper_override: float | None = None) -> dict[str, float]:
    out = {f"{j}.pos": round(float(pos[j]), 3) for j in JOINTS}
    if gripper_override is not None:
        out["gripper.pos"] = round(float(gripper_override), 3)
    return out


def _max_body_diff(a: dict[str, float], b: dict[str, float]) -> float:
    return max(abs(float(a[k]) - float(b[k])) for k in ACTION_KEYS if k != "gripper.pos")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--arm", choices=["left", "right"], default="right")
    p.add_argument("--name", required=True, help="trajectory name, e.g. sink_right, bin_right, bin_left")
    p.add_argument("--config", help="explicit YAML config path (overrides --arm)")
    p.add_argument("--out", help="explicit output JSON path (default: config/trajectories/<name>.json)")
    p.add_argument("--force", action="store_true", help="overwrite existing trajectory file")
    p.add_argument("--release-pause", type=float, default=0.45, help="pause after opening gripper (default: 0.45s)")
    args = p.parse_args()

    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.name):
        sys.exit(f"Invalid trajectory name {args.name!r}: use letters, digits, _ or -")
    if not sys.stdin.isatty():
        sys.exit("Needs an interactive terminal.")

    cfg = load_config(args.config, arm=args.arm)
    out_path = Path(args.out).expanduser() if args.out else default_trajectories_dir(cfg.path) / f"{args.name}.json"
    if out_path.exists() and not args.force:
        sys.exit(f"Trajectory already exists: {out_path}\nPass --force to overwrite.")

    waypoints: list[dict[str, Any]] = []
    carry_idx = 0
    retract_idx = 0
    has_released = False

    with RobotCell(cfg, leader=False, cameras=False) as cell:
        cell.robot.bus.disable_torque(num_retry=3)
        ticker = Ticker(min(cfg.fps, 20.0))
        print(
            f"\n[{cfg.arm.side}] TEACH TRAJECTORY {args.name!r} (torque OFF, no leader arm).\n"
            "  Enter/c = CARRY waypoint (gentle) | v = CARRY upright | o = RELEASE (open gripper here)\n"
            "  e = EMPTY/RETRACT waypoint (fast) | h = append HOME & SAVE | u = undo | d = save | q = quit\n"
        )
        while True:
            obs = cell.get_observation()
            pos = {j: float(obs[f"{j}.pos"]) for j in JOINTS}
            bad = _outside_limits(pos, cfg.safety.limits)
            line = "  ".join(f"{SHORT[j]} {v:6.1f}" for j, v in pos.items())
            warn = f" | OUTSIDE LIMITS: {', '.join(bad)}" if bad else ""
            sys.stdout.write(f"\r[{len(waypoints)} wps] {line}{warn}   ")
            sys.stdout.flush()

            typed = stdin_line()
            if typed is not None:
                cmd = typed.strip().lower()
                print()
                if cmd in ("q", "quit"):
                    print("Aborted without saving.")
                    return

                if cmd in ("u", "undo"):
                    if waypoints:
                        removed = waypoints.pop()
                        print(f"Removed waypoint {removed['name']!r} ({len(waypoints)} remaining).")
                    else:
                        print("No waypoints to undo.")
                    continue

                if cmd in ("", "c", "carry", "v", "vert", "vertical"):
                    if bad:
                        print(f"[WARN] Joint(s) outside limits ({', '.join(bad)}); move inside limits before capturing.")
                        continue
                    carry_idx += 1
                    vert = cmd in ("v", "vert", "vertical")
                    wp = {
                        "name": f"carry_{carry_idx}",
                        "pose": _pose_dict(pos),
                        "speed_mode": "carry",
                        "keep_vertical": vert,
                        "pause_s": 0.10,
                    }
                    waypoints.append(wp)
                    print(f"Captured #{len(waypoints)} {wp['name']} (mode=carry, vert={vert}).")
                    continue

                if cmd in ("o", "open", "release"):
                    if bad:
                        print(f"[WARN] Joint(s) outside limits ({', '.join(bad)}); move inside limits before capturing.")
                        continue
                    hold_pose = _pose_dict(pos)
                    # Always ensure arm arrives here STILL HOLDING before opening gripper!
                    if not waypoints or _max_body_diff(waypoints[-1]["pose"], hold_pose) > 2.0:
                        pre_wp = {
                            "name": "arrive_release",
                            "pose": hold_pose,
                            "speed_mode": "carry",
                            "keep_vertical": False,
                            "pause_s": 0.15,
                        }
                        waypoints.append(pre_wp)
                        print(f"Captured #{len(waypoints)} {pre_wp['name']} (move here while holding).")
                    rel_wp = {
                        "name": "release_open",
                        "pose": _pose_dict(pos, gripper_override=cfg.fsm.grip_open),
                        "speed_mode": "carry",
                        "keep_vertical": False,
                        "pause_s": float(args.release_pause),
                    }
                    waypoints.append(rel_wp)
                    has_released = True
                    print(
                        f"Captured #{len(waypoints)} {rel_wp['name']} "
                        f"(open gripper to {cfg.fsm.grip_open:.0f}, pause {args.release_pause:.2f}s)."
                    )
                    continue

                if cmd in ("e", "empty", "retract"):
                    if bad:
                        print(f"[WARN] Joint(s) outside limits ({', '.join(bad)}); move inside limits before capturing.")
                        continue
                    retract_idx += 1
                    grip_val = cfg.fsm.grip_open if has_released else pos["gripper"]
                    wp = {
                        "name": f"retract_{retract_idx}",
                        "pose": _pose_dict(pos, gripper_override=grip_val),
                        "speed_mode": "empty",
                        "keep_vertical": False,
                        "pause_s": 0.0,
                    }
                    waypoints.append(wp)
                    print(f"Captured #{len(waypoints)} {wp['name']} (mode=empty, fast).")
                    continue

                if cmd in ("h", "home", "d", "done", "save"):
                    if cmd in ("h", "home"):
                        if "HOME" not in cfg.poses:
                            print(f"[WARN] HOME pose not found in {cfg.path}; saving without HOME.")
                        else:
                            waypoints.append(
                                {
                                    "name": "return_home",
                                    "pose": {k: float(cfg.poses["HOME"][k]) for k in ACTION_KEYS},
                                    "speed_mode": "empty",
                                    "keep_vertical": False,
                                    "pause_s": 0.0,
                                }
                            )
                            print(f"Appended #{len(waypoints)} return_home (mode=empty, fast).")
                    if not waypoints:
                        print("No waypoints recorded; nothing saved.")
                        return
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    payload = {
                        "name": args.name,
                        "arm": cfg.arm.side,
                        "waypoints": waypoints,
                    }
                    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                    print(f"\nSaved {len(waypoints)} waypoint(s) to {out_path}")
                    return

                print(f"Unknown key {cmd!r}. Use Enter/c, v, o, e, h, u, d, or q.")
            ticker.wait()


if __name__ == "__main__":
    main()

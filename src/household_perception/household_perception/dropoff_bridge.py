"""Phase 4 drop-off bridge: on-demand D435+YOLO rim localization -> optional lateral strafe ->
7-DOF SO-101 IK drop/place trajectory -> safety-clamped execution via `exec_waypoints.py`.

CLI examples:
    ros2 run household_perception dropoff_bridge --arm right --object can --scan-only
    ros2 run household_perception dropoff_bridge --arm right --object bowl --target-xyz 0.56 -0.16 0.80 --dry-run
    ros2 run household_perception dropoff_bridge --arm right --object can --no-strafe
    ros2 run household_perception dropoff_bridge --arm right --object cup
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence

from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import yaml

from household_perception.dropoff_planner import (
    DropoffAlignmentPlan,
    DropoffConfig,
    ReceptacleEstimate,
    estimate_receptacle_from_frames,
    plan_receptacle_alignment,
    receptacle_for_object,
)
from household_perception.grasp_bridge import ActRunnerConfig, OnDemandPerception
from household_perception.so101_kinematics import (
    ArmKinematicsConfig,
    SO101Kinematics,
    plan_dropoff_waypoints,
)


def _load_arm_poses(can_grasp_dir: str | Path, arm: str, object_class: str) -> tuple[dict[str, float], dict[str, float]]:
    cfg_path = Path(can_grasp_dir).expanduser() / "config" / f"arm_{arm}.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Arm config not found at {cfg_path}")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    poses = raw.get("poses") or {}
    if "HOME" not in poses:
        raise KeyError(f"HOME pose missing in {cfg_path}")
    home_pose = {str(k): float(v) for k, v in poses["HOME"].items()}
    carry_name = f"TRANSPORT_{object_class.upper()}"
    if carry_name in poses:
        carry_pose = {str(k): float(v) for k, v in poses[carry_name].items()}
    elif "TRANSPORT" in poses:
        carry_pose = {str(k): float(v) for k, v in poses["TRANSPORT"].items()}
    else:
        carry_pose = dict(home_pose)
    return carry_pose, home_pose


def _load_arm_limits(can_grasp_dir: str | Path, arm: str) -> dict[str, tuple[float, float]] | None:
    cfg_path = Path(can_grasp_dir).expanduser() / "config" / f"arm_{arm}.yaml"
    if not cfg_path.is_file():
        return None
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    joints = ((raw.get("limits") or {}).get("joints")) or {}
    if not joints:
        return None
    return {str(k): (float(v[0]), float(v[1])) for k, v in joints.items()}


class DropoffBridge:
    """Coordinates receptacle rim scan, lateral alignment, 7-DOF IK planning, and safe arm execution."""

    def __init__(
        self,
        node: Node,
        dropoff_cfg: DropoffConfig,
        kin_cfg: ArmKinematicsConfig,
        act_cfg: ActRunnerConfig,
    ) -> None:
        self._node = node
        self.dropoff_cfg = dropoff_cfg
        self.act_cfg = act_cfg
        # Sync calibrated limits from arm_{left,right}.yaml if available on this host
        for side in ("right", "left"):
            lims = _load_arm_limits(act_cfg.can_grasp_dir, side)
            if lims:
                kin_cfg.limits_deg[side].update(lims)
        self.kin = SO101Kinematics(kin_cfg)
        self._payloads: list[dict[str, Any]] = []
        self._recording = False
        self._wait_for_base_tf = False
        self._first_raw_t: float | None = None
        self._warmup_until_t: float = 0.0
        node.create_subscription(String, "/perception/detections_json", self._on_json, 20)

    def _on_json(self, msg: String) -> None:
        if not self._recording:
            return
        try:
            payload = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        now = time.monotonic()
        if self._first_raw_t is None:
            self._first_raw_t = now
            if self._warmup_until_t < 0.0:
                self._warmup_until_t = now + abs(self._warmup_until_t)
        if now < self._warmup_until_t:
            return
        if self._wait_for_base_tf and (now - self._first_raw_t) >= 3.0:
            self._wait_for_base_tf = False
        dets = payload.get("detections") or []
        if self._wait_for_base_tf and dets and all(
            d.get("position_base_m") is None and d.get("rim_base_m") is None for d in dets
        ):
            return
        self._payloads.append(payload)

    def scan_receptacle(
        self,
        receptacle_class: str,
        *,
        min_frames: int = 4,
        startup_timeout_s: float = 12.0,
        collect_timeout_s: float = 3.0,
        manage_perception: bool = True,
        conf_threshold: float | None = None,
        model_path: str | None = None,
        camera_warmup_s: float = 1.2,
    ) -> tuple[ReceptacleEstimate | None, int]:
        """Collect multi-frame YOLO+depth rim estimates for `trash_bin` or `sink`, then stop D435/YOLO."""
        self._payloads.clear()
        self._first_raw_t = None
        self._warmup_until_t = -abs(float(camera_warmup_s)) if (manage_perception and camera_warmup_s > 0.0) else 0.0
        self._wait_for_base_tf = True
        eff_conf = conf_threshold
        if eff_conf is None:
            if receptacle_class == "sink":
                eff_conf = self.dropoff_cfg.sink_conf_threshold
            elif receptacle_class == "trash_bin":
                eff_conf = self.dropoff_cfg.bin_conf_threshold
        ctx = (
            OnDemandPerception(
                start_camera=True,
                start_yolo=True,
                conf_threshold=eff_conf,
                model_path=model_path,
            )
            if manage_perception
            else None
        )
        if ctx is not None:
            ctx.__enter__()
        try:
            self._recording = True
            t0 = time.monotonic()
            while rclpy.ok() and not self._payloads and (time.monotonic() - t0) < startup_timeout_s:
                rclpy.spin_once(self._node, timeout_sec=0.05)
                if (
                    self._wait_for_base_tf
                    and self._first_raw_t is not None
                    and (time.monotonic() - self._first_raw_t) >= 3.0
                ):
                    self._wait_for_base_tf = False
            if not self._payloads:
                return None, 0
            t1 = time.monotonic()
            while rclpy.ok() and len(self._payloads) < min_frames and (time.monotonic() - t1) < collect_timeout_s:
                rclpy.spin_once(self._node, timeout_sec=0.05)
        finally:
            self._recording = False
            self._wait_for_base_tf = False
            self._warmup_until_t = 0.0
            if ctx is not None:
                ctx.__exit__(None, None, None)

        est = estimate_receptacle_from_frames(self._payloads, receptacle_class, self.dropoff_cfg)
        return est, len(self._payloads)

    def plan_dropoff(
        self,
        *,
        arm: str,
        object_class: str,
        estimate: ReceptacleEstimate,
    ) -> tuple[DropoffAlignmentPlan, list[dict[str, Any]], dict[str, Any]]:
        align = plan_receptacle_alignment(
            estimate, arm=arm, object_class=object_class, cfg=self.dropoff_cfg
        )
        if not align.ok:
            return align, [], {"ok": False, "stage": "alignment", "reason": align.reason}

        carry_pose, home_pose = _load_arm_poses(self.act_cfg.can_grasp_dir, arm, object_class)
        wps, ik_info = plan_dropoff_waypoints(
            self.kin,
            arm=arm,
            object_class=object_class,
            receptacle_rim_xyz_bf=align.target_after_strafe_xyz_bf,
            carry_pose=carry_pose,
            home_pose=home_pose,
            grip_open_pos=self.dropoff_cfg.grip_open_pos,
            bin_drop_clearance_m=self.dropoff_cfg.bin_drop_clearance_m,
            bin_min_drop_z_m=self.dropoff_cfg.bin_min_drop_z_m,
            sink_hover_clearance_m=self.dropoff_cfg.sink_hover_clearance_m,
            sink_release_clearance_m=self.dropoff_cfg.sink_release_clearance_m,
            sink_min_release_z_m=self.dropoff_cfg.sink_min_release_z_m,
        )
        return align, [w.to_dict() for w in wps], ik_info

    def resolve_saved_trajectory(
        self, arm: str, receptacle_class: str, trajectory_name: str | None = None
    ) -> tuple[str | None, Path | None]:
        name = trajectory_name or self.dropoff_cfg.trajectories.get((receptacle_class, arm))
        if not name:
            return None, None
        path = Path(self.act_cfg.can_grasp_dir).expanduser() / "config" / "trajectories" / f"{name}.json"
        if path.is_file():
            return name, path
        return name, None

    def execute_saved_trajectory(
        self,
        *,
        arm: str,
        receptacle_class: str,
        trajectory_name: str | None = None,
        dry_run: bool = False,
        keep_torque: bool = False,
    ) -> dict[str, Any]:
        can_dir = Path(self.act_cfg.can_grasp_dir).expanduser()
        run_sh = can_dir / "run.sh"
        if not run_sh.is_file():
            return {"ok": False, "error": f"run.sh not found at {run_sh}"}
        name, traj_path = self.resolve_saved_trajectory(arm, receptacle_class, trajectory_name)
        if not name or traj_path is None:
            return {
                "ok": False,
                "error": f"Saved trajectory {name!r} not found for ({receptacle_class}, {arm}) under {can_dir}/config/trajectories/",
            }
        cmd = [
            "bash",
            str(run_sh),
            "scripts/exec_waypoints.py",
            "--arm", arm,
            "--name", name,
        ]
        if dry_run:
            cmd.append("--dry-run")
        if keep_torque:
            cmd.append("--keep-torque")
        self._node.get_logger().info(f"Launching saved trajectory drop-off: {' '.join(cmd)}")
        proc = subprocess.run(cmd, cwd=str(can_dir))
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "mode": "trajectory",
            "trajectory": name,
            "trajectory_path": str(traj_path),
            "arm": arm,
            "receptacle": receptacle_class,
            "dry_run": dry_run,
        }

    def execute_waypoints(
        self,
        *,
        arm: str,
        waypoints: Sequence[dict[str, Any]],
        dry_run: bool = False,
        keep_torque: bool = False,
    ) -> dict[str, Any]:
        can_dir = Path(self.act_cfg.can_grasp_dir).expanduser()
        run_sh = can_dir / "run.sh"
        if not run_sh.is_file():
            return {"ok": False, "error": f"run.sh not found at {run_sh}"}

        with tempfile.NamedTemporaryFile(prefix="dropoff_plan_", suffix=".json", mode="w", delete=False) as tf:
            json.dump({"arm": arm, "waypoints": list(waypoints)}, tf, indent=2)
            plan_path = Path(tf.name)

        try:
            cmd = [
                "bash",
                str(run_sh),
                "scripts/exec_waypoints.py",
                "--arm", arm,
                "--plan", str(plan_path),
            ]
            if dry_run:
                cmd.append("--dry-run")
            if keep_torque:
                cmd.append("--keep-torque")

            self._node.get_logger().info(f"Launching drop-off executor: {' '.join(cmd)}")
            proc = subprocess.run(cmd, cwd=str(can_dir))
            return {
                "ok": proc.returncode == 0,
                "returncode": proc.returncode,
                "arm": arm,
                "dry_run": dry_run,
                "num_waypoints": len(waypoints),
            }
        finally:
            plan_path.unlink(missing_ok=True)


def _default_config_path() -> str:
    try:
        return os.path.join(get_package_share_directory("household_perception"), "config", "table_demo.yaml")
    except Exception:
        return str(Path(__file__).resolve().parents[1] / "config" / "table_demo.yaml")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Phase 4: scan trash_bin/sink rim -> optional strafe -> 7-DOF IK drop/place."
    )
    ap.add_argument("--config", default=_default_config_path(), help="Path to table_demo.yaml")
    ap.add_argument("--arm", choices=["left", "right"], default="right")
    ap.add_argument("--object", dest="object_class", choices=["can", "cup", "bowl"], default="can")
    ap.add_argument("--receptacle", choices=["trash_bin", "sink"], default=None)
    ap.add_argument(
        "--mode",
        choices=["auto", "trajectory", "ik"],
        default=None,
        help="Drop-off mode override (default from table_demo.yaml: trajectory)",
    )
    ap.add_argument("--trajectory", default=None, help="Explicit saved trajectory name (e.g. sink_right, bin_left)")
    ap.add_argument(
        "--target-xyz",
        nargs=3,
        type=float,
        metavar=("X", "Y", "Z"),
        default=None,
        help="Manual base_footprint rim XYZ override (metres); skips D435+YOLO scan",
    )
    ap.add_argument("--scan-only", action="store_true", help="Scan & print IK drop-off plan without motion")
    ap.add_argument("--dry-run", action="store_true", help="Scan/plan + validate waypoints via exec_waypoints --dry-run")
    ap.add_argument("--no-strafe", action="store_true", help="Skip lateral swerve strafe before moving arm")
    ap.add_argument("--use-existing-yolo", action="store_true", help="Subscribe to already-running YOLO node")
    ap.add_argument("--conf", type=float, default=None, help="Optional YOLO confidence threshold override")
    ap.add_argument("--frames", type=int, default=8, help="YOLO frames to aggregate (default: 8)")
    args, ros_args = ap.parse_known_args(argv)

    receptacle = args.receptacle or receptacle_for_object(args.object_class)
    dropoff_cfg = DropoffConfig.from_yaml(args.config)
    kin_cfg = ArmKinematicsConfig.from_yaml(args.config)
    act_cfg = ActRunnerConfig.from_yaml(args.config)

    rclpy.init(args=ros_args)
    node = Node("dropoff_bridge")
    bridge = DropoffBridge(node, dropoff_cfg, kin_cfg, act_cfg)

    try:
        mode = args.mode or ("ik" if (args.target_xyz is not None or args.scan_only) else dropoff_cfg.mode)
        if args.trajectory is not None:
            mode = "trajectory"
        if mode == "auto":
            _, traj_file = bridge.resolve_saved_trajectory(args.arm, receptacle, args.trajectory)
            mode = "trajectory" if traj_file is not None else "ik"

        if mode == "trajectory":
            exec_res = bridge.execute_saved_trajectory(
                arm=args.arm,
                receptacle_class=receptacle,
                trajectory_name=args.trajectory,
                dry_run=args.dry_run,
            )
            print(json.dumps(exec_res, indent=2))
            return 0 if exec_res.get("ok") else 1

        if args.target_xyz is not None:
            tx, ty, tz = (float(args.target_xyz[0]), float(args.target_xyz[1]), float(args.target_xyz[2]))
            est = ReceptacleEstimate(
                class_name=receptacle,
                raw_rim_xyz_bf=(tx, ty, tz),
                drop_xyz_bf=(tx, ty, tz),
                score=1.0,
                votes=1,
                used_rim_depth=True,
            )
            n_frames = 0
        else:
            raw_cfg = yaml.safe_load(Path(args.config).expanduser().read_text(encoding="utf-8")) if Path(args.config).expanduser().is_file() else {}
            yolo_model = ((raw_cfg or {}).get("mission") or {}).get("yolo_model")
            est, n_frames = bridge.scan_receptacle(
                receptacle,
                min_frames=args.frames,
                manage_perception=not args.use_existing_yolo,
                conf_threshold=args.conf,
                model_path=yolo_model,
            )

        if est is None:
            summary = {
                "ok": False,
                "reason": f"no_{receptacle}_detected",
                "frames_collected": n_frames,
                "arm": args.arm,
                "object": args.object_class,
                "receptacle": receptacle,
            }
            print(json.dumps(summary, indent=2))
            return 2

        align, waypoints, ik_info = bridge.plan_dropoff(
            arm=args.arm, object_class=args.object_class, estimate=est
        )
        summary: dict[str, Any] = {
            "ok": bool(align.ok and ik_info.get("ok")),
            "frames_collected": n_frames,
            "arm": args.arm,
            "object": args.object_class,
            "receptacle": receptacle,
            "raw_rim_xyz_bf": [round(v, 4) for v in est.raw_rim_xyz_bf],
            "drop_xyz_bf": [round(v, 4) for v in est.drop_xyz_bf],
            "score": round(est.score, 3),
            "votes": est.votes,
            "used_rim_depth": est.used_rim_depth,
            "strafe_dy_m": round(align.strafe_dy_m, 4),
            "target_after_strafe_xyz_bf": [round(v, 4) for v in align.target_after_strafe_xyz_bf],
            "approach_dx_needed_m": align.approach_dx_needed_m,
            "ik": ik_info,
        }
        if not summary["ok"]:
            summary["reason"] = align.reason or ik_info.get("reason", "ik_failed")
            print(json.dumps(summary, indent=2))
            return 1

        if args.scan_only:
            summary["waypoints"] = [
                {
                    "name": w["name"],
                    "speed_mode": w["speed_mode"],
                    "keep_vertical": w["keep_vertical"],
                    "pose": {k.removesuffix(".pos"): round(float(v), 1) for k, v in w["pose"].items()},
                }
                for w in waypoints
            ]
            print(json.dumps(summary, indent=2))
            return 0

        if not args.dry_run and not args.no_strafe and abs(align.strafe_dy_m) > 1e-4:
            from household_navigation.fine_align_node import FineAlignRunner

            node.get_logger().info(f"Strafing laterally by dy={align.strafe_dy_m:+.3f} m before drop-off...")
            runner = FineAlignRunner(node)
            st_ok, st_msg = runner.strafe(dy_m=align.strafe_dy_m)
            summary["strafe_result"] = {"ok": st_ok, "message": st_msg}
            if not st_ok:
                summary["ok"] = False
                summary["reason"] = f"strafe_failed: {st_msg}"
                print(json.dumps(summary, indent=2))
                return 1

        exec_res = bridge.execute_waypoints(arm=args.arm, waypoints=waypoints, dry_run=args.dry_run)
        summary["exec_result"] = exec_res
        summary["ok"] = bool(exec_res.get("ok"))
        print(json.dumps(summary, indent=2))
        return 0 if summary["ok"] else 1
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())

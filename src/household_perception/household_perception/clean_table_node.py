"""Phase 5 autonomous `clean_kitchen_table` mission orchestrator.

Ties together Phases 1-4:
  - Stage 1 Nav2 + Stage 2 swerve fine-dock (`kitchen_table`, `trash_bin`, `sink`, `home`)
  - On-demand TensorRT YOLO11m-seg + D435 depth scan (clean D435/GPU handoff before ACT)
  - Occlusion-aware object & arm selector + optional `/scan`-guarded lateral table strafe
  - Per-policy ACT+FSM `--one-shot` grasping (keeping holding torque ON in upright carry pose)
  - Single- or two-hand carry routing (`can` -> `trash_bin`, `cup`/`bowl` -> `sink`)
  - Hand-recorded drop-off trajectories (`bin_right`/`bin_left`/`sink_right`/`sink_left`)
    or optional YOLO+depth+7-DOF IK drop-off (`--dropoff-mode ik`)
  - Multi-frame empty-table confirmation, failed-grasp blacklisting, `/base/estop` guard,
    and clean return to `home`.

CLI examples:
    ros2 run household_perception clean_kitchen_table --dry-run
    ros2 run household_perception clean_kitchen_table --single-hand --max-objects 1
    ros2 run household_perception clean_kitchen_table --single-hand
    ros2 run household_perception clean_kitchen_table
    ros2 run household_perception clean_kitchen_table --listen
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from std_msgs.msg import Bool, String
import yaml

from household_navigation import locations
from household_navigation.fine_align import FineDockConfig
from household_navigation.fine_align_node import FineAlignRunner
from household_perception.clean_table_mission import (
    MissionConfig,
    matches_mission_command,
    plan_delivery_stops,
    should_grab_second_object,
    verify_target_removed,
)
from household_perception.dropoff_bridge import DropoffBridge
from household_perception.dropoff_planner import DropoffConfig
from household_perception.grasp_bridge import ActRunnerConfig, GraspBridge
from household_perception.so101_kinematics import ArmKinematicsConfig
from household_perception.table_planner import TablePlannerConfig, is_on_arm_side, select_next_target


def _default_config_path() -> str:
    try:
        return os.path.join(get_package_share_directory("household_perception"), "config", "table_demo.yaml")
    except Exception:
        return str(Path(__file__).resolve().parents[1] / "config" / "table_demo.yaml")


class ArmWorkerClient:
    """Manages a persistent `arm_worker.py` subprocess so LeRobot is imported only ONCE per mission."""

    def __init__(self, can_grasp_dir: str | Path, logger) -> None:
        self._can_dir = Path(can_grasp_dir).expanduser()
        self._logger = logger
        self._proc: subprocess.Popen | None = None
        self._ready = False

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        run_sh = self._can_dir / "run.sh"
        worker_py = self._can_dir / "scripts" / "arm_worker.py"
        if not run_sh.is_file() or not worker_py.is_file():
            self._logger.warn(f"arm_worker.py unavailable at {worker_py}; falling back to per-call subprocesses.")
            return
        self._proc = subprocess.Popen(
            ["bash", str(run_sh), "scripts/arm_worker.py"],
            cwd=str(self._can_dir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._ready = False
        self._logger.info("Pre-warming persistent arm_worker in background...")

    def _ensure_ready(self) -> bool:
        if self._proc is None or self._proc.poll() is not None:
            self.start()
        if self._proc is None or self._proc.stdout is None:
            return False
        if self._ready:
            return True
        line = self._proc.stdout.readline()
        if not line:
            return False
        try:
            msg = json.loads(line)
            self._ready = bool(msg.get("ready"))
        except json.JSONDecodeError:
            self._ready = False
        if self._ready:
            self._logger.info("arm_worker ready (0 ms startup for all arm poses & drop trajectories).")
        return self._ready

    def call(self, req: dict[str, Any]) -> dict[str, Any] | None:
        if not self._ensure_ready():
            return None
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        try:
            self._proc.stdin.write(json.dumps(req) + "\n")
            self._proc.stdin.flush()
            resp_line = self._proc.stdout.readline()
            if not resp_line:
                self._ready = False
                return None
            return json.loads(resp_line)
        except Exception as exc:  # noqa: BLE001
            self._logger.warn(f"arm_worker call failed ({exc}); restarting worker.")
            self.close()
            return None

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.poll() is None and self._proc.stdin is not None:
                self._proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self._proc.stdin.flush()
            self._proc.wait(timeout=3.0)
        except Exception:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2.0)
            except Exception:
                pass
        self._proc = None
        self._ready = False


class CleanTableOrchestrator(Node):
    def __init__(
        self,
        *,
        mission_cfg: MissionConfig,
        planner_cfg: TablePlannerConfig,
        act_cfg: ActRunnerConfig,
        dropoff_cfg: DropoffConfig,
        kin_cfg: ArmKinematicsConfig,
        conf_threshold: float | None = None,
    ) -> None:
        super().__init__("clean_kitchen_table")
        self.mission_cfg = mission_cfg
        self.planner_cfg = planner_cfg
        self.act_cfg = act_cfg
        self.dropoff_cfg = dropoff_cfg
        self.conf_threshold = conf_threshold

        self._nav_client = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self._align = FineAlignRunner(self)
        self._grasp = GraspBridge(self, planner_cfg, act_cfg)
        self._dropoff = DropoffBridge(self, dropoff_cfg, kin_cfg, act_cfg)
        self._arm_worker = ArmWorkerClient(act_cfg.can_grasp_dir, self.get_logger())

        self._estop_active = False
        self._pending_cmd: str | None = None
        self.create_subscription(Bool, "/base/estop", self._on_estop, 10)
        self.create_subscription(String, "/mission/command", self._on_command, 10)
        self._status_pub = self.create_publisher(String, "/mission/status", 10)

    def _on_estop(self, msg: Bool) -> None:
        self._estop_active = bool(msg.data)

    def _on_command(self, msg: String) -> None:
        if matches_mission_command(msg.data):
            self._pending_cmd = msg.data

    def _emit_status(self, state: str, **extra: Any) -> None:
        payload = {"mission": "clean_kitchen_table", "state": state, "ts": round(time.time(), 2), **extra}
        self._status_pub.publish(String(data=json.dumps(payload)))
        self.get_logger().info(f"[MISSION:{state}] {json.dumps(extra) if extra else ''}".strip())

    def _check_estop(self) -> bool:
        rclpy.spin_once(self, timeout_sec=0.02)
        return self._estop_active

    def preflight(self, locs: dict[str, locations.Location], dropoff_mode: str) -> list[str]:
        """Verify all POIs, ACT checkpoints, and drop-off trajectories exist before moving."""
        errors: list[str] = []
        lookup = locations.lookup_table(locs)
        required_pois = {
            self.mission_cfg.home_poi,
            self.mission_cfg.table_poi,
            *self.mission_cfg.drop_pois.values(),
        }
        for name in sorted(required_pois):
            if locations.key(name) not in lookup:
                errors.append(f"POI {name!r} missing in {self.mission_cfg.locations_file}")

        for (arm, obj), model_path in sorted(self.planner_cfg.arm_policies.items()):
            mp = Path(model_path).expanduser()
            if not mp.exists():
                errors.append(f"ACT checkpoint for ({arm}, {obj}) not found: {mp}")

        if dropoff_mode == "trajectory":
            for (rec, arm), tname in sorted(self.dropoff_cfg.trajectories.items()):
                _, tpath = self._dropoff.resolve_saved_trajectory(arm, rec, tname)
                if tpath is None:
                    errors.append(f"Drop-off trajectory {tname!r} for ({rec}, {arm}) not found")
        return errors

    def _navigate_to_poi(self, locs: dict[str, locations.Location], poi_name: str) -> bool:
        if self._check_estop():
            self.get_logger().error("E-stop active; refusing navigation.")
            return False
        lookup = locations.lookup_table(locs)
        key = lookup.get(locations.key(poi_name))
        if key is None:
            self.get_logger().error(f"Unknown POI {poi_name!r}")
            return False
        loc = locs[key]
        self._emit_status("NAVIGATING", poi=loc.name, x=round(loc.x, 3), y=round(loc.y, 3), yaw_deg=round(math.degrees(loc.yaw), 1))

        if not self._nav_client.wait_for_server(timeout_sec=10.0):
            self.get_logger().error("Nav2 /navigate_to_pose server unavailable.")
            return False

        goal = NavigateToPose.Goal()
        pose = PoseStamped()
        pose.header.frame_id = loc.frame
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x = float(loc.x)
        pose.pose.position.y = float(loc.y)
        pose.pose.orientation.z = math.sin(loc.yaw / 2.0)
        pose.pose.orientation.w = math.cos(loc.yaw / 2.0)
        goal.pose = pose

        send_fut = self._nav_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send_fut, timeout_sec=10.0)
        handle = send_fut.result()
        if handle is None or not handle.accepted:
            self.get_logger().error(f"Nav2 rejected goal {loc.name!r}.")
            return False

        res_fut = handle.get_result_async()
        t0 = time.monotonic()
        while rclpy.ok() and not res_fut.done():
            rclpy.spin_once(self, timeout_sec=0.15)
            if self._estop_active:
                self.get_logger().error("E-stop triggered during Nav2; canceling goal.")
                handle.cancel_goal_async()
                return False
            if self.mission_cfg.nav_timeout_s > 0 and (time.monotonic() - t0) > self.mission_cfg.nav_timeout_s:
                self.get_logger().error(f"Nav2 timed out after {self.mission_cfg.nav_timeout_s:.0f}s.")
                handle.cancel_goal_async()
                return False

        res = res_fut.result()
        if res is None or res.status != GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().error(f"Nav2 failed for {loc.name!r} (status={getattr(res, 'status', None)}).")
            return False

        if loc.needs_fine_dock:
            cfg = FineDockConfig(
                xy_tol=loc.xy_tol if loc.xy_tol is not None else 0.05,
                yaw_tol_deg=loc.yaw_tol_deg if loc.yaw_tol_deg is not None else 3.0,
                min_clearance_m=self.mission_cfg.fine_dock_clearance_m,
            )
            self._emit_status("FINE_DOCKING", poi=loc.name, xy_tol=cfg.xy_tol, yaw_tol_deg=cfg.yaw_tol_deg)
            time.sleep(0.15)
            dock_ok, dock_msg = self._align.dock_to_pose(loc.x, loc.y, loc.yaw, cfg)
            self.get_logger().info(f"[FineDock] {loc.name}: {'OK' if dock_ok else 'FAIL'} — {dock_msg}")
            if not dock_ok:
                return False

        return True

    def _arm_has_pose(self, arm: str, pose_name: str) -> bool:
        cfg_path = Path(self.act_cfg.can_grasp_dir).expanduser() / "config" / f"arm_{arm}.yaml"
        if not cfg_path.is_file():
            return False
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        return pose_name in (raw.get("poses") or {})

    def _move_arms_to_pose(self, arms: list[str], pose_name: str, *, keep_torque: bool) -> list[str]:
        if not arms:
            return []
        resp = self._arm_worker.call(
            {"cmd": "move_pose", "arms": arms, "pose": pose_name, "keep_torque": keep_torque}
        )
        if resp is not None:
            ok_arms = [str(r["arm"]) for r in (resp.get("results") or []) if r.get("ok")]
            self.get_logger().info(
                f"[ArmWorker] move_pose {pose_name} arms={arms} -> ok={ok_arms} ({resp.get('elapsed_s')}s)"
            )
            return ok_arms
        # Fallback to standalone subprocess if worker unavailable
        can_dir = Path(self.act_cfg.can_grasp_dir).expanduser()
        run_sh = can_dir / "run.sh"
        if not run_sh.is_file():
            return []
        arg_arm = "both" if len(arms) == 2 else arms[0]
        cmd = ["bash", str(run_sh), "scripts/spread_arms.py", "--arm", arg_arm, "--pose", pose_name]
        if keep_torque:
            cmd.append("--keep-torque")
        proc = subprocess.run(cmd, cwd=str(can_dir))
        return list(arms) if proc.returncode == 0 else []

    def _spread_free_arms_for_scan(self, held: dict[str, str], spread_arms: set[str]) -> None:
        todo = [
            arm
            for arm in ("right", "left")
            if arm not in held and arm not in spread_arms and self._arm_has_pose(arm, "SCAN_WIDE")
        ]
        if not todo:
            return
        self._emit_status("SPREADING_ARMS", arms=todo, pose="SCAN_WIDE")
        moved = self._move_arms_to_pose(todo, "SCAN_WIDE", keep_torque=True)
        spread_arms.update(moved)

    def _fold_spread_arms_home(self, held: dict[str, str], spread_arms: set[str]) -> None:
        todo = [arm for arm in ("right", "left") if arm in spread_arms and arm not in held]
        for arm in list(spread_arms):
            if arm in held:
                spread_arms.discard(arm)
        if not todo:
            return
        self._emit_status("FOLDING_ARMS", arms=todo, pose="HOME")
        self._move_arms_to_pose(todo, "HOME", keep_torque=False)
        for arm in todo:
            spread_arms.discard(arm)

    def _park_empty_arm(self, arm: str) -> None:
        resp = self._arm_worker.call({"cmd": "park", "arm": arm, "open": True})
        if resp is not None and resp.get("ok"):
            self.get_logger().info(f"[ArmWorker] Parked empty {arm} arm ({resp.get('elapsed_s')}s)")
            return
        can_dir = Path(self.act_cfg.can_grasp_dir).expanduser()
        run_sh = can_dir / "run.sh"
        if not run_sh.is_file():
            return
        cmd = ["bash", str(run_sh), "scripts/park_arm.py", "--arm", arm, "--open"]
        self.get_logger().info(f"Parking empty {arm} arm after failed pick verification: {' '.join(cmd)}")
        subprocess.run(cmd, cwd=str(can_dir))

    def _backup_from_table(self) -> None:
        dist = abs(float(self.mission_cfg.table_backup_m))
        if dist <= 1e-4 or self._check_estop():
            return
        self._emit_status("BACKING_UP", dx_m=round(-dist, 3))
        ok, msg = self._align.strafe(dy_m=0.0, dx_m=-dist)
        if ok:
            self.get_logger().info(f"[BackUp] OK — backed up {dist*100:.0f} cm from table ({msg})")
        else:
            self.get_logger().warn(f"[BackUp] stopped ({msg}); continuing to navigation.")

    def _deliver_held(
        self,
        *,
        locs: dict[str, locations.Location],
        held: dict[str, str],
        dropoff_mode: str,
        cleaned_items: list[dict[str, Any]],
    ) -> tuple[bool, str]:
        stops = plan_delivery_stops(held, self.mission_cfg.drop_pois)
        for stop in stops:
            if self._check_estop():
                return False, "estop_active"
            if not self._navigate_to_poi(locs, stop.poi_name):
                return False, f"nav_failed:{stop.poi_name}"
            for arm, obj_class in stop.drops:
                if self._check_estop():
                    return False, "estop_active"
                self._emit_status("DROPPING", poi=stop.poi_name, arm=arm, object=obj_class, mode=dropoff_mode)
                eff_mode = dropoff_mode
                if eff_mode == "auto":
                    _, tpath = self._dropoff.resolve_saved_trajectory(arm, stop.receptacle_class)
                    eff_mode = "trajectory" if tpath is not None else "ik"

                if eff_mode == "trajectory":
                    tname, _ = self._dropoff.resolve_saved_trajectory(arm, stop.receptacle_class)
                    res = (
                        self._arm_worker.call({"cmd": "exec_trajectory", "arm": arm, "name": tname, "dry_run": False})
                        if tname
                        else None
                    )
                    if res is None:
                        res = self._dropoff.execute_saved_trajectory(
                            arm=arm,
                            receptacle_class=stop.receptacle_class,
                            dry_run=False,
                        )
                    else:
                        self.get_logger().info(
                            f"[ArmWorker] Drop trajectory {tname} ({arm}) -> ok={res.get('ok')} ({res.get('elapsed_s')}s)"
                        )
                else:
                    est, _ = self._dropoff.scan_receptacle(
                        stop.receptacle_class,
                        min_frames=self.mission_cfg.scan_frames,
                        manage_perception=True,
                        conf_threshold=self.conf_threshold,
                        model_path=self.mission_cfg.yolo_model,
                    )
                    if est is None:
                        return False, f"receptacle_not_detected:{stop.receptacle_class}"
                    align, waypoints, ik_info = self._dropoff.plan_dropoff(
                        arm=arm, object_class=obj_class, estimate=est
                    )
                    if not (align.ok and ik_info.get("ok")):
                        return False, f"dropoff_plan_failed:{align.reason or ik_info.get('reason')}"
                    if self.mission_cfg.strafe_enabled and abs(align.strafe_dy_m) > 1e-4:
                        st_ok, st_msg = self._align.strafe(dy_m=align.strafe_dy_m)
                        if not st_ok:
                            return False, f"dropoff_strafe_failed:{st_msg}"
                    res = self._arm_worker.call({"cmd": "exec_waypoints", "arm": arm, "waypoints": waypoints, "dry_run": False})
                    if res is None:
                        res = self._dropoff.execute_waypoints(arm=arm, waypoints=waypoints, dry_run=False)

                if not res.get("ok"):
                    return False, f"dropoff_exec_failed:{arm}:{obj_class}"
                held.pop(arm, None)
                cleaned_items.append({"arm": arm, "object": obj_class, "poi": stop.poi_name, "mode": eff_mode})
        return True, "delivered"

    def run_mission(
        self,
        *,
        dropoff_mode: str,
        return_home: bool = True,
        skip_initial_nav: bool = False,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        t_start = time.monotonic()
        locs = locations.load(self.mission_cfg.locations_file)
        errs = self.preflight(locs, dropoff_mode)
        if errs:
            return {
                "ok": False,
                "stop_reason": "preflight_failed",
                "errors": errs,
                "duration_s": round(time.monotonic() - t_start, 2),
            }

        if dry_run:
            self._arm_worker.start()
            try:
                traj_checks: dict[str, Any] = {}
                for (rec, arm), tname in sorted(self.dropoff_cfg.trajectories.items()):
                    resp = self._arm_worker.call(
                        {"cmd": "exec_trajectory", "arm": arm, "name": tname, "dry_run": True}
                    )
                    if resp is None:
                        resp = self._dropoff.execute_saved_trajectory(
                            arm=arm, receptacle_class=rec, trajectory_name=tname, dry_run=True
                        )
                    traj_checks[f"{rec}:{arm}"] = resp
                all_ok = all(v.get("ok") for v in traj_checks.values())
                return {
                    "ok": all_ok,
                    "dry_run": True,
                    "stop_reason": "dry_run_ok" if all_ok else "dry_run_failed",
                    "pois_verified": sorted(
                        {self.mission_cfg.home_poi, self.mission_cfg.table_poi, *self.mission_cfg.drop_pois.values()}
                    ),
                    "policies_verified": {f"{a}:{o}": p for (a, o), p in sorted(self.planner_cfg.arm_policies.items())},
                    "trajectory_dry_runs": traj_checks,
                    "two_hand_carry": self.mission_cfg.two_hand_carry,
                    "max_objects": self.mission_cfg.max_objects,
                    "dropoff_mode": dropoff_mode,
                    "search_strafe_max_steps": self.mission_cfg.search_strafe_max_steps,
                    "search_strafe_step_m": self.mission_cfg.search_strafe_step_m,
                    "table_backup_m": self.mission_cfg.table_backup_m,
                    "act_save_log": self.act_cfg.save_log,
                    "duration_s": round(time.monotonic() - t_start, 2),
                }
            finally:
                self._arm_worker.close()

        # Pre-warm persistent arm_worker in the background while Nav2 drives to the table!
        self._arm_worker.start()
        held: dict[str, str] = {}
        spread_arms: set[str] = set()
        blacklist_xy: list[tuple[float, float]] = []
        cleaned_items: list[dict[str, Any]] = []
        trips = 0
        empty_scans = 0
        search_strafes_done = 0
        consecutive_failures = 0
        at_table = skip_initial_nav
        cached_scan: tuple[list[Any], tuple[int, int], int] | None = None
        stop_reason = "completed"

        self._emit_status(
            "STARTED",
            max_objects=self.mission_cfg.max_objects,
            two_hand_carry=self.mission_cfg.two_hand_carry,
            verify_pick=self.mission_cfg.verify_pick_after_grasp,
            search_strafes=self.mission_cfg.search_strafe_max_steps,
            table_backup_m=self.mission_cfg.table_backup_m,
        )

        try:
          while rclpy.ok() and len(cleaned_items) < self.mission_cfg.max_objects:
            if self._check_estop():
                stop_reason = "estop_active"
                break

            if not at_table:
                cached_scan = None
                search_strafes_done = 0
                if not self._navigate_to_poi(locs, self.mission_cfg.table_poi):
                    stop_reason = f"nav_failed:{self.mission_cfg.table_poi}"
                    break
                at_table = True

            if cached_scan is not None:
                objects, image_size, n_frames = cached_scan
                cached_scan = None
            else:
                self._spread_free_arms_for_scan(held, spread_arms)
                self._emit_status("SCANNING_TABLE", held=dict(held), cleaned=len(cleaned_items))
                objects, image_size, n_frames = self._grasp.scan_objects(
                    min_frames=self.mission_cfg.scan_frames,
                    manage_perception=True,
                    conf_threshold=self.conf_threshold,
                    model_path=self.mission_cfg.yolo_model,
                )
            plan = select_next_target(
                objects,
                image_width=image_size[0],
                held_arms=held,
                blacklist_xy=blacklist_xy,
                cfg=self.planner_cfg,
            )
            if plan:
                ppos = (
                    f"xyz=({plan.target.position_base_m[0]:+.2f},{plan.target.position_base_m[1]:+.2f},{plan.target.position_base_m[2]:+.2f})m"
                    if plan.target.position_base_m is not None
                    else f"no-depth cx={plan.target.center_px[0]:.0f}"
                )
                sel_desc = f"{plan.target.class_name} ({plan.arm}, {ppos}, dy={plan.strafe_dy_m:+.3f}m)"
            else:
                sel_desc = "None"
            objs_desc = ",".join(f"{o.class_name}:{o.score:.2f}" for o in objects)
            self.get_logger().info(
                f"[Scan] frames={n_frames}, objects={len(objects)} [{objs_desc}], selected={sel_desc}"
            )

            if plan is None:
                if held:
                    # We already hold 1 object in 2-hand mode and nothing else is graspable by the free arm -> deliver!
                    self._fold_spread_arms_home(held, spread_arms)
                    if at_table:
                        self._backup_from_table()
                        at_table = False
                    trips += 1
                    ok_del, del_reason = self._deliver_held(
                        locs=locs, held=held, dropoff_mode=dropoff_mode, cleaned_items=cleaned_items
                    )
                    if not ok_del:
                        stop_reason = del_reason
                        break
                    continue

                # No objects detected here, and we haven't hit max_objects -> search further left along table!
                if (
                    len(cleaned_items) < self.mission_cfg.max_objects
                    and self.mission_cfg.strafe_enabled
                    and search_strafes_done < self.mission_cfg.search_strafe_max_steps
                ):
                    search_strafes_done += 1
                    step_m = abs(float(self.mission_cfg.search_strafe_step_m))
                    self._emit_status(
                        "SEARCH_STRAFE",
                        step=search_strafes_done,
                        max_steps=self.mission_cfg.search_strafe_max_steps,
                        dy_m=round(step_m, 3),
                    )
                    st_ok, st_msg = self._align.strafe(dy_m=step_m)
                    if st_ok:
                        self.get_logger().info(
                            f"[SearchStrafe {search_strafes_done}/{self.mission_cfg.search_strafe_max_steps}] "
                            f"shifted +{step_m:.2f} m left — {st_msg}"
                        )
                        continue
                    self.get_logger().warn(
                        f"[SearchStrafe {search_strafes_done}/{self.mission_cfg.search_strafe_max_steps}] "
                        f"stopped ({st_msg}); ending table search."
                    )
                    self._fold_spread_arms_home(held, spread_arms)
                    stop_reason = "table_clean" if not blacklist_xy else "no_remaining_graspable_objects"
                    break

                empty_scans += 1
                if (
                    self.mission_cfg.search_strafe_max_steps == 0
                    and empty_scans < self.mission_cfg.empty_confirm_scans
                    and not blacklist_xy
                ):
                    self.get_logger().info(
                        f"Table looks empty ({empty_scans}/{self.mission_cfg.empty_confirm_scans}); rescanning to confirm..."
                    )
                    continue
                self._fold_spread_arms_home(held, spread_arms)
                stop_reason = "table_clean" if not blacklist_xy else "no_remaining_graspable_objects"
                break

            empty_scans = 0
            search_strafes_done = 0
            actual_strafe_dy = 0.0
            strafe_side_abort = False
            if self.mission_cfg.strafe_enabled and abs(plan.strafe_dy_m) > 1e-4:
                self._emit_status("STRAFING", dy_m=round(plan.strafe_dy_m, 3), arm=plan.arm, object=plan.target.class_name)
                st_ok, st_msg = self._align.strafe(dy_m=plan.strafe_dy_m)
                if st_ok:
                    actual_strafe_dy = float(plan.strafe_dy_m)
                    self.get_logger().info(f"[Strafe] OK — {st_msg}")
                else:
                    y_obj = plan.target.position_base_m[1] if plan.target.position_base_m is not None else None
                    if y_obj is not None and not is_on_arm_side(y_obj, plan.arm, self.planner_cfg.min_arm_side_y_m):
                        self.get_logger().warn(
                            f"Table strafe failed ({st_msg}) and {plan.target.class_name} (y={y_obj:+.2f}m) "
                            f"is not on {plan.arm} arm side (>= {self.planner_cfg.min_arm_side_y_m:.2f}m); skipping grasp."
                        )
                        strafe_side_abort = True
                    else:
                        self.get_logger().warn(f"Table strafe failed ({st_msg}); attempting grasp anyway.")

            if strafe_side_abort:
                grasp_confirmed = False
                post_objects = None
                post_image_size = image_size
                post_frames = 0
            else:
                self._emit_status("GRASPING", arm=plan.arm, object=plan.target.class_name, carry_pose=plan.carry_pose)
                spread_arms.discard(plan.arm)
                grasp_res = self._grasp.run_act_grasp(plan, dry_run=False)
                grasp_confirmed = bool(grasp_res.get("grasped"))
                post_objects = None
                post_image_size = image_size
                post_frames = 0

            if grasp_confirmed and self.mission_cfg.verify_pick_after_grasp:
                self._emit_status(
                    "VERIFYING_PICK",
                    arm=plan.arm,
                    object=plan.target.class_name,
                    frames=self.mission_cfg.verify_pick_frames,
                )
                post_objects, post_image_size, post_frames = self._grasp.scan_objects(
                    min_frames=self.mission_cfg.verify_pick_frames,
                    manage_perception=True,
                    conf_threshold=self.conf_threshold,
                    model_path=self.mission_cfg.yolo_model,
                )
                expected_xyz: tuple[float, float, float] | None = None
                if plan.target.position_base_m is not None:
                    tx, ty, tz = plan.target.position_base_m
                    expected_xyz = (tx, ty - actual_strafe_dy, tz)
                removed_ok, verify_msg = verify_target_removed(
                    post_objects,
                    expected_xyz_bf=expected_xyz,
                    target_class=plan.target.class_name,
                    radius_xy_m=self.mission_cfg.verify_pick_radius_xy_m,
                    radius_z_m=self.mission_cfg.verify_pick_radius_z_m,
                )
                if removed_ok:
                    self._emit_status("VERIFY_PICK_OK", arm=plan.arm, object=plan.target.class_name, detail=verify_msg)
                else:
                    self._emit_status("VERIFY_PICK_FAILED", arm=plan.arm, object=plan.target.class_name, detail=verify_msg)
                    self.get_logger().warn(f"[VerifyPick] FALSE GRASP detected: {verify_msg}")
                    self._park_empty_arm(plan.arm)
                    grasp_confirmed = False

            if grasp_confirmed:
                held[plan.arm] = plan.target.class_name
                consecutive_failures = 0
                self._emit_status("HELD", held=dict(held))

                next_scan_objs = post_objects if post_objects is not None else objects
                next_picked = None if post_objects is not None else plan.target
                if should_grab_second_object(
                    last_scan_objects=next_scan_objs,
                    held=held,
                    objects_cleaned=len(cleaned_items),
                    blacklist_xy=blacklist_xy,
                    planner_cfg=self.planner_cfg,
                    mission_cfg=self.mission_cfg,
                    picked_target=next_picked,
                    image_width=post_image_size[0],
                ):
                    self.get_logger().info("2-hand carry: staying at table to grasp 2nd object with free arm.")
                    if post_objects is not None:
                        cached_scan = (post_objects, post_image_size, post_frames)
                    continue

                self._fold_spread_arms_home(held, spread_arms)
                if at_table:
                    self._backup_from_table()
                    at_table = False
                trips += 1
                ok_del, del_reason = self._deliver_held(
                    locs=locs, held=held, dropoff_mode=dropoff_mode, cleaned_items=cleaned_items
                )
                if not ok_del:
                    stop_reason = del_reason
                    break
            else:
                consecutive_failures += 1
                self.get_logger().warn(
                    f"Grasp failed for {plan.target.class_name} on {plan.arm} "
                    f"(consecutive_failures={consecutive_failures}/{self.mission_cfg.max_consecutive_failures})."
                )
                if plan.target.position_base_m is not None:
                    blacklist_xy.append((plan.target.position_base_m[0], plan.target.position_base_m[1]))
                if held:
                    # Always deliver what's already held rather than leaving an object in the gripper!
                    self._fold_spread_arms_home(held, spread_arms)
                    if at_table:
                        self._backup_from_table()
                        at_table = False
                    trips += 1
                    ok_del, del_reason = self._deliver_held(
                        locs=locs, held=held, dropoff_mode=dropoff_mode, cleaned_items=cleaned_items
                    )
                    if not ok_del:
                        stop_reason = del_reason
                        break
                if consecutive_failures >= self.mission_cfg.max_consecutive_failures:
                    self._fold_spread_arms_home(held, spread_arms)
                    stop_reason = "max_consecutive_failures"
                    break

          if len(cleaned_items) >= self.mission_cfg.max_objects:
              stop_reason = "max_objects_reached"

          self._fold_spread_arms_home(held, spread_arms)
        finally:
          self._arm_worker.close()

        returned_home = False
        if return_home and not self._estop_active and not held:
            if at_table:
                self._backup_from_table()
                at_table = False
            self._emit_status("RETURNING_HOME", poi=self.mission_cfg.home_poi)
            returned_home = self._navigate_to_poi(locs, self.mission_cfg.home_poi)

        ok = stop_reason in ("table_clean", "max_objects_reached", "no_remaining_graspable_objects") and (
            returned_home or not return_home
        )
        summary = {
            "ok": ok,
            "stop_reason": stop_reason,
            "objects_cleaned": len(cleaned_items),
            "cleaned_items": cleaned_items,
            "trips": trips,
            "remaining_held": dict(held),
            "blacklisted_count": len(blacklist_xy),
            "returned_home": returned_home,
            "duration_s": round(time.monotonic() - t_start, 2),
        }
        self._emit_status("DONE" if ok else "STOPPED", **summary)
        return summary

    def wait_for_command(self) -> str | None:
        self._pending_cmd = None
        self._emit_status("IDLE_LISTENING", topic="/mission/command")
        while rclpy.ok() and self._pending_cmd is None:
            rclpy.spin_once(self, timeout_sec=0.2)
        return self._pending_cmd


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase 5: full autonomous clean_kitchen_table mission.")
    ap.add_argument("--config", default=_default_config_path(), help="Path to table_demo.yaml")
    ap.add_argument("--locations", default=None, help="Override locations.yaml path")
    ap.add_argument("--max-objects", type=int, default=None, help="Maximum objects to clean in this run")
    ap.add_argument("--single-hand", action="store_true", help="Disable 2-hand carry (deliver 1 object per trip)")
    ap.add_argument("--no-strafe", action="store_true", help="Skip lateral swerve strafe before grasping")
    ap.add_argument("--search-strafes", type=int, default=None, help="Max left-strafe search steps when 0 objects seen (default: 4)")
    ap.add_argument("--search-step-m", type=float, default=None, help="Left-strafe step size in metres per search step (default: 0.18)")
    ap.add_argument("--table-backup-m", type=float, default=None, help="Distance (m) to back up from kitchen_table before navigating away (default: 0.10; 0 disables)")
    ap.add_argument(
        "--verify-pick",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable post-transport visual table re-scan (default from YAML: false; fast 0.45s gripper check always runs)",
    )
    ap.add_argument("--no-return-home", action="store_true", help="Do not navigate back to `home` when done")
    ap.add_argument("--skip-initial-nav", action="store_true", help="Assume robot is already docked at `kitchen_table`")
    ap.add_argument("--dropoff-mode", choices=["trajectory", "ik", "auto"], default=None)
    ap.add_argument("--conf", type=float, default=None, help="Optional YOLO confidence threshold override")
    ap.add_argument("--frames", type=int, default=None, help="YOLO frames per table scan")
    ap.add_argument("--dry-run", action="store_true", help="Validate POIs, ACT models, and trajectories without motion")
    ap.add_argument("--listen", action="store_true", help="Wait for `/mission/command` trigger (e.g. 'clean_kitchen_table')")
    args, ros_args = ap.parse_known_args(argv)

    mission_cfg = MissionConfig.from_yaml(args.config)
    planner_cfg = TablePlannerConfig.from_yaml(args.config)
    act_cfg = ActRunnerConfig.from_yaml(args.config)
    dropoff_cfg = DropoffConfig.from_yaml(args.config)
    kin_cfg = ArmKinematicsConfig.from_yaml(args.config)

    if args.locations:
        mission_cfg.locations_file = args.locations
    if args.max_objects is not None:
        mission_cfg.max_objects = max(1, int(args.max_objects))
    if args.single_hand:
        mission_cfg.two_hand_carry = False
    if args.no_strafe:
        mission_cfg.strafe_enabled = False
    if args.search_strafes is not None:
        mission_cfg.search_strafe_max_steps = max(0, int(args.search_strafes))
    if args.search_step_m is not None:
        mission_cfg.search_strafe_step_m = max(0.05, float(args.search_step_m))
    if args.table_backup_m is not None:
        mission_cfg.table_backup_m = max(0.0, float(args.table_backup_m))
    if args.verify_pick is not None:
        mission_cfg.verify_pick_after_grasp = bool(args.verify_pick)
    if args.frames is not None:
        mission_cfg.scan_frames = max(1, int(args.frames))
    dropoff_mode = args.dropoff_mode or dropoff_cfg.mode

    rclpy.init(args=ros_args)
    node = CleanTableOrchestrator(
        mission_cfg=mission_cfg,
        planner_cfg=planner_cfg,
        act_cfg=act_cfg,
        dropoff_cfg=dropoff_cfg,
        kin_cfg=kin_cfg,
        conf_threshold=args.conf,
    )
    try:
        if args.listen:
            while rclpy.ok():
                cmd = node.wait_for_command()
                if cmd is None:
                    break
                summary = node.run_mission(
                    dropoff_mode=dropoff_mode,
                    return_home=not args.no_return_home,
                    skip_initial_nav=args.skip_initial_nav,
                    dry_run=args.dry_run,
                )
                print(json.dumps(summary, indent=2))
            return 0

        summary = node.run_mission(
            dropoff_mode=dropoff_mode,
            return_home=not args.no_return_home,
            skip_initial_nav=args.skip_initial_nav,
            dry_run=args.dry_run,
        )
        print(json.dumps(summary, indent=2))
        return 0 if summary.get("ok") else 1
    except KeyboardInterrupt:
        return 130
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())

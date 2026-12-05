"""ROS 2 closed-loop swerve fine-dock & safe lateral strafe runner + CLI.

Programmatic API (reused by visit_poi.py and mission orchestrators):
    runner = FineAlignRunner(node)
    ok, msg = runner.dock_to_pose(x, y, yaw, FineDockConfig(xy_tol=0.04, yaw_tol_deg=2.5))
    ok, msg = runner.strafe(dy_m=0.15)  # +0.15 m left, -0.15 m right

CLI examples:
    ros2 run household_navigation fine_align --dock-poi kitchen_table
    ros2 run household_navigation fine_align --dock-poi kitchen_table --xy-tol 0.04 --yaw-tol-deg 2.5
    ros2 run household_navigation fine_align --strafe 0.15
    ros2 run household_navigation fine_align --strafe -0.15 --clearance 0.10
"""
from __future__ import annotations

import argparse
import math
import sys
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener

from household_navigation import locations
from household_navigation.fine_align import (
    FineDockConfig,
    FineDockController,
    FootprintBox,
    StrafeConfig,
    StrafeController,
    check_scan_clearance,
)
from household_navigation.se3 import yaw_of


class FineAlignRunner:
    """Executes closed-loop fine-docking (in map TF) or lateral strafing (in /odom) on /cmd_vel."""

    def __init__(
        self,
        node: Node,
        cmd_topic: str = "/cmd_vel",
        odom_topic: str = "/odom",
        scan_topic: str = "/scan",
        map_frame: str = "map",
        base_frame: str = "base_footprint",
        footprint: FootprintBox | None = None,
    ) -> None:
        self._node = node
        self._map_frame = map_frame
        self._base_frame = base_frame
        self._footprint = footprint or FootprintBox()

        self._pub_cmd = node.create_publisher(Twist, cmd_topic, 10)
        self._tf_buf = Buffer()
        self._tf_lis = TransformListener(self._tf_buf, node)

        self._odom_pose: tuple[float, float, float] | None = None
        self._odom_stamp: float = 0.0
        self._last_scan: LaserScan | None = None
        self._scan_stamp: float = 0.0

        node.create_subscription(Odometry, odom_topic, self._on_odom, 20)
        node.create_subscription(LaserScan, scan_topic, self._on_scan, qos_profile_sensor_data)

    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose
        self._odom_pose = (
            float(p.position.x),
            float(p.position.y),
            yaw_of((p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w)),
        )
        self._odom_stamp = time.monotonic()

    def _on_scan(self, msg: LaserScan) -> None:
        self._last_scan = msg
        self._scan_stamp = time.monotonic()

    def _drain(self) -> None:
        for _ in range(30):
            rclpy.spin_once(self._node, timeout_sec=0.0)

    def _stop(self) -> None:
        if not rclpy.ok():
            return
        for _ in range(3):
            if not rclpy.ok():
                return
            try:
                self._pub_cmd.publish(Twist())
            except Exception:  # noqa: BLE001
                return
            time.sleep(0.015)

    def _lookup_map_pose(self) -> tuple[float, float, float] | None:
        try:
            tf = self._tf_buf.lookup_transform(
                self._map_frame, self._base_frame, rclpy.time.Time(), timeout=Duration(seconds=0.05)
            )
        except Exception:
            return None
        t = tf.transform.translation
        r = tf.transform.rotation
        return float(t.x), float(t.y), yaw_of((r.x, r.y, r.z, r.w))

    def _wait_ready(self, need_map_tf: bool, require_scan: bool, timeout_s: float = 5.0) -> tuple[bool, str]:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            rclpy.spin_once(self._node, timeout_sec=0.05)
            have_pose = (self._lookup_map_pose() is not None) if need_map_tf else (self._odom_pose is not None)
            have_scan = (not require_scan) or (self._last_scan is not None)
            if have_pose and have_scan:
                return True, "ok"
        if need_map_tf and self._lookup_map_pose() is None:
            return False, f"no TF {self._map_frame} -> {self._base_frame}"
        if not need_map_tf and self._odom_pose is None:
            return False, "no /odom received"
        return False, "no /scan received for safety guard"

    def _run_loop(
        self,
        controller,
        read_pose,
        min_clearance_m: float,
        max_time_s: float,
        require_scan: bool = True,
        hz: float = 20.0,
    ) -> tuple[bool, str]:
        dt = 1.0 / hz
        t0 = time.monotonic()
        last_log = 0.0
        blocked_since: float | None = None
        blocked_total_s = 0.0
        hysteresis_m = 0.03

        try:
            while rclpy.ok() and (time.monotonic() - t0) < max_time_s:
                self._drain()
                pose = read_pose()
                if pose is None:
                    self._pub_cmd.publish(Twist())
                    time.sleep(dt)
                    continue

                step = controller.step(*pose)
                if step.aborted:
                    self._stop()
                    return False, f"aborted: {step.reason}"
                if step.done:
                    self._stop()
                    return True, f"converged (err_xy={step.err_xy_m*100:.1f} cm, err_yaw={step.err_yaw_deg:+.2f} deg)"

                # Directional /scan safety guard for translations
                if (abs(step.vx) > 1e-4 or abs(step.vy) > 1e-4) and require_scan:
                    now = time.monotonic()
                    if self._last_scan is None or (now - self._scan_stamp) > 0.6:
                        self._stop()
                        return False, "aborted: /scan stale (>0.6 s)"
                    eff_clearance = min_clearance_m + (hysteresis_m if blocked_since is not None else 0.0)
                    chk = check_scan_clearance(
                        self._last_scan.ranges,
                        self._last_scan.angle_min,
                        self._last_scan.angle_increment,
                        step.vx,
                        step.vy,
                        min_clearance_m=eff_clearance,
                        footprint=self._footprint,
                        range_min=max(0.15, float(self._last_scan.range_min)),
                        range_max=float(self._last_scan.range_max),
                    )
                    if chk.blocked:
                        self._pub_cmd.publish(Twist())
                        blocked_total_s += dt
                        if blocked_since is None:
                            blocked_since = now
                            self._node.get_logger().warn(f"FineAlign paused: {chk.reason}")
                        elif (now - blocked_since) > 2.0 or blocked_total_s > 2.5:
                            self._stop()
                            return False, f"aborted: {chk.reason} for >2.0 s"
                        time.sleep(dt)
                        continue
                    blocked_since = None

                cmd = Twist()
                cmd.linear.x = float(step.vx)
                cmd.linear.y = float(step.vy)
                cmd.angular.z = float(step.wz)
                self._pub_cmd.publish(cmd)

                now = time.monotonic()
                if now - last_log >= 1.0:
                    last_log = now
                    self._node.get_logger().info(
                        f"FineAlign [{step.reason}]: err_xy={step.err_xy_m*100:.1f} cm, "
                        f"err_yaw={step.err_yaw_deg:+.1f} deg -> cmd=({step.vx:+.3f}, {step.vy:+.3f}, {step.wz:+.2f})"
                    )
                time.sleep(dt)

            self._stop()
            pose = read_pose()
            if pose is not None:
                step = controller.step(*pose)
                return False, f"timeout after {max_time_s:.1f}s (err_xy={step.err_xy_m*100:.1f} cm, err_yaw={step.err_yaw_deg:+.2f} deg)"
            return False, f"timeout after {max_time_s:.1f}s"
        finally:
            self._stop()

    def dock_to_pose(
        self,
        goal_x: float,
        goal_y: float,
        goal_yaw: float,
        cfg: FineDockConfig | None = None,
        require_scan: bool = True,
    ) -> tuple[bool, str]:
        cfg = cfg or FineDockConfig()
        ok, why = self._wait_ready(need_map_tf=True, require_scan=require_scan)
        if not ok:
            return False, why
        ctrl = FineDockController(goal_x, goal_y, goal_yaw, cfg)
        return self._run_loop(ctrl, self._lookup_map_pose, cfg.min_clearance_m, cfg.max_time_s, require_scan=require_scan)

    def strafe(
        self,
        dy_m: float,
        dx_m: float = 0.0,
        cfg: StrafeConfig | None = None,
        require_scan: bool = True,
    ) -> tuple[bool, str]:
        cfg = cfg or StrafeConfig()
        ok, why = self._wait_ready(need_map_tf=False, require_scan=require_scan)
        if not ok:
            return False, why
        assert self._odom_pose is not None
        sx, sy, syaw = self._odom_pose
        try:
            ctrl = StrafeController(sx, sy, syaw, dy_m=dy_m, dx_m=dx_m, cfg=cfg)
        except ValueError as exc:
            return False, str(exc)
        self._node.get_logger().info(
            f"Strafe start: dy={dy_m:+.3f} m (+left/-right), dx={dx_m:+.3f} m, clearance={cfg.min_clearance_m:.2f} m"
        )
        return self._run_loop(
            ctrl,
            lambda: self._odom_pose if (time.monotonic() - self._odom_stamp) < 0.4 else None,
            cfg.min_clearance_m,
            cfg.max_time_s,
            require_scan=require_scan,
        )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Closed-loop swerve fine-dock or lateral table strafe.")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dock-poi", help="Fine-dock to a named POI from --file using map->base_footprint TF")
    mode.add_argument("--strafe", type=float, help="Lateral strafe distance in metres (+left, -right) in /odom")
    ap.add_argument("--dx", type=float, default=0.0, help="Optional forward/back offset (m) during --strafe")
    ap.add_argument("--file", default="~/household_maps/locations.yaml", help="Path to locations.yaml")
    ap.add_argument("--xy-tol", type=float, default=None, help="XY tolerance in metres")
    ap.add_argument("--yaw-tol-deg", type=float, default=None, help="Yaw tolerance in degrees")
    ap.add_argument("--clearance", type=float, default=0.10, help="Minimum /scan clearance in metres")
    ap.add_argument("--no-scan-guard", action="store_true", help="Disable /scan obstacle check (bench testing only)")
    ap.add_argument("--timeout", type=float, default=20.0, help="Timeout in seconds")
    args, ros_args = ap.parse_known_args(argv)

    rclpy.init(args=ros_args)
    node = Node("fine_align")
    runner = FineAlignRunner(node)
    ok = False
    msg = ""
    try:
        if args.dock_poi:
            locs = locations.load(args.file)
            lookup = locations.lookup_table(locs)
            key = lookup.get(locations.key(args.dock_poi))
            if key is None:
                print(f"Unknown POI '{args.dock_poi}'. Available: {', '.join(sorted(locs)) or '(none)'}", file=sys.stderr)
                return 2
            loc = locs[key]
            cfg = FineDockConfig(
                xy_tol=args.xy_tol if args.xy_tol is not None else (loc.xy_tol if loc.xy_tol is not None else 0.04),
                yaw_tol_deg=(
                    args.yaw_tol_deg
                    if args.yaw_tol_deg is not None
                    else (loc.yaw_tol_deg if loc.yaw_tol_deg is not None else 3.0)
                ),
                min_clearance_m=args.clearance,
                max_time_s=args.timeout,
            )
            ok, msg = runner.dock_to_pose(loc.x, loc.y, loc.yaw, cfg, require_scan=not args.no_scan_guard)
        else:
            cfg = StrafeConfig(
                xy_tol=args.xy_tol if args.xy_tol is not None else 0.02,
                yaw_tol_deg=args.yaw_tol_deg if args.yaw_tol_deg is not None else 2.0,
                min_clearance_m=args.clearance,
                max_time_s=args.timeout,
            )
            ok, msg = runner.strafe(args.strafe, dx_m=args.dx, cfg=cfg, require_scan=not args.no_scan_guard)
        print(f"fine_align: {'OK' if ok else 'FAIL'} — {msg}", flush=True)
    except KeyboardInterrupt:
        runner._stop()
        print("fine_align: interrupted, zero sent", flush=True)
        ok = False
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

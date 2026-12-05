#!/usr/bin/env python3
"""Two-stage POI navigator: Stage 1 Nav2 NavigateToPose -> Stage 2 swerve fine-dock.

Stage 2 fine-dock runs automatically whenever the POI defines `xy_tol` or `yaw_tol_deg`
in locations.yaml (or when --xy-tol / --yaw-tol-deg is passed on the command line).

Examples:
    python3 scripts/visit_poi.py --list
    python3 scripts/visit_poi.py kitchen_table
    python3 scripts/visit_poi.py kitchen_table --xy-tol 0.04 --yaw-tol-deg 2.5
    python3 scripts/visit_poi.py kitchen_table trash_bin home --file ~/household_maps/locations.yaml
"""
from __future__ import annotations

import argparse
import math
import sys
import time

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node

from household_navigation import locations
from household_navigation.fine_align import FineDockConfig
from household_navigation.fine_align_node import FineAlignRunner


class PoiVisitor(Node):
    def __init__(self) -> None:
        super().__init__("visit_poi")
        self._client = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self._align = FineAlignRunner(self)

    def visit(
        self,
        loc: locations.Location,
        timeout_s: float,
        xy_tol_override: float | None = None,
        yaw_tol_override: float | None = None,
        enable_fine_dock: bool = True,
        clearance_m: float = 0.10,
    ) -> bool:
        self.get_logger().info("Waiting for Nav2 /navigate_to_pose action server...")
        if not self._client.wait_for_server(timeout_sec=10.0):
            self.get_logger().error("Nav2 /navigate_to_pose server not available.")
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

        self.get_logger().info(
            f"[Stage 1 Nav2] Navigating to '{loc.name}': x={loc.x:.2f}, y={loc.y:.2f}, yaw={math.degrees(loc.yaw):.1f} deg"
        )
        last_log = [0.0]

        def on_fb(fb_msg):
            now = time.monotonic()
            if now - last_log[0] >= 2.0:
                last_log[0] = now
                d = fb_msg.feedback.distance_remaining
                self.get_logger().info(f"  [{loc.name}] distance remaining: {d:.2f} m")

        send_fut = self._client.send_goal_async(goal, feedback_callback=on_fb)
        rclpy.spin_until_future_complete(self, send_fut, timeout_sec=10.0)
        handle = send_fut.result()
        if handle is None or not handle.accepted:
            self.get_logger().error(f"Goal '{loc.name}' rejected by Nav2.")
            return False

        res_fut = handle.get_result_async()
        t0 = time.monotonic()
        while rclpy.ok() and not res_fut.done():
            rclpy.spin_once(self, timeout_sec=0.2)
            if timeout_s > 0 and (time.monotonic() - t0) > timeout_s:
                self.get_logger().error(f"Goal '{loc.name}' timed out after {timeout_s:.0f}s; canceling.")
                handle.cancel_goal_async()
                return False

        res = res_fut.result()
        ok = res is not None and res.status == GoalStatus.STATUS_SUCCEEDED
        status_name = "SUCCEEDED" if ok else f"FAILED (status={getattr(res, 'status', None)})"
        self.get_logger().info(f"[Stage 1 Nav2] '{loc.name}': {status_name}")
        if not ok:
            return False

        xy_tol = xy_tol_override if xy_tol_override is not None else loc.xy_tol
        yaw_tol_deg = yaw_tol_override if yaw_tol_override is not None else loc.yaw_tol_deg
        if enable_fine_dock and (xy_tol is not None or yaw_tol_deg is not None):
            cfg = FineDockConfig(
                xy_tol=xy_tol if xy_tol is not None else 0.05,
                yaw_tol_deg=yaw_tol_deg if yaw_tol_deg is not None else 3.0,
                min_clearance_m=clearance_m,
            )
            self.get_logger().info(
                f"[Stage 2 FineDock] '{loc.name}': target tol xy<={cfg.xy_tol*100:.1f} cm, yaw<={cfg.yaw_tol_deg:.1f} deg"
            )
            # Small pause so Nav2 velocity_smoother settles before direct /cmd_vel fine trim
            time.sleep(0.35)
            dock_ok, dock_msg = self._align.dock_to_pose(loc.x, loc.y, loc.yaw, cfg)
            self.get_logger().info(f"[Stage 2 FineDock] '{loc.name}': {'OK' if dock_ok else 'FAIL'} — {dock_msg}")
            return dock_ok

        return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Visit one or more named POIs via Nav2 + optional fine-dock.")
    ap.add_argument("names", nargs="*", help="POI name(s) or alias(es) to visit in order")
    ap.add_argument("--file", default="~/household_maps/locations.yaml", help="Path to locations.yaml")
    ap.add_argument("--list", action="store_true", help="List saved POIs and exit")
    ap.add_argument("--timeout", type=float, default=120.0, help="Per-goal Nav2 timeout in seconds (0=no limit)")
    ap.add_argument("--xy-tol", type=float, default=None, help="Override Stage-2 fine-dock XY tolerance (m)")
    ap.add_argument("--yaw-tol-deg", type=float, default=None, help="Override Stage-2 fine-dock yaw tolerance (deg)")
    ap.add_argument("--clearance", type=float, default=0.10, help="Minimum /scan clearance during fine-dock (m)")
    ap.add_argument("--no-fine-dock", action="store_true", help="Skip Stage-2 fine-dock even if POI defines tolerances")
    args, ros_args = ap.parse_known_args(argv)

    locs = locations.load(args.file)
    if args.list or not args.names:
        if not locs:
            print(f"No POIs saved in {args.file}")
            return 0 if args.list else 1
        print(f"Saved POIs in {args.file}:")
        for n, l in locs.items():
            tol = ""
            if l.needs_fine_dock:
                tol = f"  [fine: xy<={l.xy_tol or 0.05:.2f}m, yaw<={l.yaw_tol_deg or 3.0:.1f}deg]"
            print(f"  {n:20s} x={l.x:+.2f}  y={l.y:+.2f}  yaw={math.degrees(l.yaw):+6.1f} deg  ({l.type}){tol}")
        return 0

    lookup = locations.lookup_table(locs)
    targets = []
    for raw in args.names:
        k = lookup.get(locations.key(raw))
        if k is None:
            print(f"Unknown POI '{raw}'. Available: {', '.join(sorted(locs)) or '(none)'}", file=sys.stderr)
            return 2
        targets.append(locs[k])

    rclpy.init(args=ros_args)
    node = PoiVisitor()
    ok_all = True
    try:
        for loc in targets:
            if not node.visit(
                loc,
                args.timeout,
                xy_tol_override=args.xy_tol,
                yaw_tol_override=args.yaw_tol_deg,
                enable_fine_dock=not args.no_fine_dock,
                clearance_m=args.clearance,
            ):
                ok_all = False
                break
    except KeyboardInterrupt:
        ok_all = False
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())

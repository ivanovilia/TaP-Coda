"""Show the points of interest and report when you are at one.

  ros2 run household_navigation poi_monitor --ros-args -p map_yaml:=~/household_maps/flat.yaml

Reads locations.yaml (next to the map, reloaded when it changes), looks up
map -> base_footprint and publishes
  /poi/markers   visualization_msgs/MarkerArray  POIs: disc + heading arrow + label (green = you are there)
  /poi/nearest   std_msgs/String (JSON)          nearest POI, distance, bearing, heading error
  /poi/event     std_msgs/String (JSON)          enter / leave events
  /poi/trail     nav_msgs/Path                   where the localisation has been (map frame)
  /poi/plan      nav_msgs/Path                   planned path to a POI (needs planner_server)
Subscribes
  /poi/goto      std_msgs/String                 "sorting table": plan a path from here to that POI
  /goal_pose     geometry_msgs/PoseStamped       RViz "2D Goal Pose": plan a path to that pose
The robot does not move: this is only the planner's answer, drawn in RViz.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path as PathMsg
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from household_navigation import locations as L
from household_navigation.poi_watch import PoiWatcher
from household_navigation.se3 import yaw_of

try:  # planning is optional
    from nav2_msgs.action import ComputePathToPose
    from rclpy.action import ActionClient
except ImportError:  # pragma: no cover
    ComputePathToPose = None


class PoiMonitor(Node):
    def __init__(self) -> None:
        super().__init__("poi_monitor")
        p = self.declare_parameter
        p("map_yaml", "~/household_maps/flat.yaml")
        p("locations_file", "")  # default: locations.yaml next to the map
        p("map_frame", "map")
        p("base_frame", "base_footprint")
        p("enter_radius", 0.6)
        p("exit_radius", 0.9)
        p("rate_hz", 5.0)
        p("trail_step", 0.05)
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.map_frame, self.base_frame = g("map_frame"), g("base_frame")
        lf = g("locations_file") or str(Path(g("map_yaml")).expanduser().parent / "locations.yaml")
        self.loc_path = Path(lf).expanduser()
        self.trail_step = float(g("trail_step"))
        self.watch = PoiWatcher({}, float(g("enter_radius")), float(g("exit_radius")))
        self._mtime = None
        self.lookup: dict[str, str] = {}

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_markers = self.create_publisher(MarkerArray, "poi/markers", latched)
        self.pub_near = self.create_publisher(String, "poi/nearest", 10)
        self.pub_event = self.create_publisher(String, "poi/event", 10)
        self.pub_trail = self.create_publisher(PathMsg, "poi/trail", 10)
        self.pub_plan = self.create_publisher(PathMsg, "poi/plan", latched)
        self.create_subscription(String, "poi/goto", self._on_goto, 10)
        self.create_subscription(PoseStamped, "goal_pose", self._on_goal, 10)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.planner = ActionClient(self, ComputePathToPose, "compute_path_to_pose") if ComputePathToPose else None
        self.trail = PathMsg()
        self.trail.header.frame_id = self.map_frame
        self.pose = None
        self._last_status = 0.0
        self._lost = 0
        self._reload()
        self.create_timer(1.0 / float(g("rate_hz")), self._tick)
        self.create_timer(2.0, self._reload)
        self.get_logger().info(f"POIs from {self.loc_path} ({len(self.watch.locs)}): "
                               f"{', '.join(self.watch.locs) or 'none yet - tag them with poi_editor'}")

    # -- POI file -------------------------------------------------------------------------
    def _reload(self) -> None:
        try:
            m = self.loc_path.stat().st_mtime
        except FileNotFoundError:
            m = None
        if m == self._mtime:
            return
        self._mtime = m
        locs = L.load(self.loc_path)
        self.watch.set_locations(locs)
        self.lookup = L.lookup_table(locs)
        if m is not None:
            self.get_logger().info(f"loaded {len(locs)} POIs: {', '.join(locs)}")
        self._publish_markers()

    def _publish_markers(self) -> None:
        arr = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)
        stamp = self.get_clock().now().to_msg()
        for i, (n, l) in enumerate(sorted(self.watch.locs.items())):
            here = n in self.watch.inside
            col = (0.1, 0.9, 0.2) if here else (1.0, 0.6, 0.0)
            for kind, mid in (("disc", 3 * i), ("arrow", 3 * i + 1), ("text", 3 * i + 2)):
                mk = Marker()
                mk.header.frame_id, mk.header.stamp = self.map_frame, stamp
                mk.ns, mk.id = "poi", mid
                mk.pose.position.x, mk.pose.position.y = l.x, l.y
                mk.pose.orientation.z, mk.pose.orientation.w = math.sin(l.yaw / 2), math.cos(l.yaw / 2)
                mk.color.r, mk.color.g, mk.color.b, mk.color.a = (*col, 0.8)
                if kind == "disc":
                    mk.type = Marker.CYLINDER
                    d = 2 * self.watch.enter_r
                    mk.scale.x, mk.scale.y, mk.scale.z = d, d, 0.02
                    mk.color.a = 0.35
                elif kind == "arrow":
                    mk.type = Marker.ARROW
                    mk.scale.x, mk.scale.y, mk.scale.z = 0.5, 0.06, 0.06
                    mk.pose.position.z = 0.05
                else:
                    mk.type = Marker.TEXT_VIEW_FACING
                    mk.text = n + (" (here)" if here else "")
                    mk.scale.z = 0.25
                    mk.pose.position.z = 0.5
                    mk.color.r = mk.color.g = mk.color.b = 1.0
                    mk.color.a = 1.0
                arr.markers.append(mk)
        self.pub_markers.publish(arr)

    # -- tracking ---------------------------------------------------------------------------
    def _tick(self) -> None:
        try:
            tf = self.tf_buffer.lookup_transform(self.map_frame, self.base_frame, rclpy.time.Time(),
                                                 timeout=Duration(seconds=0.0))
        except Exception:  # noqa: BLE001
            self._lost += 1
            if self._lost % 25 == 1:
                self.get_logger().warn(f"no TF {self.map_frame} -> {self.base_frame} yet "
                                       "(lidar/Point-LIO running? localisation initialised?)")
            return
        self._lost = 0
        t, q = tf.transform.translation, tf.transform.rotation
        x, y, yaw = t.x, t.y, yaw_of((q.x, q.y, q.z, q.w))
        self.pose = (x, y, yaw)
        events = self.watch.update(x, y, yaw)
        for e in events:
            msg = {"event": e.kind, "poi": e.name, "dist_m": round(e.dist, 2),
                   "turn_deg": round(math.degrees(e.heading_err))}
            self.pub_event.publish(String(data=json.dumps(msg)))
            if e.kind == "enter":
                self.get_logger().info(f">>> AT '{e.name}'  ({e.dist:.2f} m, turn {math.degrees(e.heading_err):+.0f} deg "
                                       "to face it like the tagged pose)")
            else:
                self.get_logger().info(f"<<< left '{e.name}'")
        if events:
            self._publish_markers()
        n = self.watch.nearest
        if n:
            self.pub_near.publish(String(data=json.dumps({
                "poi": n.name, "dist_m": round(n.dist, 2), "bearing_deg": round(math.degrees(n.bearing)),
                "turn_deg": round(math.degrees(n.heading_err)), "x": round(x, 2), "y": round(y, 2),
                "yaw_deg": round(math.degrees(yaw))})))
        now = self.get_clock().now().nanoseconds * 1e-9
        if now - self._last_status > 3.0:
            self._last_status = now
            near = f"nearest '{n.name}' {n.dist:.2f} m, {math.degrees(n.bearing):+.0f} deg" if n else "no POIs"
            self.get_logger().info(f"pose x={x:+.2f} y={y:+.2f} yaw={math.degrees(yaw):+.0f} deg | {near}")
        last = self.trail.poses[-1].pose.position if self.trail.poses else None
        if last is None or math.hypot(last.x - x, last.y - y) > self.trail_step:
            ps = PoseStamped()
            ps.header = tf.header
            ps.header.frame_id = self.map_frame
            ps.pose.position.x, ps.pose.position.y = x, y
            ps.pose.orientation = q
            self.trail.poses.append(ps)
            self.trail.poses = self.trail.poses[-5000:]
            self.trail.header.stamp = tf.header.stamp
            self.pub_trail.publish(self.trail)

    # -- planning -----------------------------------------------------------------------------
    def _on_goto(self, msg: String) -> None:
        name = self.lookup.get(L.key(msg.data))
        if name is None:
            self.get_logger().warn(f"unknown POI '{msg.data}'. Known: {', '.join(self.watch.locs) or 'none'}")
            return
        l = self.watch.locs[name]
        goal = PoseStamped()
        goal.header.frame_id = self.map_frame
        goal.pose.position.x, goal.pose.position.y = l.x, l.y
        goal.pose.orientation.z, goal.pose.orientation.w = math.sin(l.yaw / 2), math.cos(l.yaw / 2)
        self._plan(goal, name)

    def _on_goal(self, msg: PoseStamped) -> None:
        self._plan(msg, f"({msg.pose.position.x:.2f}, {msg.pose.position.y:.2f})")

    def _plan(self, goal: PoseStamped, label: str) -> None:
        if self.planner is None or not self.planner.wait_for_server(timeout_sec=0.5):
            self.get_logger().warn("planner_server not running (start with plan:=true); cannot plan")
            return
        g = ComputePathToPose.Goal()
        g.goal = goal
        g.use_start = False  # from the current localised pose
        self.get_logger().info(f"planning to {label} ...")
        fut = self.planner.send_goal_async(g)
        fut.add_done_callback(lambda f: self._on_accepted(f, label))

    def _on_accepted(self, fut, label: str) -> None:
        handle = fut.result()
        if not handle.accepted:
            self.get_logger().warn("planner rejected the goal")
            return
        handle.get_result_async().add_done_callback(lambda f: self._on_plan(f, label))

    def _on_plan(self, fut, label: str) -> None:
        path = fut.result().result.path
        if not path.poses:
            self.get_logger().warn(f"no path to {label} (blocked, or start/goal inside an obstacle?)")
            return
        length = sum(math.hypot(b.pose.position.x - a.pose.position.x, b.pose.position.y - a.pose.position.y)
                     for a, b in zip(path.poses, path.poses[1:]))
        self.pub_plan.publish(path)
        self.get_logger().info(f"path to {label}: {length:.2f} m, {len(path.poses)} poses (drawn as /poi/plan)")


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PoiMonitor()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

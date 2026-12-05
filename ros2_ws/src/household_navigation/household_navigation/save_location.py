"""Store the robot's current pose in the map under a name.

  ros2 run household_navigation save_location kitchen_table
  ros2 run household_navigation save_location home --file ~/household_maps/locations.yaml
"""

from __future__ import annotations

import argparse
import sys

import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from tf2_ros import Buffer, TransformListener

from household_navigation import locations
from household_navigation.se3 import yaw_of


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--file", default="~/household_maps/locations.yaml")
    ap.add_argument("--map-frame", default="map")
    ap.add_argument("--base-frame", default="base_footprint")
    ap.add_argument("--type", default="place", choices=locations.TYPES)
    ap.add_argument("--xy-tol", type=float, default=None,
                    help="Optional fine-dock XY tolerance in metres (e.g. 0.04 for kitchen_table)")
    ap.add_argument("--yaw-tol-deg", type=float, default=None,
                    help="Optional fine-dock yaw tolerance in degrees (e.g. 2.5 for kitchen_table)")
    a, ros_args = ap.parse_known_args(argv)
    rclpy.init(args=ros_args)
    node = Node("save_location")
    buf = Buffer()
    TransformListener(buf, node)
    tf = None
    for _ in range(50):
        rclpy.spin_once(node, timeout_sec=0.1)
        try:
            tf = buf.lookup_transform(a.map_frame, a.base_frame, rclpy.time.Time(), timeout=Duration(seconds=0.1))
            break
        except Exception:  # noqa: BLE001
            continue
    if tf is None:
        print(f"no TF {a.map_frame} -> {a.base_frame}; is localization running?")
        return 1
    t, r = tf.transform.translation, tf.transform.rotation
    locs = locations.load(a.file)
    locs[a.name] = locations.Location(
        a.name, t.x, t.y, yaw_of((r.x, r.y, r.z, r.w)), a.map_frame,
        type=a.type, xy_tol=a.xy_tol, yaw_tol_deg=a.yaw_tol_deg,
    )
    locations.save(a.file, locs)
    tol_str = ""
    if a.xy_tol is not None or a.yaw_tol_deg is not None:
        tol_str = f" (xy_tol={a.xy_tol}, yaw_tol_deg={a.yaw_tol_deg})"
    print(f"{a.name}: x={t.x:.2f} y={t.y:.2f} yaw={yaw_of((r.x, r.y, r.z, r.w))*57.2958:.1f}deg{tol_str} -> {a.file}")
    node.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())

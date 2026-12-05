"""Records a room-mapping session from Point-LIO, no robot needed.

Subscribes
  /cloud_registered    (PointCloud2, LIO world frame)   -> voxel map (map3d.pcd)
  /aft_mapped_to_init  (Odometry)                       -> trajectory.csv
  /unilidar/imu        (Imu, first 1 s at rest)         -> gravity direction
  camera_topic         (CompressedImage, optional)      -> keyframes/*.jpg + keyframes.csv
                                                            (one every keyframe_dist m / keyframe_angle deg)
Writes everything into `output_dir` on the `map_recorder/save` service and on
shutdown (Ctrl+C). Then: `pcd_to_map --session <output_dir>` makes the 2D map.
"""

from __future__ import annotations

import math
import os
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
import yaml
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Imu, PointCloud2
from std_srvs.srv import Trigger

from household_navigation.pcd_to_map import write_pcd
from household_navigation.se3 import Pose, qrot


def cloud_xyz(msg: PointCloud2) -> np.ndarray:
    """x, y, z float32 fields of a PointCloud2 as (N, 3), without sensor_msgs_py."""
    offs = {f.name: f.offset for f in msg.fields}
    if not all(k in offs for k in "xyz"):
        return np.zeros((0, 3))
    n = msg.width * msg.height
    raw = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(n, msg.point_step)
    cols = [raw[:, offs[k]:offs[k] + 4].copy().view("<f4").reshape(-1) for k in "xyz"]
    pts = np.stack(cols, axis=1).astype(np.float64)
    return pts[np.isfinite(pts).all(1)]


class VoxelMap:
    def __init__(self, res: float):
        self.res = res
        self.cells: dict[tuple[int, int, int], tuple[float, float, float]] = {}

    def add(self, pts: np.ndarray) -> None:
        if not len(pts):
            return
        idx = np.floor(pts / self.res).astype(np.int64)
        _, first = np.unique(idx, axis=0, return_index=True)
        for i in first:
            k = (int(idx[i, 0]), int(idx[i, 1]), int(idx[i, 2]))
            if k not in self.cells:
                self.cells[k] = (float(pts[i, 0]), float(pts[i, 1]), float(pts[i, 2]))

    def points(self) -> np.ndarray:
        return np.array(list(self.cells.values()), dtype=np.float32).reshape(-1, 3)


class MapRecorder(Node):
    def __init__(self) -> None:
        super().__init__("map_recorder")
        p = self.declare_parameter
        p("output_dir", "~/household_maps/session")
        p("cloud_topic", "/cloud_registered")
        p("odom_topic", "/aft_mapped_to_init")
        p("imu_topic", "/unilidar/imu")
        p("camera_topic", "")  # e.g. /camera/camera/color/image_raw/compressed
        p("voxel", 0.05)
        p("keyframe_dist", 0.5)
        p("keyframe_angle_deg", 30.0)
        p("max_range", 15.0)
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.out = Path(os.path.expanduser(g("output_dir")))
        self.out.mkdir(parents=True, exist_ok=True)
        self.map = VoxelMap(float(g("voxel")))
        self.max_range = float(g("max_range"))
        self.kf_dist, self.kf_ang = float(g("keyframe_dist")), math.radians(g("keyframe_angle_deg"))
        self.traj: list[tuple[float, Pose]] = []
        self.pose: Pose | None = None
        self.acc: list[tuple[float, float, float]] = []
        self.acc_t0: float | None = None
        self.up_world: tuple[float, float, float] | None = None
        self.keyframes: list[tuple[str, float, Pose]] = []
        self._last_kf: Pose | None = None
        self._lock = threading.Lock()
        self.create_subscription(PointCloud2, g("cloud_topic"), self._on_cloud, qos_profile_sensor_data)
        self.create_subscription(Odometry, g("odom_topic"), self._on_odom, qos_profile_sensor_data)
        self.create_subscription(Imu, g("imu_topic"), self._on_imu, qos_profile_sensor_data)
        if g("camera_topic"):
            (self.out / "keyframes").mkdir(exist_ok=True)
            self.create_subscription(CompressedImage, g("camera_topic"), self._on_image, qos_profile_sensor_data)
        self.create_service(Trigger, "map_recorder/save", self._on_save)
        self.create_timer(5.0, self._report)
        self.get_logger().info(f"recording into {self.out}. Keep the lidar still for 2 s, then walk slowly.")

    def _on_imu(self, msg: Imu) -> None:
        if self.up_world is not None:
            return
        t = time.monotonic()
        self.acc_t0 = self.acc_t0 or t
        a = msg.linear_acceleration
        self.acc.append((a.x, a.y, a.z))
        if t - self.acc_t0 > 1.0 and self.pose is not None:
            m = np.mean(np.array(self.acc), axis=0)
            m = m / (np.linalg.norm(m) or 1.0)  # at rest the accelerometer reads +g "up"
            self.up_world = qrot(self.pose.q, tuple(m))  # IMU (= LIO body) -> LIO world
            self.get_logger().info(f"gravity 'up' in the LIO world frame: {np.round(self.up_world, 3)}")

    def _on_odom(self, msg: Odometry) -> None:
        pp, q = msg.pose.pose.position, msg.pose.pose.orientation
        self.pose = Pose((pp.x, pp.y, pp.z), (q.x, q.y, q.z, q.w))
        with self._lock:
            self.traj.append((msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, self.pose))

    def _on_cloud(self, msg: PointCloud2) -> None:
        pts = cloud_xyz(msg)
        if self.pose is not None and len(pts):
            d = np.linalg.norm(pts - np.array(self.pose.t), axis=1)
            pts = pts[d < self.max_range]
        with self._lock:
            self.map.add(pts)

    def _on_image(self, msg: CompressedImage) -> None:
        if self.pose is None:
            return
        if self._last_kf is not None:
            d = self._last_kf.inv() * self.pose
            ang = 2 * math.acos(min(1.0, abs(d.q[3])))
            if math.dist(d.t, (0, 0, 0)) < self.kf_dist and ang < self.kf_ang:
                return
        ext = "png" if "png" in msg.format else "jpg"
        name = f"keyframes/kf_{len(self.keyframes):05d}.{ext}"
        (self.out / name).write_bytes(bytes(msg.data))
        self.keyframes.append((name, msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, self.pose))
        self._last_kf = self.pose

    def _report(self) -> None:
        self.get_logger().info(f"{len(self.map.cells)} voxels, {len(self.traj)} poses, {len(self.keyframes)} keyframes")

    def save(self) -> str:
        with self._lock:
            pts = self.map.points()
            traj = list(self.traj)
        write_pcd(self.out / "map3d.pcd", pts)
        with open(self.out / "trajectory.csv", "w") as f:
            f.write("t,x,y,z,qx,qy,qz,qw\n")
            for t, p in traj:
                f.write(f"{t:.3f}," + ",".join(f"{v:.4f}" for v in (*p.t, *p.q)) + "\n")
        if self.keyframes:
            with open(self.out / "keyframes.csv", "w") as f:
                f.write("image,t,x,y,z,qx,qy,qz,qw\n")
                for name, t, p in self.keyframes:
                    f.write(f"{name},{t:.3f}," + ",".join(f"{v:.4f}" for v in (*p.t, *p.q)) + "\n")
        meta = {"frame": "lio_world", "voxel": self.map.res, "points": int(len(pts)), "poses": len(traj),
                "up": [float(v) for v in self.up_world] if self.up_world is not None else None,
                "start_pose": ({"t": list(traj[0][1].t), "q": list(traj[0][1].q)} if traj else None)}
        (self.out / "session.yaml").write_text(yaml.safe_dump(meta, sort_keys=False))
        return f"saved {len(pts)} points, {len(traj)} poses to {self.out}"

    def _on_save(self, _req, res):
        res.message = self.save()
        res.success = True
        return res


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MapRecorder()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        print(node.save())
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

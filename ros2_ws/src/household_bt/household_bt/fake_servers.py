"""Stand-in action servers so the mission tree can run without the robot:
navigate_to_pose, drive_on_heading, spin, lift/move, run_policy,
arm/move_to_named_pose, plus arm/grip_state. Each goal just takes `duration` s.

  ros2 run household_bt fake_servers --ros-args -p duration:=2.0 [-p fail:="['run_policy']"]
"""

from __future__ import annotations

import math
import time

import rclpy
from rclpy.action import ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

from household_interfaces.action import MoveLift, MoveToNamedPose
from household_navigation.se3 import yaw_of

SERVERS = [("lift/move", MoveLift), ("arm/move_to_named_pose", MoveToNamedPose)]
try:
    from vla_interfaces.action import RunPolicy

    SERVERS.append(("run_policy", RunPolicy))
except ImportError:
    pass
try:
    from nav2_msgs.action import DriveOnHeading, NavigateToPose, Spin

    SERVERS += [("navigate_to_pose", NavigateToPose), ("drive_on_heading", DriveOnHeading), ("spin", Spin)]
except ImportError:
    pass


class FakeServers(Node):
    def __init__(self) -> None:
        super().__init__("fake_servers")
        self.declare_parameter("duration", 1.0)
        self.declare_parameter("fail", [""])
        self.tf = None
        if self.declare_parameter("walk_to_goals", False).value:
            self.tf = Buffer()
            self.listener = TransformListener(self.tf, self)
        self.grip = "EMPTY"
        self.goals: list[str] = []
        cb = ReentrantCallbackGroup()
        self.pub = self.create_publisher(String, "arm/grip_state", 10)
        self.create_timer(0.2, lambda: self.pub.publish(String(data=self.grip)), callback_group=cb)
        self._servers = [
            ActionServer(self, typ, name, self._make_cb(name, typ), callback_group=cb,
                         cancel_callback=lambda _g: CancelResponse.ACCEPT)
            for name, typ in SERVERS
        ]
        self.get_logger().info("fake servers: " + ", ".join(n for n, _ in SERVERS))

    def _make_cb(self, name, typ):
        def execute(handle):
            req = handle.request
            desc = getattr(req, "task_text", "") or getattr(req, "pose_name", "") or getattr(req, "preset", "")
            self.goals.append(f"{name}:{desc}")
            self.get_logger().info(f"goal {name} {desc!r}")
            end = time.monotonic() + float(self.get_parameter("duration").value)
            walking = name == "navigate_to_pose" and self.tf is not None
            while rclpy.ok():
                if handle.is_cancel_requested:
                    handle.canceled()
                    self.get_logger().info(f"cancelled {name}")
                    return typ.Result()
                if walking:
                    if self.at_goal(req.pose):
                        break
                elif time.monotonic() >= end:
                    break
                time.sleep(0.1)
            else:
                return typ.Result()
            res = typ.Result()
            if name in self.get_parameter("fail").value:
                handle.abort()
                return res
            if name == "run_policy" and desc.startswith("pick"):
                self.grip = "HOLDING"
            if name == "arm/move_to_named_pose" and desc == "GRIPPER_OPEN":
                self.grip = "EMPTY"
            if hasattr(res, "success"):
                res.success = True
            handle.succeed()
            return res

        return execute

    def at_goal(self, goal):
        try:
            pose = self.tf.lookup_transform(goal.header.frame_id, 'base_footprint', rclpy.time.Time())
        except TransformException:
            return False
        age = (self.get_clock().now() - rclpy.time.Time.from_msg(pose.header.stamp)).nanoseconds
        if abs(age) > 1_000_000_000:
            return False
        position = pose.transform.translation
        target = goal.pose.position
        distance = math.hypot(position.x - target.x, position.y - target.y)
        current, desired = pose.transform.rotation, goal.pose.orientation
        heading = yaw_of((current.x, current.y, current.z, current.w)) - yaw_of(
            (desired.x, desired.y, desired.z, desired.w))
        return distance <= 0.35 and math.cos(heading) >= math.cos(math.radians(25))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = FakeServers()
    ex = MultiThreadedExecutor(num_threads=8)
    ex.add_node(node)
    try:
        ex.spin()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

"""Backend that executes mission jobs as ROS 2 actions.

  navigate  -> nav2_msgs/NavigateToPose     navigate_to_pose
  drive     -> nav2_msgs/DriveOnHeading     drive_on_heading
  spin      -> nav2_msgs/Spin               spin
  lift      -> household_interfaces/MoveLift        lift/move
  policy    -> vla_interfaces/RunPolicy             run_policy
  pose      -> household_interfaces/MoveToNamedPose arm/move_to_named_pose
  gripper   -> same action, pose_name GRIPPER_OPEN / GRIPPER_CLOSE
  grip      <- std_msgs/String arm/grip_state (EMPTY | HOLDING | SLIPPING | MULTIPLE)
  say       -> std_msgs/String koda/say (for a TTS node; also logged)
"""

from __future__ import annotations

import math
import time

from builtin_interfaces.msg import Duration as DurationMsg
from geometry_msgs.msg import Twist
from rclpy.action import ActionClient
from rclpy.node import Node
from std_msgs.msg import String

from household_bt.context import Job, Place, yaw_quat
from household_bt.skills.fsm import ActionStatus, Grip

try:
    from nav2_msgs.action import DriveOnHeading, NavigateToPose, Spin
except ImportError:  # allows running the arm-only part without Nav2 installed
    DriveOnHeading = NavigateToPose = Spin = None
try:
    from vla_interfaces.action import RunPolicy
except ImportError:
    RunPolicy = None
from household_interfaces.action import MoveLift, MoveToNamedPose


class RosBackend:
    def __init__(self, node: Node, server_wait_s: float = 2.0, policy_fps: float = 30.0):
        self.node = node
        self.wait = server_wait_s
        self.policy_fps = policy_fps
        self._clients = {}
        for key, (typ, name) in {
            "navigate": (NavigateToPose, "navigate_to_pose"),
            "drive": (DriveOnHeading, "drive_on_heading"),
            "spin": (Spin, "spin"),
            "lift": (MoveLift, "lift/move"),
            "policy": (RunPolicy, "run_policy"),
            "pose": (MoveToNamedPose, "arm/move_to_named_pose"),
        }.items():
            self._clients[key] = ActionClient(node, typ, name) if typ is not None else None
        self._handles: dict[int, object] = {}
        self._grip = Grip.UNKNOWN
        self._grip_t = 0.0
        node.create_subscription(String, "arm/grip_state", self._on_grip, 10)
        self.pub_say = node.create_publisher(String, "koda/say", 10)
        self.pub_cmd = node.create_publisher(Twist, "cmd_vel", 10)

    # ------------------------------------------------------------------ infra
    def now(self) -> float:
        return time.monotonic()

    def _on_grip(self, msg: String) -> None:
        try:
            self._grip = Grip(msg.data.strip().upper())
        except ValueError:
            self._grip = Grip.UNKNOWN
        self._grip_t = time.monotonic()

    def grip(self) -> Grip:
        return self._grip if time.monotonic() - self._grip_t < 1.0 else Grip.UNKNOWN

    def _send(self, key: str, goal, job: Job) -> Job:
        client = self._clients.get(key)
        if client is None:
            job.status, job.message = ActionStatus.FAILED, f"{key}: interface package not installed"
            return job
        if not client.server_is_ready() and not client.wait_for_server(timeout_sec=self.wait):
            job.status, job.message = ActionStatus.FAILED, f"{key}: action server not available"
            return job
        job.status = ActionStatus.RUNNING
        fut = client.send_goal_async(goal)

        def on_goal(f):
            gh = f.result()
            if gh is None or not gh.accepted:
                job.status, job.message = ActionStatus.FAILED, f"{key}: goal rejected"
                return
            if job.status == ActionStatus.FAILED and job.message == "cancelled":
                gh.cancel_goal_async()  # cancelled before acceptance
                return
            self._handles[id(job)] = gh
            gh.get_result_async().add_done_callback(on_result)

        def on_result(f):
            self._handles.pop(id(job), None)
            if job.done:
                return
            res = f.result()
            from action_msgs.msg import GoalStatus

            ok = res.status == GoalStatus.STATUS_SUCCEEDED
            r = res.result
            if hasattr(r, "success"):
                ok = ok and bool(r.success)
            job.message = getattr(r, "message", "") or ("" if ok else f"status {res.status}")
            job.status = ActionStatus.SUCCEEDED if ok else ActionStatus.FAILED

        fut.add_done_callback(on_goal)
        return job

    def cancel(self, job: Job) -> None:
        if job.done:
            return
        job.status, job.message = ActionStatus.FAILED, "cancelled"
        gh = self._handles.pop(id(job), None)
        if gh is not None:
            gh.cancel_goal_async()

    # ------------------------------------------------------------------ jobs
    def navigate(self, place: Place) -> Job:
        g = NavigateToPose.Goal()
        g.pose.header.frame_id = place.frame
        g.pose.header.stamp = self.node.get_clock().now().to_msg()
        g.pose.pose.position.x, g.pose.pose.position.y = place.x, place.y
        q = g.pose.pose.orientation
        q.x, q.y, q.z, q.w = yaw_quat(place.yaw)
        return self._send("navigate", g, Job("navigate", f"{place.x:.2f},{place.y:.2f}"))

    def drive(self, distance: float, speed: float) -> Job:
        g = DriveOnHeading.Goal()
        g.target.x = float(distance)
        g.speed = float(abs(speed)) * (1.0 if distance >= 0 else -1.0)
        g.time_allowance = DurationMsg(sec=int(abs(distance) / max(abs(speed), 0.01) * 2 + 5))
        return self._send("drive", g, Job("drive", f"{distance:+.2f}"))

    def spin(self, angle: float) -> Job:
        g = Spin.Goal()
        g.target_yaw = float(angle)
        g.time_allowance = DurationMsg(sec=int(abs(angle) / 0.3 + 10))
        return self._send("spin", g, Job("spin", f"{math.degrees(angle):+.0f}"))

    def lift(self, preset: str) -> Job:
        g = MoveLift.Goal()
        g.preset = preset
        return self._send("lift", g, Job("lift", preset))

    def policy(self, task_text: str) -> Job:
        g = RunPolicy.Goal()
        g.task_text = task_text
        g.fps = float(self.policy_fps)
        return self._send("policy", g, Job("policy", task_text))

    def pose(self, name: str, arm: str = "both") -> Job:
        g = MoveToNamedPose.Goal()
        g.pose_name, g.arm, g.speed_scale = name, arm, 0.0
        return self._send("pose", g, Job("pose", name))

    def gripper(self, action: str, arm: str = "both") -> Job:
        return self.pose(f"GRIPPER_{action.upper()}", arm)

    def stop_base(self) -> None:
        self.pub_cmd.publish(Twist())

    def say(self, text: str) -> None:
        self.node.get_logger().info(f"[say] {text}")
        self.pub_say.publish(String(data=text))

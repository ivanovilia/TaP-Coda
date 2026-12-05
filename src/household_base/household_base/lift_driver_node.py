"""ROS 2 driver for the torso lift (lift_stepper_f411, ASCII over USB-VCP).

Action  /lift/move (household_interfaces/MoveLift): absolute height or preset.
Topic   /lift/height (std_msgs/Float32): metres above the bottom limit, 5 Hz.
Topic   /lift/joint_states (JointState "lift_joint") for robot_state_publisher.
Topic   /base/estop (Bool, latched): sends "stop" (claude_test firmware) and
        rejects new goals while latched.
"""

from __future__ import annotations

import queue
import threading
import time

import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float32

from household_base import lift_proto as lp
from household_interfaces.action import MoveLift


class LiftDriver(Node):
    def __init__(self) -> None:
        super().__init__("lift_driver")
        p = self.declare_parameter
        p("port", "/dev/lift")
        p("baud", 115200)
        p("metres_per_rev", 0.008)  # TODO measure: lead screw / belt travel per motor rev
        p("default_speed", 6000.0)  # steps/s
        p("tolerance_steps", 20)
        p("timeout_s", 60.0)
        p("presets", ["bottom:0.0", "park:0.04", "top:-1"])  # name:height_m, -1 = full travel
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.m_per_step = float(g("metres_per_rev")) / lp.STEPS_PER_REV
        self.default_speed = float(g("default_speed"))
        self.tol = int(g("tolerance_steps"))
        self.timeout = float(g("timeout_s"))
        self.presets = {}
        for item in g("presets"):
            name, _, val = item.partition(":")
            self.presets[name.strip()] = float(val)

        import serial  # pyserial

        self.ser = serial.Serial(g("port"), int(g("baud")), timeout=0.05)
        self.lines: "queue.Queue[str]" = queue.Queue()
        self.pos: int | None = None
        self.travel = 0
        self.estop = False
        self._io = threading.Lock()
        threading.Thread(target=self._reader, daemon=True).start()

        cb = ReentrantCallbackGroup()
        self.pub_h = self.create_publisher(Float32, "lift/height", 10)
        self.pub_js = self.create_publisher(JointState, "lift/joint_states", 10)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Bool, "base/estop", self._on_estop, latched, callback_group=cb)
        self.create_timer(0.2, self._poll, callback_group=cb)
        self.server = ActionServer(
            self, MoveLift, "lift/move", self._execute,
            goal_callback=self._on_goal, cancel_callback=lambda _g: CancelResponse.ACCEPT,
            callback_group=cb,
        )

    # ----------------------------------------------------------------- serial
    def _reader(self) -> None:
        buf = b""
        while rclpy.ok():
            try:
                buf += self.ser.read(64)
            except Exception as e:  # noqa: BLE001
                self.get_logger().error(f"lift serial: {e}", throttle_duration_sec=5.0)
                time.sleep(0.5)
                continue
            while b"\n" in buf:
                raw, buf = buf.split(b"\n", 1)
                line = raw.decode(errors="replace").strip()
                if not line:
                    continue
                pos = lp.parse_pos(line)
                if pos:
                    self.pos, self.travel = pos
                else:
                    self.lines.put(line)
                    self.get_logger().debug(f"[lift] {line}")

    def _write(self, s: str) -> None:
        with self._io:
            self.ser.write(s.encode())

    def _poll(self) -> None:
        self._write("pos\n")
        if self.pos is not None:
            h = self.pos * self.m_per_step
            self.pub_h.publish(Float32(data=float(h)))
            js = JointState()
            js.header.stamp = self.get_clock().now().to_msg()
            js.name, js.position = ["lift_joint"], [float(h)]
            self.pub_js.publish(js)

    def _on_estop(self, msg: Bool) -> None:
        self.estop = bool(msg.data)
        if self.estop:
            self._write("stop\n")

    # ----------------------------------------------------------------- action
    def _on_goal(self, _goal) -> GoalResponse:
        if self.estop or self.pos is None:
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def _target_steps(self, goal) -> int:
        h = goal.height_m
        if goal.preset:
            if goal.preset not in self.presets:
                raise ValueError(f"unknown preset {goal.preset}")
            h = self.presets[goal.preset]
        steps = self.travel if h < 0 else int(round(h / self.m_per_step))
        return max(0, min(self.travel, steps))

    def _execute(self, handle):
        res = MoveLift.Result()
        try:
            target = self._target_steps(handle.request)
        except ValueError as e:
            handle.abort()
            res.message = str(e)
            return res
        speed = handle.request.max_speed or self.default_speed
        while not self.lines.empty():
            self.lines.get_nowait()
        cmd = lp.move_cmd(target - (self.pos or 0), speed)
        if cmd:
            self._write(cmd)
        t0 = time.monotonic()
        fb = MoveLift.Feedback()
        while rclpy.ok():
            time.sleep(0.1)
            try:
                line = self.lines.get_nowait()
                if lp.is_error(line):
                    handle.abort()
                    res.message = line
                    return res
            except queue.Empty:
                pass
            if handle.is_cancel_requested or self.estop:
                self._write("stop\n")
                handle.canceled()
                res.message = "stopped"
                return res
            fb.height_m = (self.pos or 0) * self.m_per_step
            handle.publish_feedback(fb)
            if self.pos is not None and abs(self.pos - target) <= self.tol:
                break
            if time.monotonic() - t0 > self.timeout:
                self._write("stop\n")
                handle.abort()
                res.message = "timeout"
                return res
        handle.succeed()
        res.success, res.height_m, res.message = True, (self.pos or 0) * self.m_per_step, "ok"
        return res


def main(args=None) -> None:
    rclpy.init(args=args)
    node = LiftDriver()
    ex = MultiThreadedExecutor()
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

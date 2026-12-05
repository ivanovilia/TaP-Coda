"""Mission behavior tree node.

Inputs
  /koda/voice_intent  std_msgs/String  JSON from koda_wakeword {"text", "intent", "timestamp"}
  /mission/command    std_msgs/String  same JSON, or a plain word: stop | pause | go | park | <free text>
  /base/estop         std_msgs/Bool    latched
Outputs
  /mission/status     household_interfaces/MissionStatus
  /koda/say           std_msgs/String
"""

from __future__ import annotations

import json
import os

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, String

from household_bt import intents
from household_bt.behaviours import RunSkill
from household_bt.context import MissionContext
from household_bt.ros_backend import RosBackend
from household_bt.skills.fsm import SkillConfig
from household_bt.tree import MissionRunner, TreeConfig
from household_interfaces.msg import MissionStatus


class MissionNode(Node):
    def __init__(self) -> None:
        super().__init__("mission_bt")
        p = self.declare_parameter
        p("locations_file", "~/household_maps/locations.yaml")
        p("tick_hz", 10.0)
        p("operator_place", "operator")
        p("home_place", "home")
        p("free_text_to_policy", True)
        p("preempt_on_new_task", True)
        p("require_grip", False)
        p("max_attempts", 3)
        p("policy_timeout_s", 90.0)
        p("move_timeout_s", 15.0)
        p("handover_timeout_s", 20.0)
        p("server_wait_s", 2.0)
        g = lambda n: self.get_parameter(n).value  # noqa: E731

        self.loc_path = os.path.expanduser(g("locations_file"))
        self._loc_mtime = None
        self.ctx = MissionContext(RosBackend(self, g("server_wait_s")))
        self._reload_places()
        self.create_timer(2.0, self._reload_places)  # picks up edits from the POI editor
        tcfg = TreeConfig(operator_place=g("operator_place"), home_place=g("home_place"),
                          free_text_to_policy=g("free_text_to_policy"), preempt_on_new_task=g("preempt_on_new_task"))
        scfg = SkillConfig(max_attempts=g("max_attempts"), policy_timeout_s=g("policy_timeout_s"),
                           move_timeout_s=g("move_timeout_s"), require_grip=g("require_grip"),
                           handover_timeout_s=g("handover_timeout_s"))
        self.runner = MissionRunner(self.ctx, tcfg, scfg)
        self.pub = self.create_publisher(MissionStatus, "mission/status", 10)
        self.create_subscription(String, "koda/voice_intent", self._on_voice, 10)
        self.create_subscription(String, "mission/command", self._on_command, 10)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Bool, "base/estop", lambda m: setattr(self.ctx, "estop", bool(m.data)), latched)
        self._last_snapshot = ""
        self.create_timer(1.0 / g("tick_hz"), self._tick)

    def _reload_places(self) -> None:
        from household_navigation import locations

        try:
            mtime = os.path.getmtime(self.loc_path)
        except OSError:
            mtime = None
        if mtime == self._loc_mtime:
            return
        self._loc_mtime = mtime
        self.ctx.places = MissionContext.places_from_locations(locations.load(self.loc_path))
        self.get_logger().info(f"{len(self.ctx.places)} place names from {self.loc_path}: "
                               f"{', '.join(sorted(self.ctx.places)) or '-'}")

    def _submit(self, task) -> None:
        if task is None:
            return
        self.get_logger().info(f"task: {task.describe()}  ({task.text!r})")
        self.runner.submit(task)

    def _on_voice(self, msg: String) -> None:
        self._submit(intents.from_voice_json(msg.data, set(self.ctx.places)))

    def _on_command(self, msg: String) -> None:
        data = msg.data.strip()
        if data.startswith("{"):
            return self._on_voice(msg)
        word = data.lower()
        skill = self._running_skill()
        if word in ("pause", "go", "park") and skill is not None:
            getattr(skill.fsm, word)()
            return
        if word == "stop":
            return self._submit(intents.Task("STOP", data))
        self._submit(intents.parse(data, intents.guess_intent(data), set(self.ctx.places)))

    def _running_skill(self):
        tip = self.runner.root.tip()
        return tip if isinstance(tip, RunSkill) else None

    def _tick(self) -> None:
        self.runner.tick()
        task = self.ctx.task
        snap = self.runner.ascii()
        msg = MissionStatus()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.intent = task.intent if task else "IDLE"
        msg.active_node = self.runner.active_node()
        msg.status = self.ctx.status
        msg.detail = self.ctx.detail
        msg.tree_ascii = snap
        self.pub.publish(msg)
        if snap != self._last_snapshot:
            self.get_logger().debug("\n" + snap)
            self._last_snapshot = snap


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MissionNode()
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

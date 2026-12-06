#!/usr/bin/env python3
"""
ROS 2 mock robot node for verifying Coda's voice commands and table-clearing
state transitions offline without physical hardware.

Subscribes:
  - /koda/voice_intent      (std_msgs/msg/String): JSON payload from wakeword_node
  - /koda/wakeword_detected (std_msgs/msg/Bool): True when "Coda" wake word triggers

Publishes:
  - /cmd_vel                (geometry_msgs/msg/Twist): Zeroes velocity on STOP/PAUSE
  - /koda/say               (std_msgs/msg/String): Spoken responses for tts_node
"""

import json

import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, String
from geometry_msgs.msg import Twist


class MockRobotNode(Node):
    def __init__(self):
        super().__init__('mock_robot_node')

        self.declare_parameter('initial_has_object', True)
        self.declare_parameter(
            'known_places',
            ['kitchen_table', 'table', 'trash_bin', 'sink', 'home', 'kitchen'],
        )

        self.has_object = bool(self.get_parameter('initial_has_object').value)
        self.known_places = set(self.get_parameter('known_places').value)

        self.status = "idle"
        self.paused_from = ""
        self.active_pipeline = None

        self.sub_intent = self.create_subscription(
            String,
            '/koda/voice_intent',
            self._on_voice_intent,
            10,
        )
        self.sub_wake = self.create_subscription(
            Bool,
            '/koda/wakeword_detected',
            self._on_wakeword,
            10,
        )

        self.pub_cmd_vel = self.create_publisher(Twist, '/cmd_vel', 10)
        self.pub_say = self.create_publisher(String, '/koda/say', 10)

        self.sim_timer = self.create_timer(1.0, self._simulation_step)

        self.get_logger().info('=' * 65)
        self.get_logger().info('Coda Mock Robot Voice Test Node READY')
        self.get_logger().info(f'Known POI places : {sorted(list(self.known_places))}')
        self.get_logger().info(f'Initial State    : status="{self.status}", has_object={self.has_object}')
        self.get_logger().info('Listening on /koda/voice_intent and /koda/wakeword_detected...')
        self.get_logger().info('=' * 65)

    def _publish_say(self, line: str):
        msg = String()
        msg.data = line
        self.pub_say.publish(msg)
        self.get_logger().info(f'[ROBOT TTS] -> "{line}"')

    def _stop_base(self):
        twist = Twist()
        self.pub_cmd_vel.publish(twist)

    def _on_wakeword(self, msg: Bool):
        if msg.data:
            self.get_logger().info(
                '[WAKEWORD] "Coda" detected; opening 3.0 s listening window.'
            )

    def _on_voice_intent(self, msg: String):
        try:
            data = json.loads(msg.data)
        except Exception as e:
            self.get_logger().error(f'Failed to parse JSON on /koda/voice_intent: {e}')
            return

        text = data.get('text', '')
        intent = data.get('intent', 'FREE_COMMAND')
        params = data.get('params', {})

        self.get_logger().info('-' * 60)
        self.get_logger().info(f'[VOICE COMMAND] text="{text}" | intent=[{intent}]')

        if intent == 'STOP':
            self._stop_base()
            self.active_pipeline = None
            self.paused_from = ""
            self.status = "idle"
            self._publish_say("Stopping.")
            self.get_logger().info('[ACTION] STOP: cmd_vel zeroed, active goals cancelled, state -> idle')

        elif intent == 'PAUSE':
            self._stop_base()
            if self.status != "waiting":
                self.paused_from = self.status
            self.status = "waiting"
            self._publish_say("Waiting.")
            self.get_logger().info(f'[ACTION] PAUSE: base halted, saved state "{self.paused_from}"')

        elif intent == 'RESUME':
            restored = self.paused_from if self.paused_from else "idle"
            self.status = restored
            self.paused_from = ""
            self._publish_say("Continuing.")
            self.get_logger().info(f'[ACTION] RESUME: restored state "{restored}"')

        elif intent == 'CLEAN_TABLE':
            self.status = "clearing table"
            self._publish_say("Okay, clearing the table.")
            self.active_pipeline = {
                'name': 'clean_kitchen_table',
                'steps': [
                    ("Nav2 moving to kitchen_table", 2),
                    ("Scanning tabletop with YOLO11m-seg + RealSense D435", 2),
                    ("Grasping tableware with FSM-supervised ACT (30 Hz)", 3),
                    ("Transporting cans to trash_bin and cups/bowls to sink", 3),
                    ("Returning to home POI", 1),
                ],
                'step_idx': 0,
                'time_in_step': 0,
            }
            self.get_logger().info('[ACTION] CLEAN_TABLE: pipeline started (kitchen_table -> grasp -> trash_bin/sink -> home)')

        elif intent == 'HANDOVER':
            if self.has_object:
                self.has_object = False
                self.status = "idle"
                self._publish_say("Here you go.")
                self.get_logger().info('[ACTION] HANDOVER: gripper opened, object released, retracting arm')
            else:
                self._publish_say("Nothing here.")
                self.get_logger().warn('[ACTION] HANDOVER REJECTED: grippers empty (has_object=False)')

        elif intent == 'NAVIGATE':
            place = params.get('place', '').strip().lower()
            if place == 'home' or not place:
                place = 'home'

            if place in self.known_places:
                label = place.replace('_', ' ')
                self.status = f"moving to {label}"
                self._publish_say("Going home." if place == "home" else f"Moving to {label}.")
                self.active_pipeline = {
                    'name': f'nav_{place}',
                    'steps': [
                        (f"Nav2 planning path to {place}", 1),
                        (f"Nav2 driving swerve base to {place}", 3),
                        (f"Arrived at {place}", 1),
                    ],
                    'step_idx': 0,
                    'time_in_step': 0,
                }
                self.get_logger().info(f'[ACTION] NAVIGATE: POI "{place}" confirmed -> Nav2 dispatched')
            else:
                self._publish_say("Unknown place.")
                self.get_logger().warn(f'[ACTION] NAVIGATE REJECTED: unknown POI "{place}"')

        elif intent == 'STATUS_QUERY':
            rep = "Ready." if self.status == "idle" else f"Currently {self.status}."
            self._publish_say(rep)
            self.get_logger().info(f'[ACTION] STATUS: "{rep}" (has_object={self.has_object})')

        elif intent == 'MOVE_FORWARD':
            self._publish_say("Stepping forward.")
        elif intent == 'MOVE_BACKWARD':
            self._publish_say("Stepping back.")
        elif intent == 'TURN_LEFT':
            self._publish_say("Turning left.")
        elif intent == 'TURN_RIGHT':
            self._publish_say("Turning right.")
        elif intent == 'LIFT_UP':
            self._publish_say("Going up.")
        elif intent == 'LIFT_DOWN':
            self._publish_say("Going down.")
        elif intent == 'OPEN_GRIPPER':
            self.has_object = False
            self._publish_say("Opening.")
        elif intent == 'CLOSE_GRIPPER':
            self.has_object = True
            self._publish_say("Closing.")
        elif intent == 'WAVE_HAND':
            self._publish_say("Hello!")
        else:
            self._publish_say("Got it.")

        self.get_logger().info('-' * 60)

    def _simulation_step(self):
        if self.status == "waiting":
            return

        if self.active_pipeline:
            pipe = self.active_pipeline
            steps = pipe['steps']
            idx = pipe['step_idx']

            if idx < len(steps):
                step_name, step_duration = steps[idx]
                pipe['time_in_step'] += 1
                self.status = step_name

                if pipe['time_in_step'] >= step_duration:
                    self.get_logger().info(f'  [OK] Completed: "{step_name}"')
                    pipe['step_idx'] += 1
                    pipe['time_in_step'] = 0
                    if pipe['step_idx'] >= len(steps):
                        self.get_logger().info(f'[DONE] Pipeline "{pipe["name"]}" finished -> idle')
                        self.active_pipeline = None
                        self.status = "idle"
                        self._publish_say("All done!")


def main(args=None):
    rclpy.init(args=args)
    node = MockRobotNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

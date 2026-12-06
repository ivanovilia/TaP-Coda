#!/usr/bin/env python3
"""
ROS 2 offline TTS speaker node for the Coda domestic service robot.

Subscribes:
  - /koda/say (std_msgs/msg/String): Text to synthesize and play via Kokoro-82M
    int8 ONNX with procedural audio cues over the onboard speaker.
"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from koda_wakeword.koda_tts import CodaTTS


class CodaTTSNode(Node):
    def __init__(self):
        super().__init__('koda_tts_node')

        self.declare_parameter('preset', 'coda_voice')
        self.declare_parameter('with_chime', True)
        self.declare_parameter('models_dir', '')
        self.declare_parameter('output_device', -1)

        preset = str(self.get_parameter('preset').value)
        with_chime = bool(self.get_parameter('with_chime').value)
        models_dir = str(self.get_parameter('models_dir').value) or None
        dev_idx = int(self.get_parameter('output_device').value)
        output_device = None if dev_idx < 0 else dev_idx

        self.tts = CodaTTS(
            preset=preset,
            with_chime=with_chime,
            models_dir=models_dir,
            output_device=output_device,
        )

        # Warm up model at startup so the first spoken response has low latency
        if self.tts._ensure_loaded():
            self.get_logger().info(
                f'CodaTTS ready (Kokoro-82M int8, preset="{preset}", with_chime={with_chime})'
            )
        else:
            self.get_logger().warn(
                f'Kokoro-82M unavailable ({self.tts._init_error}); falling back to system TTS.'
            )

        self.sub_say = self.create_subscription(String, '/koda/say', self._on_say, 10)
        self.get_logger().info('Listening for robot speech on /koda/say')

    def _on_say(self, msg: String):
        text = msg.data.strip()
        if not text:
            return
        self.get_logger().info(f'[TTS] Speaking: "{text}"')
        self.tts.speak_async(text)


KodaTTSNode = CodaTTSNode


def main(args=None):
    rclpy.init(args=args)
    node = CodaTTSNode()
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

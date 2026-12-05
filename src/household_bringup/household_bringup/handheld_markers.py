"""Display named POIs and the current mission step in RViz."""
import math

import rclpy
from household_interfaces.msg import MissionStatus
from household_navigation.locations import load
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from visualization_msgs.msg import Marker, MarkerArray


class HandheldMarkers(Node):
    def __init__(self):
        super().__init__('handheld_markers')
        self.path = self.declare_parameter('locations_file', '').value
        self.status = 'Waiting for mission'
        self.create_subscription(MissionStatus, 'mission/status', self.on_status, 10)
        self.pub = self.create_publisher(MarkerArray, 'handheld/markers',
                                         QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_timer(0.5, self.publish_view)

    def on_status(self, msg):
        self.status = f'{msg.intent}  {msg.active_node}'

    def publish_view(self):
        markers = [Marker(action=Marker.DELETEALL)]
        for i, place in enumerate(load(self.path).values()):
            arrow = Marker(ns='heading', id=i, type=Marker.ARROW)
            arrow.header.frame_id = place.frame
            arrow.pose.position.x, arrow.pose.position.y = place.x, place.y
            arrow.pose.position.z = 0.04
            arrow.pose.orientation.z = math.sin(place.yaw / 2)
            arrow.pose.orientation.w = math.cos(place.yaw / 2)
            arrow.scale.x, arrow.scale.y, arrow.scale.z = 0.35, 0.07, 0.07
            arrow.color.r, arrow.color.g, arrow.color.a = 1.0, 0.55, 1.0
            markers.extend([arrow, self.label(place.frame, i, place.name, place.x, place.y + 0.22)])
        markers.append(self.label('base_footprint', -1, self.status, 0.0, -0.35))
        self.pub.publish(MarkerArray(markers=markers))

    @staticmethod
    def label(frame, index, text, x, y):
        marker = Marker(ns='labels', id=index, type=Marker.TEXT_VIEW_FACING)
        marker.header.frame_id = frame
        marker.frame_locked = True
        marker.text = text
        marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = x, y, 0.16
        marker.pose.orientation.w = 1.0
        marker.scale.z = 0.19
        marker.color.r, marker.color.g, marker.color.b, marker.color.a = 0.1, 0.5, 1.0, 1.0
        return marker


def main(args=None):
    rclpy.init(args=args)
    node = HandheldMarkers()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

"""A timed fake navigation result must not advance the handheld mission."""
import math
from types import SimpleNamespace

from geometry_msgs.msg import PoseStamped, TransformStamped
from rclpy.time import Time
from tf2_ros import Buffer

from household_bt.fake_servers import FakeServers


def test_arrival_requires_recent_position_and_heading():
    goal = PoseStamped()
    goal.header.frame_id = 'map'
    goal.pose.position.x = 2.0
    goal.pose.orientation.w = 1.0
    now = Time.from_msg(Time(seconds=10).to_msg())
    server = SimpleNamespace(tf=Buffer(), get_clock=lambda: SimpleNamespace(now=lambda: now))
    assert not FakeServers.at_goal(server, goal)

    def update(stamp, x, yaw):
        tf = TransformStamped()
        tf.header.frame_id, tf.child_frame_id = 'map', 'base_footprint'
        tf.header.stamp = Time(seconds=stamp).to_msg()
        tf.transform.translation.x = x
        tf.transform.rotation.z, tf.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        server.tf.set_transform(tf, 'test')
        return FakeServers.at_goal(server, goal)

    assert not update(8, 2.0, 0.0)
    assert not update(9.2, 1.0, 0.0)
    assert not update(9.5, 2.0, math.pi)
    assert update(9.9, 2.1, 0.1)

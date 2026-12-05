"""Laptop-only room recording: Unitree L2 + Point-LIO + map_recorder (+ RViz).
No robot, base driver or TF needed. Carry (or push) the lidar slowly through
the rooms, dome pointing the way you walk, at roughly the height it will have
on the robot. Ctrl+C saves the session.

ros2 launch household_navigation record_rooms.launch.py session:=~/household_maps/session_flat
   camera_topic:=/camera/camera/color/image_raw/compressed   (optional keyframe pictures)
"""
import os
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

sys.path.insert(0, os.path.dirname(__file__))
from _util import include_if_available  # noqa: E402


def _sensors(context):
    lc = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    out = []
    if lc('start_lidar') == 'true':
        out.append(include_if_available(lc('lidar_pkg'), lc('lidar_launch'),
                                        'build unilidar_sdk2/unitree_lidar_ros2 in this workspace'))
    if lc('start_lio') == 'true':
        out.append(include_if_available(lc('lio_pkg'), lc('lio_launch'),
                                        'build your Point-LIO ROS 2 package in this workspace'))
    return out


def generate_launch_description():
    rviz = os.path.join(get_package_share_directory('household_navigation'), 'config', 'record.rviz')
    return LaunchDescription([
        DeclareLaunchArgument('session', default_value='~/household_maps/session'),
        DeclareLaunchArgument('camera_topic', default_value=''),
        DeclareLaunchArgument('start_lidar', default_value='true'),
        DeclareLaunchArgument('start_lio', default_value='true'),
        DeclareLaunchArgument('lidar_pkg', default_value='unitree_lidar_ros2'),
        DeclareLaunchArgument('lidar_launch', default_value='launch.py'),
        DeclareLaunchArgument('lio_pkg', default_value='point_lio'),
        DeclareLaunchArgument('lio_launch', default_value='mapping_unilidar_l2.launch.py'),
        DeclareLaunchArgument('cloud_topic', default_value='/cloud_registered'),
        DeclareLaunchArgument('odom_topic', default_value='/aft_mapped_to_init'),
        DeclareLaunchArgument('imu_topic', default_value='/unilidar/imu'),
        DeclareLaunchArgument('rviz', default_value='true'),
        OpaqueFunction(function=_sensors),
        Node(package='household_navigation', executable='map_recorder', name='map_recorder', output='screen',
             parameters=[{'output_dir': LaunchConfiguration('session'),
                          'camera_topic': LaunchConfiguration('camera_topic'),
                          'cloud_topic': LaunchConfiguration('cloud_topic'),
                          'odom_topic': LaunchConfiguration('odom_topic'),
                          'imu_topic': LaunchConfiguration('imu_topic')}]),
        Node(package='rviz2', executable='rviz2', arguments=['-d', rviz], condition=IfCondition(LaunchConfiguration('rviz'))),
    ])

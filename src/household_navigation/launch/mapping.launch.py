"""Build a 2D map with slam_toolbox on the L2 scan + Point-LIO odometry.

Drive around (teleop), then save:
  ros2 run nav2_map_server map_saver_cli -f ~/household_maps/flat
(also serialise the pose graph from the slam_toolbox RViz panel if you want to extend the map later)
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory('household_navigation'), 'config', 'slam_toolbox_mapping.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('slam_params', default_value=cfg),
        Node(package='slam_toolbox', executable='async_slam_toolbox_node', name='slam_toolbox',
             output='screen', parameters=[LaunchConfiguration('slam_params')]),
    ])

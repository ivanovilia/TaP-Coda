"""Mission BT. sim:=true also starts fake action servers (no robot needed)."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory('household_bt'), 'config', 'mission.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('params', default_value=cfg),
        DeclareLaunchArgument('locations', default_value='~/household_maps/locations.yaml'),
        DeclareLaunchArgument('sim', default_value='false'),
        Node(package='household_bt', executable='mission_bt', name='mission_bt', output='screen',
             parameters=[LaunchConfiguration('params'), {'locations_file': LaunchConfiguration('locations')}]),
        Node(package='household_bt', executable='fake_servers', name='fake_servers', output='screen',
             condition=IfCondition(LaunchConfiguration('sim'))),
    ])

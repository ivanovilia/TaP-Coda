"""Walk a saved map with a dome-forward L2 and exercise the mission tree."""
import math
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _nodes(context):
    def value(name):
        return LaunchConfiguration(name).perform(context)

    room = Path(value('room')).expanduser().resolve()
    map_yaml, places = room / 'flat.yaml', room / 'locations.yaml'
    for path in (map_yaml, places):
        if not path.is_file():
            raise RuntimeError(f'Missing {path}. Generate the map and save its POIs first.')
    height = float(value('height'))
    if not math.isfinite(height) or height <= 0:
        raise ValueError('height must be the lidar height above the floor in metres')
    nav = Path(get_package_share_directory('household_navigation'))
    bringup = Path(get_package_share_directory('household_bringup'))
    mission = Path(get_package_share_directory('household_bt'))
    cfg = str(nav / 'config' / 'nav2_common.yaml')

    def static_tf(parent, child, *args):
        return Node(package='tf2_ros', executable='static_transform_publisher', name='tf_' + child,
                    arguments=['--frame-id', parent, '--child-frame-id', child, *args])

    return [
        # Inverse of the SDK's fixed IMU -> lidar translation (axes are parallel).
        static_tf('unilidar_lidar', 'unilidar_imu',
                  '--x', '-0.007698', '--y', '-0.014655', '--z', '0.00667'),
        # The SDK launch also opens its own RViz. Use its Ethernet settings directly.
        Node(package='unitree_lidar_ros2', executable='unitree_lidar_ros2_node',
             condition=IfCondition(LaunchConfiguration('start_lidar')),
             # The SDK broadcasts imu_initial -> imu -> lidar on every IMU packet.
             # Keep those transforms off the map/odom tracking tree.
             remappings=[('/tf', '/handheld/sdk_tf')],
             parameters=[{'initialize_type': 2, 'lidar_ip': '192.168.1.62', 'local_ip': '192.168.1.2',
                          'use_system_timestamp': True, 'range_max': 100.0}]),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(nav / 'launch' / 'lidar_odometry.launch.py')),
                                 launch_arguments={'start_lidar': 'false', 'start_lio': value('start_lio'),
                                                   'rviz': 'false', 'handheld_height': str(height)}.items()),
        Node(package='nav2_map_server', executable='map_server', name='map_server',
             parameters=[cfg, {'yaml_filename': str(map_yaml)}]),
        Node(package='nav2_amcl', executable='amcl', name='amcl', parameters=[cfg]),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager', name='localization_manager',
             parameters=[{'autostart': True, 'node_names': ['map_server', 'amcl']}]),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(mission / 'launch' / 'mission.launch.py')),
                                 launch_arguments={'locations': str(places), 'sim': 'false'}.items()),
        Node(package='household_bt', executable='fake_servers', output='screen',
             parameters=[{'walk_to_goals': True}]),
        Node(package='household_bringup', executable='handheld_markers',
             parameters=[{'locations_file': str(places)}]),
        Node(package='rviz2', executable='rviz2', arguments=['-d', str(bringup / 'config' / 'handheld.rviz')],
             condition=IfCondition(LaunchConfiguration('show_view'))),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('room', description='Directory containing flat.yaml and locations.yaml'),
        DeclareLaunchArgument('height', default_value='1.0'),
        DeclareLaunchArgument('start_lidar', default_value='true'),
        DeclareLaunchArgument('start_lio', default_value='true'),
        DeclareLaunchArgument('show_view', default_value='true'),
        OpaqueFunction(function=_nodes),
    ])

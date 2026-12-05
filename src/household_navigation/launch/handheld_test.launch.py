"""Navigation bench test WITHOUT the robot: laptop + Unitree L2 carried by hand.

Point-LIO gives the odometry (no wheels), the 3D cloud is sliced into a level
2D scan, and the saved map is used to localise; POIs are drawn and announced
when you reach them, and you can ask the planner for a path to any POI.

ros2 launch household_navigation handheld_test.launch.py map:=~/household_maps/flat.yaml
  localization:=amcl   AMCL on the saved map (default): what the robot will do
  localization:=slam   slam_toolbox builds a new 2D map live (no saved map needed)
  localization:=none   saved map + raw Point-LIO only (map = odom): shows pure LIO drift
  plan:=true           planner_server: "ros2 topic pub -1 /poi/goto std_msgs/String '{data: sorting table}'"
  hold_height:=0.2     how high you hold the lidar above the floor (m)
  lidar_frame:=unilidar_lidar   frame_id of the cloud topic
Start where the map recording started, dome forward, and hold still for 2 s.
"""
import os
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch_ros.actions import Node
from launch.substitutions import LaunchConfiguration

sys.path.insert(0, os.path.dirname(__file__))
from _util import include_if_available  # noqa: E402


def _nodes(context):
    lc = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    share = get_package_share_directory('household_navigation')
    cfg = lambda f: os.path.join(share, 'config', f)  # noqa: E731
    handheld = cfg('handheld.yaml')
    nav_files = [cfg('nav2_common.yaml'), handheld]
    map_yaml = os.path.expanduser(lc('map'))
    mode = lc('localization')
    out = []

    if lc('start_lidar') == 'true':
        out.append(include_if_available(lc('lidar_pkg'), lc('lidar_launch'),
                                        'build unilidar_sdk2/unitree_lidar_ros2 in this workspace'))
    if lc('start_lio') == 'true':
        out.append(include_if_available(lc('lio_pkg'), lc('lio_launch'),
                                        'build your Point-LIO ROS 2 package, or start it yourself and pass start_lio:=false'))

    out += [
        Node(package='household_navigation', executable='lio_odom_bridge', name='lio_odom_bridge', output='screen',
             parameters=[cfg('lidar.yaml'), handheld,
                         {'hold_height': float(lc('hold_height')), 'body_tf_child': lc('lidar_frame'),
                          'imu_topic': lc('imu_topic')}]),
        Node(package='pointcloud_to_laserscan', executable='pointcloud_to_laserscan_node',
             name='pointcloud_to_laserscan', output='screen', parameters=[cfg('lidar.yaml')],
             remappings=[('cloud_in', lc('cloud_topic')), ('scan', '/scan')]),
    ]

    managed = []
    if mode in ('amcl', 'none'):
        if not os.path.exists(map_yaml):
            out.append(LogInfo(msg=f'[handheld_test] map {map_yaml} not found: record one (record_rooms.sh) '
                                   'or use localization:=slam'))
        out.append(Node(package='nav2_map_server', executable='map_server', name='map_server', output='screen',
                        parameters=nav_files + [{'yaml_filename': map_yaml}]))
        managed.append('map_server')
    if mode == 'amcl':
        out.append(Node(package='nav2_amcl', executable='amcl', name='amcl', output='screen', parameters=nav_files))
        managed.append('amcl')
    elif mode == 'none':
        out.append(Node(package='tf2_ros', executable='static_transform_publisher', name='map_to_odom',
                        arguments=['--frame-id', 'map', '--child-frame-id', 'odom']))
    elif mode == 'slam':
        out.append(Node(package='slam_toolbox', executable='async_slam_toolbox_node', name='slam_toolbox',
                        output='screen', parameters=[cfg('slam_toolbox_mapping.yaml')]))
    else:
        raise RuntimeError(f'localization must be amcl | slam | none, not {mode}')

    if lc('plan') == 'true':
        out.append(Node(package='nav2_planner', executable='planner_server', name='planner_server', output='screen',
                        parameters=nav_files))
        managed.append('planner_server')
    if managed:
        out.append(Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
                        name='lifecycle_manager_handheld', output='screen',
                        parameters=[{'autostart': True, 'node_names': managed}]))

    out.append(Node(package='household_navigation', executable='poi_monitor', name='poi_monitor', output='screen',
                    parameters=[{'map_yaml': map_yaml, 'locations_file': lc('locations'),
                                 'enter_radius': float(lc('poi_radius'))}]))
    if lc('rviz') == 'true':
        out.append(Node(package='rviz2', executable='rviz2', arguments=['-d', cfg('handheld.rviz')]))
    return out


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('map', default_value='~/household_maps/flat.yaml'),
        DeclareLaunchArgument('locations', default_value='', description='default: locations.yaml next to the map'),
        DeclareLaunchArgument('localization', default_value='amcl', description='amcl | slam | none'),
        DeclareLaunchArgument('plan', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('hold_height', default_value='0.20'),
        DeclareLaunchArgument('poi_radius', default_value='0.6'),
        DeclareLaunchArgument('lidar_frame', default_value='unilidar_lidar'),
        DeclareLaunchArgument('cloud_topic', default_value='/unilidar/cloud'),
        DeclareLaunchArgument('imu_topic', default_value='/unilidar/imu'),
        DeclareLaunchArgument('start_lidar', default_value='true'),
        DeclareLaunchArgument('start_lio', default_value='true'),
        DeclareLaunchArgument('lidar_pkg', default_value='unitree_lidar_ros2'),
        DeclareLaunchArgument('lidar_launch', default_value='launch.py'),
        DeclareLaunchArgument('lio_pkg', default_value='point_lio'),
        DeclareLaunchArgument('lio_launch', default_value='mapping_unilidar_l2.launch.py'),
        OpaqueFunction(function=_nodes),
    ])

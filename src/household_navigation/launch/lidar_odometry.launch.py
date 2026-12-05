"""Unitree L2 driver + Point-LIO + LIO->odom bridge + 3D->2D scan.

ros2 launch household_navigation lidar_odometry.launch.py
  start_lidar:=false / start_lio:=false   if you start them yourself
  lidar_pkg / lidar_launch / lio_pkg / lio_launch   to match your packages
"""
import math
import os
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

sys.path.insert(0, os.path.dirname(__file__))
from _util import include_if_available  # noqa: E402


def _sensors(context):
    lc = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    out = []
    if lc('start_lidar') == 'true' and lc('lidar_pkg') == 'unitree_lidar_ros2' and not lc('lidar_launch'):
        # The SDK demo broadcasts IMU -> lidar on /tf, conflicting with the chassis mounts.
        out.append(Node(package='unitree_lidar_ros2', executable='unitree_lidar_ros2_node',
                        name='unitree_lidar_ros2_node', output='screen',
                        parameters=[{'initialize_type': 2, 'local_ip': lc('local_ip'),
                                     'lidar_ip': lc('lidar_ip'), 'range_max': 100.0}],
                        remappings=[('/tf', '/unilidar/sdk_tf')]))
    elif lc('start_lidar') == 'true':
        out.append(include_if_available(lc('lidar_pkg'), lc('lidar_launch') or 'launch.py',
                                        'build unilidar_sdk2/unitree_lidar_ros2 in this workspace'))
    fusion = lc('use_ekf') == 'true'
    odom_only = fusion or lc('lio_for_odom_only') == 'true'
    if odom_only and lc('start_lio') == 'true':
        l2 = os.path.join(get_package_share_directory('point_lio'), 'config', 'unilidar_l2.yaml')
        out.append(Node(package='point_lio', executable='pointlio_mapping', name='laserMapping',
                        output='screen', parameters=[l2, {
                            'use_imu_as_input': False, 'prop_at_freq_of_imu': True,
                            'init_map_size': 10, 'point_filter_num': 1,
                            'filter_size_surf': 0.1, 'filter_size_map': 0.1,
                            'cube_side_length': 1000.0, 'space_down_sample': True,
                            'odometry.publish_odometry_without_downsample': False,
                            'pcd_save.pcd_save_en': False, 'publish.path_en': False,
                            'publish.scan_publish_en': False}],
                        remappings=[('/tf', '/point_lio/tf')]))
    elif lc('start_lio') == 'true':
        out.append(include_if_available(lc('lio_pkg'), lc('lio_launch'),
                                        'build your Point-LIO ROS 2 package (the one that works with the L2) '
                                        'in this workspace, or start it yourself and pass start_lio:=false'))
    if lc('start_odom_bridge') == 'true':
        params = [lc('params'), {'handheld_height': float(lc('handheld_height'))}]
        if fusion:
            params.append({'publish_tf': False, 'output_topic': '/lio_odom'})
        out.append(Node(package='household_navigation', executable='lio_odom_bridge',
                        name='lio_odom_bridge', output='screen', parameters=params))
    if fusion:
        ekf_name = 'ekf_f767_visual.yaml' if lc('use_visual_yaw') == 'true' else 'ekf_f767.yaml'
        cfg = os.path.join(get_package_share_directory('household_navigation'), 'config', ekf_name)
        out.append(Node(package='robot_localization', executable='ekf_node', name='base_ekf',
                        parameters=[cfg], output='screen', remappings=[('odometry/filtered', '/odom')]))
    scan_params = [lc('params')]
    if lc('scan_band'):
        try:
            lower, upper = map(float, lc('scan_band').split(','))
        except ValueError as exc:
            raise ValueError('scan_band needs two comma-separated heights in metres') from exc
        if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
            raise ValueError('scan_band needs finite heights with lower < upper')
        scan_params.append({'min_height': lower, 'max_height': upper})
    out.append(Node(package='pointcloud_to_laserscan', executable='pointcloud_to_laserscan_node',
                    name='pointcloud_to_laserscan', output='screen', parameters=scan_params,
                    remappings=[('cloud_in', lc('cloud_topic')), ('scan', '/scan')]))
    return out


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory('household_navigation'), 'config', 'lidar.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('lio_for_odom_only', default_value='false',
                              description='Use the L2 odometry-only output profile without the vendor visualization'),
        DeclareLaunchArgument('use_ekf', default_value='false'),
        DeclareLaunchArgument('use_visual_yaw', default_value='false',
                              description='Fuse /visual_yaw/imu into base_ekf (uses ekf_f767_visual.yaml)'),
        DeclareLaunchArgument('scan_band', default_value='',
                              description='Optional /scan height limits in metres, e.g. 0.12,0.60'),
        DeclareLaunchArgument('params', default_value=cfg),
        DeclareLaunchArgument('handheld_height', default_value='0.0'),
        DeclareLaunchArgument('start_lidar', default_value='true'),
        DeclareLaunchArgument('start_lio', default_value='true'),
        DeclareLaunchArgument('start_odom_bridge', default_value='true'),
        DeclareLaunchArgument('lidar_pkg', default_value='unitree_lidar_ros2'),
        DeclareLaunchArgument('lidar_launch', default_value='', description='Optional custom lidar launch file'),
        DeclareLaunchArgument('local_ip', default_value='192.168.1.2'),
        DeclareLaunchArgument('lidar_ip', default_value='192.168.1.62'),
        DeclareLaunchArgument('lio_pkg', default_value='point_lio'),
        DeclareLaunchArgument('lio_launch', default_value='mapping_unilidar_l2.launch.py'),
        DeclareLaunchArgument('cloud_topic', default_value='/unilidar/cloud'),
        OpaqueFunction(function=_sensors),
    ])

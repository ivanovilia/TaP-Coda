"""RTAB-Map RGB-D + 2D LiDAR SLAM / Localization for the F767 household robot.

Subscribes to the existing EKF /odom, Unitree L2 /scan, and top RealSense D435 RGB-D streams
and publishes Nav2-compatible /map + map->odom TF (plus /rtabmap/cloud_map for 3D viewing).

Examples:
    # Mapping (fresh database):
    ros2 launch household_navigation rtabmap.launch.py delete_db:=true viz:=true

    # Localization on a saved map:
    ros2 launch household_navigation rtabmap.launch.py localization:=true database_path:=~/household_maps/rtabmap.db

    # Fuse both /scan and arm-masked D435 depth into the 2D /map occupancy grid:
    ros2 launch household_navigation rtabmap.launch.py grid_sensor:=2 arm_bottom_crop:=0.30
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _nodes(context):
    lc = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    params_file = lc('params')
    localization = lc('localization') == 'true'
    delete_db = lc('delete_db') == 'true'
    db_path = os.path.expanduser(lc('database_path'))
    os.makedirs(os.path.dirname(db_path) or '.', exist_ok=True)

    crop = float(lc('arm_bottom_crop'))
    if not (0.0 <= crop < 0.7):
        raise ValueError(f'arm_bottom_crop must be in [0.0, 0.7), got {crop}')
    roi_str = f'0.0 0.0 0.0 {crop:.2f}'
    min_depth_str = f'{float(lc("min_depth")):.2f}'
    grid_sensor_str = str(int(lc('grid_sensor')))

    rtabmap_overrides = {
        'database_path': db_path,
        'Mem/IncrementalMemory': 'false' if localization else 'true',
        'Mem/InitWMWithAllNodes': 'true' if localization else 'false',
        'Kp/RoiRatios': roi_str,
        'Vis/RoiRatios': roi_str,
        'Grid/DepthRoiRatios': roi_str,
        'Kp/MinDepth': min_depth_str,
        'Vis/MinDepth': min_depth_str,
        'Grid/RangeMin': min_depth_str,
        'Grid/Sensor': grid_sensor_str,
    }

    rtabmap_args = ['--delete_db_on_start'] if (delete_db and not localization) else []

    out = [
        Node(
            package='rtabmap_sync',
            executable='rgbd_sync',
            name='rgbd_sync',
            namespace='rtabmap',
            output='screen',
            parameters=[params_file],
            remappings=[
                ('rgb/image', lc('rgb_topic')),
                ('depth/image', lc('depth_topic')),
                ('rgb/camera_info', lc('camera_info_topic')),
                ('rgbd_image', 'rgbd_image'),
            ],
        ),
        Node(
            package='rtabmap_slam',
            executable='rtabmap',
            name='rtabmap',
            namespace='rtabmap',
            output='screen',
            parameters=[params_file, rtabmap_overrides],
            remappings=[
                ('rgbd_image', 'rgbd_image'),
                ('scan', lc('scan_topic')),
                ('odom', lc('odom_topic')),
                ('map', '/map'),
            ],
            arguments=rtabmap_args,
        ),
    ]

    if lc('viz') == 'true':
        out.append(
            Node(
                package='rtabmap_viz',
                executable='rtabmap_viz',
                name='rtabmap_viz',
                namespace='rtabmap',
                output='screen',
                parameters=[
                    {
                        'frame_id': 'base_footprint',
                        'odom_frame_id': 'odom',
                        'subscribe_depth': False,
                        'subscribe_rgb': False,
                        'subscribe_rgbd': True,
                        'subscribe_scan': True,
                        'subscribe_odom_info': False,
                        'approx_sync': True,
                        'wait_for_transform': 0.5,
                    }
                ],
                remappings=[
                    ('rgbd_image', 'rgbd_image'),
                    ('scan', lc('scan_topic')),
                    ('odom', lc('odom_topic')),
                ],
            )
        )

    return out


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory('household_navigation'), 'config', 'rtabmap.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('params', default_value=cfg),
        DeclareLaunchArgument('localization', default_value='false',
                              description='false: SLAM mapping, true: localization on saved database_path'),
        DeclareLaunchArgument('database_path', default_value='~/household_maps/rtabmap.db'),
        DeclareLaunchArgument('delete_db', default_value='false',
                              description='Delete existing RTAB-Map database on start (mapping mode only)'),
        DeclareLaunchArgument('arm_bottom_crop', default_value='0.25',
                              description='Fraction of bottom image height cropped out to exclude robot arms/hands'),
        DeclareLaunchArgument('min_depth', default_value='0.80',
                              description='Minimum depth (m) from camera to accept visual features and grid points'),
        DeclareLaunchArgument('grid_sensor', default_value='0', choices=['0', '1', '2'],
                              description='Occupancy grid source: 0=/scan only, 1=depth only, 2=both'),
        DeclareLaunchArgument('viz', default_value='false', description='Launch rtabmap_viz GUI'),
        DeclareLaunchArgument('rgb_topic', default_value='/camera/color/image_raw'),
        DeclareLaunchArgument('depth_topic', default_value='/camera/aligned_depth_to_color/image_raw'),
        DeclareLaunchArgument('camera_info_topic', default_value='/camera/color/camera_info'),
        DeclareLaunchArgument('scan_topic', default_value='/scan'),
        DeclareLaunchArgument('odom_topic', default_value='/odom'),
        OpaqueFunction(function=_nodes),
    ])

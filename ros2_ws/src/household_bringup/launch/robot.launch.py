"""Everything for the base, in one command.

  mode:=mapping     description + swerve driver + L2/Point-LIO + slam_toolbox (drive with teleop, save map)
  mode:=navigation  ... + map_server/AMCL + Nav2
  mode:=slam_nav    ... + slam_toolbox + Nav2 without AMCL (explore while mapping)
  bt:=true          also start the mission behavior tree
  base_profile:=f767    NUCLEO-F767ZI, v2, fused odometry and bundled map
  base_profile:=legacy  previous base, LIO and ~/household_maps/flat.yaml
  controller:=demo|omni
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _inc(pkg, name, **args):
    path = os.path.join(get_package_share_directory(pkg), 'launch', name)
    return GroupAction([IncludeLaunchDescription(PythonLaunchDescriptionSource(path), launch_arguments=args.items())])


def _setup(context):
    lc = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    mode = lc('mode')
    if mode not in ('mapping', 'navigation', 'slam_nav', 'base'):
        raise RuntimeError(f'unknown mode {mode}')
    f767 = lc('base_profile') == 'f767'
    source = lc('odometry')
    if source == 'auto':
        source = ('wheel' if mode == 'base' else 'ekf') if f767 else 'lio'
    if source == 'ekf' and (not f767 or mode == 'base' or lc('protocol') == 'v1'):
        raise RuntimeError('EKF requires the F767 v2 base with navigation or mapping sensors')
    wheel_odom = source == 'wheel'
    out = [
        _inc('household_bringup', 'description.launch.py', robot_config=lc('robot_config')),
        _inc('household_base', 'base.launch.py', profile=lc('base_profile'), protocol=lc('protocol'),
             extra_params=lc('base_params'), port=lc('base_port'), wheel_odom=str(wheel_odom).lower(),
             dry_run=lc('dry_run'), lift=lc('lift')),
    ]
    if mode == 'base':
        return out
    use_rtabmap = lc('slam') == 'rtabmap'
    out.append(_inc('household_navigation', 'lidar_odometry.launch.py',
                    start_lidar=lc('start_lidar'), start_lio='false' if wheel_odom else lc('start_lio'),
                    scan_band=lc('scan_band') or ('0.12,0.60' if f767 else ''),
                    lio_for_odom_only=str(f767 and source == 'lio').lower(),
                    use_ekf=str(source == 'ekf').lower(),
                    use_visual_yaw=lc('use_visual_yaw'),
                    start_odom_bridge=str(not wheel_odom).lower()))
    if lc('use_visual_yaw') == 'true' and lc('start_visual_yaw') == 'true':
        out.append(_inc('household_navigation', 'realsense_visual_yaw.launch.py', publish_camera_tf='false'))
    elif use_rtabmap and lc('start_visual_yaw') == 'true':
        out.append(_inc('household_navigation', 'realsense_visual_yaw.launch.py',
                        publish_camera_tf='false', start_yolo='false', start_visual_odom='false'))
    if use_rtabmap:
        out.append(_inc('household_navigation', 'rtabmap.launch.py',
                        localization='true' if mode == 'navigation' else 'false',
                        database_path=lc('rtabmap_db'),
                        delete_db=lc('rtabmap_delete_db'),
                        arm_bottom_crop=lc('arm_bottom_crop'),
                        grid_sensor=lc('rtabmap_grid_sensor'),
                        viz=lc('rtabmap_viz')))
    elif mode in ('mapping', 'slam_nav'):
        out.append(_inc('household_navigation', 'mapping.launch.py'))
    if mode in ('navigation', 'slam_nav'):
        default_map = (os.path.join(get_package_share_directory('household_bringup'), 'maps', 'flat.yaml')
                       if f767 else '~/household_maps/flat.yaml')
        # F767 robot: the 0.12-0.60 m band (floor bumps below, arms above) is the default for the local
        # costmap and, above, for /scan (AMCL, global costmap, slam_toolbox), so the arms stay out of both.
        band = ('0.12', '0.60') if f767 else ('', '')
        out.append(_inc('household_navigation', 'navigation.launch.py', map=lc('map') or default_map,
                        extra_params=lc('nav_params'), controller=lc('controller'), recovery=lc('recovery'),
                        min_height=lc('min_height') or band[0], max_height=lc('max_height') or band[1],
                        footprint=lc('footprint'), footprint_padding=lc('footprint_padding'),
                        initial_pose_from_rviz=str(source in ('wheel', 'ekf')).lower(),
                        localization='true' if (mode == 'navigation' and not use_rtabmap) else 'false'))
    if lc('bt') == 'true':
        out.append(_inc('household_bt', 'mission.launch.py', locations=lc('locations')))
    if lc('rviz') == 'true':
        software = lc('rviz_renderer') == 'software' or (lc('rviz_renderer') == 'auto' and f767)
        env = {'LIBGL_ALWAYS_SOFTWARE': '1', '__GLX_VENDOR_LIBRARY_NAME': 'mesa'} if software else {}
        out.append(Node(package='rviz2', executable='rviz2', additional_env=env, arguments=['-d', os.path.join(
            get_package_share_directory('household_bringup'), 'config', 'nav.rviz')]))
    return out


def generate_launch_description():
    robot_cfg = os.path.join(get_package_share_directory('household_bringup'), 'config', 'robot.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('mode', default_value='navigation'),
        DeclareLaunchArgument('base_profile', default_value='legacy', choices=['legacy', 'f767']),
        DeclareLaunchArgument('protocol', default_value='', choices=['', 'v1', 'v2'],
                              description='Empty selects the protocol for the base profile'),
        DeclareLaunchArgument('base_port', default_value='', description='Override the serial port selected by the base profile'),
        DeclareLaunchArgument('base_params', default_value='', description='Additional base calibration YAML'),
        DeclareLaunchArgument('robot_config', default_value=robot_cfg, description='Chassis and lidar mounts YAML'),
        DeclareLaunchArgument('odometry', default_value='auto', choices=['auto', 'wheel', 'lio', 'ekf']),
        DeclareLaunchArgument('dry_run', default_value='false'),
        DeclareLaunchArgument('lift', default_value='false'),
        DeclareLaunchArgument('start_lidar', default_value='true'),
        DeclareLaunchArgument('start_lio', default_value='true'),
        DeclareLaunchArgument('use_visual_yaw', default_value='false',
                              description='Fuse top RealSense visual yaw into EKF (ekf_f767_visual.yaml)'),
        DeclareLaunchArgument('start_visual_yaw', default_value='true',
                              description='Start RealSense + YOLO + visual_yaw_odom when use_visual_yaw or slam:=rtabmap is enabled'),
        DeclareLaunchArgument('slam', default_value='slam_toolbox', choices=['slam_toolbox', 'rtabmap'],
                              description='SLAM/localization backend: slam_toolbox (2D scan) or rtabmap (RGB-D + scan)'),
        DeclareLaunchArgument('rtabmap_db', default_value='~/household_maps/rtabmap.db',
                              description='RTAB-Map database path (used when slam:=rtabmap)'),
        DeclareLaunchArgument('rtabmap_delete_db', default_value='false',
                              description='Reset RTAB-Map database on start in mapping/slam_nav mode'),
        DeclareLaunchArgument('rtabmap_grid_sensor', default_value='0', choices=['0', '1', '2'],
                              description='RTAB-Map 2D grid source: 0=/scan, 1=depth, 2=both'),
        DeclareLaunchArgument('arm_bottom_crop', default_value='0.25',
                              description='Bottom image fraction cropped out in RTAB-Map to exclude robot arms/hands'),
        DeclareLaunchArgument('rtabmap_viz', default_value='false',
                              description='Launch rtabmap_viz GUI when slam:=rtabmap'),
        DeclareLaunchArgument('map', default_value='', description='Empty selects the map for the base profile'),
        DeclareLaunchArgument('controller', default_value='demo'),
        DeclareLaunchArgument('scan_band', default_value='',
                              description='/scan height limits in metres, e.g. 0.12,0.60 (empty: 0.12,0.60 for f767, '
                                          'lidar.yaml 0.08-1.60 legacy)'),
        DeclareLaunchArgument('min_height', default_value='',
                              description='Local obstacle band bottom in metres (empty: 0.12 for f767, 0.06 legacy)'),
        DeclareLaunchArgument('max_height', default_value='',
                              description='Local obstacle band top in metres (empty: 0.60 for f767, 1.6 legacy)'),
        DeclareLaunchArgument('footprint', default_value='',
                              description='Optional Nav2 footprint polygon override for both costmaps'),
        DeclareLaunchArgument('footprint_padding', default_value='',
                              description='Optional Nav2 uniform footprint padding in metres (default from nav2_common.yaml: 0.05)'),
        DeclareLaunchArgument('nav_params', default_value='',
                              description='Optional Nav2 override YAMLs, comma-separated (e.g. nav2_slow.yaml)'),
        DeclareLaunchArgument('recovery', default_value='tight', choices=['tight', 'no_backup']),
        DeclareLaunchArgument('bt', default_value='false'),
        DeclareLaunchArgument('locations', default_value='~/household_maps/locations.yaml'),
        DeclareLaunchArgument('rviz', default_value='false'),
        DeclareLaunchArgument('rviz_renderer', default_value='auto', choices=['auto', 'native', 'software'],
                              description='auto selects Mesa software rendering for the F767 profile'),
        OpaqueFunction(function=_setup),
    ])

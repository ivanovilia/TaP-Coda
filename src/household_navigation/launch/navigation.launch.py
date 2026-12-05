"""Nav2 on a saved map: map_server + AMCL + planner/controller/behaviors/bt_navigator.

ros2 launch household_navigation navigation.launch.py map:=~/household_maps/flat.yaml controller:=demo|omni
Parameters are layered: nav2_common.yaml, then nav2_controller_<controller>.yaml, then `extra_params`.
"""
import os
import tempfile
from decimal import Decimal, InvalidOperation
from pathlib import Path

import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from nav2_common.launch import RewrittenYaml

NAV_NODES = ['controller_server', 'smoother_server', 'planner_server', 'behavior_server',
             'bt_navigator', 'waypoint_follower', 'velocity_smoother']
# Nav2 default is 4 s. On the F767 laptop, map_server missed it twice on 2026-11-29 while
# Point-LIO and software-rendered RViz were starting, and localization aborted.
BOND_TIMEOUT_S = 10.0


def _map_path(filename):
    path = Path(filename).expanduser().absolute()
    try:
        metadata = yaml.safe_load(path.read_text())
        image = path.parent / metadata['image']
        with image.open('rb') as stream:
            if not stream.read(1):
                raise ValueError(f'empty map image {image}')
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        raise RuntimeError(f'Cannot load map {path}: {exc}') from exc
    return str(path)


def _nodes(context):
    share = get_package_share_directory('household_navigation')
    lc = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    files = [os.path.join(share, 'config', 'nav2_common.yaml'),
             os.path.join(share, 'config', f'nav2_controller_{lc("controller")}.yaml')]
    if lc('localization') != 'true':
        # SLAM: the map only covers what the forward L2 has seen, often not the robot's own cell
        files.append(os.path.join(share, 'config', 'nav2_slam_nav.yaml'))
    # extra_params: one or more override YAMLs, comma-separated, applied in order
    files += [os.path.expanduser(f.strip()) for f in lc('extra_params').split(',') if f.strip()]
    fp_override = {}
    if lc('footprint').strip():
        fp_raw = lc('footprint').strip()
        try:
            pts = yaml.safe_load(fp_raw)
            if not isinstance(pts, list) or len(pts) < 3 or not all(
                isinstance(p, list) and len(p) == 2 and all(isinstance(v, (int, float)) for v in p) for p in pts
            ):
                raise ValueError('must be a polygon list of >=3 [x, y] pairs')
        except Exception as exc:
            raise ValueError(f'Invalid footprint {fp_raw!r}: {exc}') from exc
        fp_override['footprint'] = fp_raw
    if lc('footprint_padding').strip():
        try:
            pad = float(lc('footprint_padding'))
        except ValueError as exc:
            raise ValueError('footprint_padding must be a number in metres') from exc
        if not (0.0 <= pad <= 0.50):
            raise ValueError(f'Expected 0.0 <= footprint_padding <= 0.50 m (got {pad})')
        fp_override['footprint_padding'] = pad
    if fp_override:
        fp_doc = {
            'local_costmap': {'local_costmap': {'ros__parameters': dict(fp_override)}},
            'global_costmap': {'global_costmap': {'ros__parameters': dict(fp_override)}},
        }
        tmp = tempfile.NamedTemporaryFile(mode='w', prefix='nav2_footprint_', suffix='.yaml', delete=False)
        yaml.safe_dump(fp_doc, tmp, sort_keys=False)
        tmp.close()
        files.append(tmp.name)
    controller_files = list(files)
    if lc('min_height') or lc('max_height'):
        trial = os.path.join(share, 'config', 'local_height_trial.yaml')
        with open(trial) as stream:
            band = yaml.safe_load(stream)['local_costmap']['local_costmap']['ros__parameters']['voxel_layer']['lidar']
        try:
            lower = Decimal(lc('min_height') or str(band['min_obstacle_height']))
            upper = Decimal(lc('max_height') or str(band['max_obstacle_height']))
        except InvalidOperation as exc:
            raise ValueError('Height limits must be numbers in metres') from exc
        if not (lower.is_finite() and upper.is_finite() and 0 <= lower < upper <= 1.6):
            raise ValueError('Expected 0 <= min_height < max_height <= 1.6 m (local voxel grid)')
        # Include a decimal point so RewrittenYaml emits ROS double parameters even for whole metres.
        rewrites = {}
        for key, value in [('min_obstacle_height', lower), ('max_obstacle_height', upper)]:
            number = format(value, 'f')
            rewrites[key] = number if '.' in number else number + '.0'
        controller_files.append(RewrittenYaml(source_file=trial, param_rewrites=rewrites, convert_types=True))
    bt_xml = os.path.join(share, 'config', f'navigate_to_pose_{lc("recovery")}.xml')
    common = {'use_sim_time': lc('use_sim_time') == 'true'}
    out = []
    if lc('localization') == 'true':
        map_yaml = _map_path(lc('map'))
        amcl_params = files + [common]
        if lc('initial_pose_from_rviz') == 'true':
            amcl_params.append({'set_initial_pose': False})
        out += [
            Node(package='nav2_map_server', executable='map_server', name='map_server', output='screen',
                 parameters=files + [common, {'yaml_filename': map_yaml}]),
            Node(package='nav2_amcl', executable='amcl', name='amcl', output='screen',
                 parameters=amcl_params),
            Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
                 name='lifecycle_manager_localization', output='screen',
                 parameters=[common, {'autostart': True, 'node_names': ['map_server', 'amcl'],
                                         'bond_timeout': BOND_TIMEOUT_S}]),
        ]
    out += [
        Node(package='nav2_controller', executable='controller_server', name='controller_server', output='screen',
             parameters=controller_files + [common], remappings=[('cmd_vel', 'cmd_vel_nav')]),
        Node(package='nav2_smoother', executable='smoother_server', name='smoother_server', output='screen',
             parameters=files + [common]),
        Node(package='nav2_planner', executable='planner_server', name='planner_server', output='screen',
             parameters=files + [common]),
        Node(package='nav2_behaviors', executable='behavior_server', name='behavior_server', output='screen',
             parameters=controller_files + [common], remappings=[('cmd_vel', 'cmd_vel_nav')]),
        Node(package='nav2_bt_navigator', executable='bt_navigator', name='bt_navigator', output='screen',
             parameters=files + [common, {'default_nav_to_pose_bt_xml': bt_xml}]),
        Node(package='nav2_waypoint_follower', executable='waypoint_follower', name='waypoint_follower',
             output='screen', parameters=files + [common]),
        Node(package='nav2_velocity_smoother', executable='velocity_smoother', name='velocity_smoother',
             output='screen', parameters=files + [common],
             remappings=[('cmd_vel', 'cmd_vel_nav'), ('cmd_vel_smoothed', 'cmd_vel')]),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager', name='lifecycle_manager_navigation',
             output='screen', parameters=[common, {'autostart': True, 'node_names': NAV_NODES,
                                                'bond_timeout': BOND_TIMEOUT_S}]),
    ]
    return out


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('map', default_value='~/household_maps/flat.yaml'),
        DeclareLaunchArgument('controller', default_value='demo', description='demo (RPP) | omni (MPPI)'),
        DeclareLaunchArgument('localization', default_value='true',
                              description='false when slam_toolbox provides map->odom'),
        DeclareLaunchArgument('initial_pose_from_rviz', default_value='false'),
        DeclareLaunchArgument('min_height', default_value='', description='Local obstacle band bottom in metres'),
        DeclareLaunchArgument('max_height', default_value='', description='Local obstacle band top in metres'),
        DeclareLaunchArgument('footprint', default_value='',
                              description='Optional Nav2 footprint polygon override, e.g. "[[0.42, 0.21], ...]"'),
        DeclareLaunchArgument('footprint_padding', default_value='',
                              description='Optional uniform footprint padding in metres (empty: nav2_common.yaml 0.05)'),
        DeclareLaunchArgument('extra_params', default_value='', description='Override YAMLs, comma-separated'),
        DeclareLaunchArgument('recovery', default_value='tight', choices=['tight', 'no_backup'],
                              description='tight: clear, wait, back up 7 cm | no_backup: clear and wait only'),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        OpaqueFunction(function=_nodes),
    ])

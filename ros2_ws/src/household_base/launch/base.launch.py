"""Swerve driver (+ optional lift driver)."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _nodes(context):
    lc = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    params = [os.path.expanduser(lc('params'))]
    f767 = lc('profile') == 'f767'
    if f767:
        params.append(os.path.join(get_package_share_directory('household_base'), 'config', 'base_f767.yaml'))
    if lc('extra_params'):
        params.append(os.path.expanduser(lc('extra_params')))
    protocol = lc('protocol') or ('v2' if f767 else 'v1')
    wheel_odom = lc('wheel_odom') == 'true'
    if protocol != 'v2' and (f767 or wheel_odom):
        raise RuntimeError('F767 and measured wheel odometry require protocol:=v2')
    overrides = {'protocol': protocol, 'dry_run': lc('dry_run') == 'true'}
    if wheel_odom:
        overrides.update(publish_odom_tf=True, publish_nav_odom=True)
    if lc('port'):
        overrides['port'] = os.path.expanduser(lc('port'))
    return [
        Node(package='household_base', executable='swerve_driver', name='swerve_driver', output='screen',
             parameters=params + [overrides]),
        Node(package='household_base', executable='lift_driver', name='lift_driver', output='screen',
             parameters=params, condition=IfCondition(LaunchConfiguration('lift'))),
    ]


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory('household_base'), 'config', 'base.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('params', default_value=cfg),
        DeclareLaunchArgument('extra_params', default_value=''),
        DeclareLaunchArgument('profile', default_value='legacy', choices=['legacy', 'f767']),
        DeclareLaunchArgument('protocol', default_value='', choices=['', 'v1', 'v2']),
        DeclareLaunchArgument('port', default_value=''),
        DeclareLaunchArgument('wheel_odom', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('dry_run', default_value='false'),
        DeclareLaunchArgument('lift', default_value='false'),
        OpaqueFunction(function=_nodes),
    ])

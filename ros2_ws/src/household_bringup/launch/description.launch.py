"""robot_state_publisher (torso/arms URDF) + static TFs of the chassis sensors."""
import os

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from household_bringup import mounts


def _nodes(context):
    out = []
    for parent, child, args in mounts.load(os.path.expanduser(LaunchConfiguration('robot_config').perform(context))):
        out.append(Node(package='tf2_ros', executable='static_transform_publisher',
                        name=f'tf_{child}', arguments=args, output='log'))
    try:
        urdf = os.path.join(get_package_share_directory('household_bot_description'),
                            'VLA_Bot_FOR_URDF_V2', 'VLA_Bot_FOR_URDF_V2.urdf')
        with open(urdf) as f:
            desc = f.read()
        out.append(Node(package='robot_state_publisher', executable='robot_state_publisher',
                        parameters=[{'robot_description': desc}], output='log'))
    except (PackageNotFoundError, OSError) as e:
        out.append(LogInfo(msg=f'URDF not found ({e}); only the static sensor TFs are published'))
    return out


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory('household_bringup'), 'config', 'robot.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('robot_config', default_value=cfg),
        OpaqueFunction(function=_nodes),
    ])

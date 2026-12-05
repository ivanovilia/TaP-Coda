import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('koda_wakeword')
    default_params = os.path.join(pkg_share, 'config', 'wakeword_params.yaml')
    default_model = os.path.join(pkg_share, 'models', 'koda.onnx')

    return LaunchDescription([
        DeclareLaunchArgument(
            'params_file',
            default_value=default_params,
            description='Path to the ROS 2 parameters file for koda_wakeword_node',
        ),
        DeclareLaunchArgument(
            'model_path',
            default_value=default_model,
            description='Path to the trained koda.onnx openWakeWord model',
        ),
        DeclareLaunchArgument(
            'threshold',
            default_value='0.5',
            description='Wake word activation threshold [0.0..1.0]',
        ),
        Node(
            package='koda_wakeword',
            executable='wakeword_node',
            name='koda_wakeword_node',
            output='screen',
            parameters=[
                LaunchConfiguration('params_file'),
                {
                    'model_path': LaunchConfiguration('model_path'),
                    'threshold': LaunchConfiguration('threshold'),
                },
            ],
        ),
    ])

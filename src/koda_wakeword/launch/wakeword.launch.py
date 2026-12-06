import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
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
            description='Path to the trained openWakeWord ONNX model for "Coda"',
        ),
        DeclareLaunchArgument(
            'threshold',
            default_value='0.5',
            description='Wake word activation threshold [0.0..1.0]',
        ),
        DeclareLaunchArgument(
            'enable_tts',
            default_value='true',
            description='Launch offline Kokoro-82M TTS speaker node on /koda/say',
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
        Node(
            package='koda_wakeword',
            executable='tts_node',
            name='koda_tts_node',
            output='screen',
            condition=IfCondition(LaunchConfiguration('enable_tts')),
            parameters=[
                {
                    'preset': 'coda_voice',
                    'with_chime': True,
                },
            ],
        ),
    ])

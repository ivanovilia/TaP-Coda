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
            description='Path to parameters file for koda_wakeword_node',
        ),
        DeclareLaunchArgument(
            'model_path',
            default_value=default_model,
            description='Path to openWakeWord ONNX model for "Coda"',
        ),
        DeclareLaunchArgument(
            'threshold',
            default_value='0.5',
            description='Wake word activation threshold [0.0..1.0]',
        ),
        DeclareLaunchArgument(
            'timeout',
            default_value='3.0',
            description='Listening timeout for speech command after "Coda" wake word (sec)',
        ),
        # 1. Wake word ("Coda") + Vosk offline command recognition node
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
                    'command_timeout_sec': LaunchConfiguration('timeout'),
                },
            ],
        ),
        # 2. Mock robot executor (verifies table-clearing states, replies, and cmd_vel stop)
        Node(
            package='koda_wakeword',
            executable='mock_robot_node',
            name='mock_robot_node',
            output='screen',
        ),
        # 3. Offline TTS speaker node (Kokoro-82M int8 + procedural audio cues)
        Node(
            package='koda_wakeword',
            executable='tts_node',
            name='koda_tts_node',
            output='screen',
            parameters=[
                {
                    'preset': 'coda_voice',
                    'with_chime': True,
                },
            ],
        ),
    ])

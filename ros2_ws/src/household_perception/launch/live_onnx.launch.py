"""One-command live segmentation (camera + detector + viewer) on pure ONNX Runtime.

Works on machines without TensorRT installed (uses CUDAExecutionProvider or CPUExecutionProvider).

Examples:
  ros2 launch household_perception live_onnx.launch.py
  ros2 launch household_perception live_onnx.launch.py camera:=6 view:=true
  ros2 launch household_perception live_onnx.launch.py view:=false
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    live_launch = os.path.join(
        get_package_share_directory('household_perception'), 'launch', 'live_detection.launch.py'
    )
    return LaunchDescription([
        DeclareLaunchArgument('camera', default_value='auto'),
        DeclareLaunchArgument('image_topic', default_value=''),
        DeclareLaunchArgument('use_depth', default_value='false'),
        DeclareLaunchArgument('view', default_value='true'),
        DeclareLaunchArgument('model', default_value=''),
        DeclareLaunchArgument('conf', default_value='0.75'),
        DeclareLaunchArgument('iou', default_value='0.45'),
        DeclareLaunchArgument('ignore_classes', default_value='other_vessel,other_vessels'),
        DeclareLaunchArgument('max_fps', default_value='20.0'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(live_launch),
            launch_arguments={
                'backend': 'onnxruntime',
                'camera': LaunchConfiguration('camera'),
                'image_topic': LaunchConfiguration('image_topic'),
                'use_depth': LaunchConfiguration('use_depth'),
                'view': LaunchConfiguration('view'),
                'model': LaunchConfiguration('model'),
                'conf': LaunchConfiguration('conf'),
                'iou': LaunchConfiguration('iou'),
                'ignore_classes': LaunchConfiguration('ignore_classes'),
                'max_fps': LaunchConfiguration('max_fps'),
            }.items(),
        ),
    ])

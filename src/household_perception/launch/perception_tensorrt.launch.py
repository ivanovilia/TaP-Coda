"""Standalone YOLO11m-seg detector node on NVIDIA TensorRT (RTX / Jetson Orin).

Examples:
  ros2 launch household_perception perception_tensorrt.launch.py
  ros2 launch household_perception perception_tensorrt.launch.py image_topic:=/image_raw
  ros2 launch household_perception perception_tensorrt.launch.py use_depth:=true workspace_mb:=512
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    base_launch = os.path.join(
        get_package_share_directory('household_perception'), 'launch', 'perception.launch.py'
    )
    return LaunchDescription([
        DeclareLaunchArgument('params', default_value=''),
        DeclareLaunchArgument('model', default_value=''),
        DeclareLaunchArgument('engine', default_value=''),
        DeclareLaunchArgument('fp16', default_value='true'),
        DeclareLaunchArgument('workspace_mb', default_value='0'),
        DeclareLaunchArgument('device_id', default_value='0'),
        DeclareLaunchArgument('conf', default_value='0.75'),
        DeclareLaunchArgument('iou', default_value='0.45'),
        DeclareLaunchArgument('ignore_classes', default_value='other_vessel,other_vessels'),
        DeclareLaunchArgument('image_topic', default_value='/camera/camera/color/image_raw'),
        DeclareLaunchArgument('depth_topic', default_value='/camera/camera/aligned_depth_to_color/image_raw'),
        DeclareLaunchArgument('camera_info_topic', default_value='/camera/camera/color/camera_info'),
        DeclareLaunchArgument('use_depth', default_value='false'),
        DeclareLaunchArgument('target_frame', default_value='base_footprint'),
        DeclareLaunchArgument('max_fps', default_value='20.0'),
        DeclareLaunchArgument('debug_image', default_value='true'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(base_launch),
            launch_arguments={
                'backend': 'tensorrt',
                'params': LaunchConfiguration('params'),
                'model': LaunchConfiguration('model'),
                'engine': LaunchConfiguration('engine'),
                'fp16': LaunchConfiguration('fp16'),
                'workspace_mb': LaunchConfiguration('workspace_mb'),
                'device_id': LaunchConfiguration('device_id'),
                'conf': LaunchConfiguration('conf'),
                'iou': LaunchConfiguration('iou'),
                'ignore_classes': LaunchConfiguration('ignore_classes'),
                'image_topic': LaunchConfiguration('image_topic'),
                'depth_topic': LaunchConfiguration('depth_topic'),
                'camera_info_topic': LaunchConfiguration('camera_info_topic'),
                'use_depth': LaunchConfiguration('use_depth'),
                'target_frame': LaunchConfiguration('target_frame'),
                'max_fps': LaunchConfiguration('max_fps'),
                'debug_image': LaunchConfiguration('debug_image'),
            }.items(),
        ),
    ])

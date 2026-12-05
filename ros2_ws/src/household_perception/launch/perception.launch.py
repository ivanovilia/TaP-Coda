"""Launch YOLO26s TensorRT detector node (standalone or included from robot.launch.py).

Examples:
  ros2 launch household_perception perception.launch.py
  ros2 launch household_perception perception.launch.py image_topic:=/camera/color/image_raw use_depth:=true
  ros2 launch household_perception perception.launch.py workspace_mb:=256 max_fps:=15.0
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _nodes(context):
    lc = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    share = get_package_share_directory('household_perception')
    cfg = lc('params') or os.path.join(share, 'config', 'yolo26s.yaml')

    ignore_list = [c.strip() for c in lc('ignore_classes').split(',') if c.strip()]
    overrides = {
        'backend': lc('backend'),
        'fp16': lc('fp16') == 'true',
        'workspace_mb': int(lc('workspace_mb')),
        'device_id': int(lc('device_id')),
        'conf_threshold': float(lc('conf')),
        'iou_threshold': float(lc('iou')),
        'ignore_classes': ignore_list or [''],
        'image_topic': lc('image_topic'),
        'depth_topic': lc('depth_topic'),
        'camera_info_topic': lc('camera_info_topic'),
        'use_depth': lc('use_depth') == 'true',
        'target_frame': lc('target_frame'),
        'max_fps': float(lc('max_fps')),
        'publish_debug_image': lc('debug_image') == 'true',
    }
    if lc('model'):
        overrides['model_path'] = os.path.expanduser(lc('model'))
    if lc('engine'):
        overrides['engine_path'] = os.path.expanduser(lc('engine'))

    return [
        Node(
            package='household_perception',
            executable='yolo_detector',
            name='yolo_detector',
            output='screen',
            parameters=[os.path.expanduser(cfg), overrides],
        )
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('params', default_value='', description='Override YAML config path'),
        DeclareLaunchArgument('model', default_value='', description='Override ONNX path (default: bundled yolo11m_seg_6class_v5_aux_fp16.onnx)'),
        DeclareLaunchArgument('engine', default_value='', description='Optional explicit TensorRT .engine path'),
        DeclareLaunchArgument('backend', default_value='auto', choices=['tensorrt', 'onnxruntime', 'auto']),
        DeclareLaunchArgument('fp16', default_value='true'),
        DeclareLaunchArgument('workspace_mb', default_value='0', description='TensorRT workspace MiB (0 = auto by VRAM)'),
        DeclareLaunchArgument('device_id', default_value='0'),
        DeclareLaunchArgument('conf', default_value='0.75'),
        DeclareLaunchArgument('iou', default_value='0.45'),
        DeclareLaunchArgument('ignore_classes', default_value='other_vessel,other_vessels', description='Comma-separated aux classes to exclude'),
        DeclareLaunchArgument('image_topic', default_value='/camera/camera/color/image_raw'),
        DeclareLaunchArgument('depth_topic', default_value='/camera/camera/aligned_depth_to_color/image_raw'),
        DeclareLaunchArgument('camera_info_topic', default_value='/camera/camera/color/camera_info'),
        DeclareLaunchArgument('use_depth', default_value='false'),
        DeclareLaunchArgument('target_frame', default_value='base_footprint'),
        DeclareLaunchArgument('max_fps', default_value='20.0'),
        DeclareLaunchArgument('debug_image', default_value='true'),
        OpaqueFunction(function=_nodes),
    ])

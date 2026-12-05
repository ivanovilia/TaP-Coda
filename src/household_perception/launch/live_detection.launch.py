"""All-in-one launch file for live YOLO11m-seg detection (camera + detector + viewer).

Automatically finds the RGB camera device (prefers Intel RealSense RGB module, then external
USB camera, then /dev/video0), starts the camera publisher, launches yolo_detector (6-class
yolo11m_seg_6class_v5_aux_fp16.onnx, conf=0.75, max_fps=20), and opens rqt_image_view on /perception/debug_image.

Examples:
  # One-command live detection (auto-detects RealSense RGB / USB camera + opens viewer):
  ros2 launch household_perception live_detection.launch.py

  # Headless mode (on robot / over SSH, no GUI window):
  ros2 launch household_perception live_detection.launch.py view:=false

  # Explicit V4L2 device or RealSense ROS 2 driver with aligned depth (3D target_pose):
  ros2 launch household_perception live_detection.launch.py camera:=/dev/video6
  ros2 launch household_perception live_detection.launch.py camera:=realsense use_depth:=true

  # Override confidence / FPS / model:
  ros2 launch household_perception live_detection.launch.py conf:=0.6 max_fps:=20.0
"""

import fcntl
import os
import struct
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

_VIDIOC_ENUM_FMT = 0xC0405602
_V4L2_BUF_TYPE_VIDEO_CAPTURE = 1
_RGB_FOURCCS = {'YUYV', 'MJPG', 'RGB3', 'BGR3', 'UYVY'}


def _probe_v4l2_fourccs(dev: str) -> list[str]:
    fmts: list[str] = []
    try:
        fd = os.open(dev, os.O_RDWR)
    except OSError:
        return fmts
    try:
        idx = 0
        while idx < 32:
            buf = bytearray(64)
            struct.pack_into('II', buf, 0, idx, _V4L2_BUF_TYPE_VIDEO_CAPTURE)
            try:
                fcntl.ioctl(fd, _VIDIOC_ENUM_FMT, buf)
            except OSError:
                break
            fourcc = buf[44:48].decode('ascii', errors='ignore').strip()
            if fourcc:
                fmts.append(fourcc)
            idx += 1
    finally:
        os.close(fd)
    return fmts


def _auto_detect_rgb_device() -> tuple[str, str]:
    """Find best RGB V4L2 device: RealSense RGB > external USB camera > built-in /dev/video0."""
    candidates: list[tuple[int, str, str]] = []
    sys_v4l = Path('/sys/class/video4linux')
    if sys_v4l.is_dir():
        for entry in sorted(sys_v4l.glob('video*'), key=lambda p: int(p.name[5:]) if p.name[5:].isdigit() else 999):
            dev = f'/dev/{entry.name}'
            if not os.path.exists(dev):
                continue
            try:
                name = (entry / 'name').read_text(errors='ignore').strip()
            except OSError:
                name = ''
            fmts = _probe_v4l2_fourccs(dev)
            if not any(f in _RGB_FOURCCS for f in fmts):
                continue
            lname = name.lower()
            if 'realsense' in lname and 'YUYV' in fmts:
                priority = 0  # RealSense RGB module (skips Z16 depth and GREY/Y8I IR)
            elif entry.name != 'video0':
                priority = 1  # External USB RGB camera
            else:
                priority = 2  # Built-in laptop webcam
            candidates.append((priority, dev, name or 'V4L2 camera'))

    if candidates:
        candidates.sort(key=lambda item: item[0])
        _, dev, name = candidates[0]
        return dev, name
    return '/dev/video0', 'default fallback'


def _setup(context):
    lc = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    cam_arg = lc('camera').strip()
    use_depth = lc('use_depth') == 'true'
    view = lc('view') == 'true'
    actions = []

    if cam_arg == 'realsense' or (cam_arg == 'auto' and use_depth):
        rs_launch = os.path.join(get_package_share_directory('realsense2_camera'), 'launch', 'rs_launch.py')
        actions.append(LogInfo(msg='[live_detection] Starting realsense2_camera (aligned depth enabled)'))
        actions.append(
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(rs_launch),
                launch_arguments={'align_depth.enable': 'true'}.items(),
            )
        )
        image_topic = lc('image_topic') or '/camera/camera/color/image_raw'
    elif cam_arg == 'none':
        image_topic = lc('image_topic') or '/camera/camera/color/image_raw'
        actions.append(LogInfo(msg=f'[live_detection] Camera launch disabled; subscribing to {image_topic}'))
    else:
        if cam_arg == 'auto':
            video_dev, cam_name = _auto_detect_rgb_device()
            actions.append(LogInfo(msg=f'[live_detection] Auto-selected RGB camera: {video_dev} ({cam_name})'))
        else:
            video_dev = f'/dev/video{cam_arg}' if cam_arg.isdigit() else cam_arg
            actions.append(LogInfo(msg=f'[live_detection] Using camera device: {video_dev}'))

        actions.append(
            Node(
                package='v4l2_camera',
                executable='v4l2_camera_node',
                name='v4l2_camera',
                output='screen',
                parameters=[{'video_device': video_dev}],
            )
        )
        image_topic = lc('image_topic') or '/image_raw'

    perc_launch = os.path.join(get_package_share_directory('household_perception'), 'launch', 'perception.launch.py')
    perc_args = {
        'image_topic': image_topic,
        'use_depth': 'true' if use_depth else 'false',
        'conf': lc('conf'),
        'iou': lc('iou'),
        'ignore_classes': lc('ignore_classes'),
        'max_fps': lc('max_fps'),
        'workspace_mb': lc('workspace_mb'),
        'backend': lc('backend'),
        'debug_image': 'true',
    }
    if lc('model'):
        perc_args['model'] = lc('model')

    actions.append(
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(perc_launch),
            launch_arguments=perc_args.items(),
        )
    )

    if view:
        actions.append(
            Node(
                package='rqt_image_view',
                executable='rqt_image_view',
                name='perception_viewer',
                arguments=['/perception/debug_image'],
                output='screen',
            )
        )

    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'camera',
            default_value='auto',
            description="RGB camera source: 'auto' (prefers RealSense RGB -> USB -> video0), "
                        "'/dev/video6', '6', 'realsense', or 'none'",
        ),
        DeclareLaunchArgument(
            'image_topic',
            default_value='',
            description='Override RGB image topic (empty = auto for selected camera)',
        ),
        DeclareLaunchArgument('use_depth', default_value='false', description='Enable 3D target_pose (uses realsense2_camera)'),
        DeclareLaunchArgument('view', default_value='true', description='Open rqt_image_view on /perception/debug_image'),
        DeclareLaunchArgument('model', default_value='', description='Override ONNX path (default: yolo11m_seg_6class_v5_aux_fp16.onnx)'),
        DeclareLaunchArgument('backend', default_value='auto', choices=['tensorrt', 'onnxruntime', 'auto']),
        DeclareLaunchArgument('conf', default_value='0.75', description='Confidence threshold'),
        DeclareLaunchArgument('iou', default_value='0.45', description='NMS IoU threshold'),
        DeclareLaunchArgument('ignore_classes', default_value='other_vessel,other_vessels', description='Comma-separated aux classes to exclude'),
        DeclareLaunchArgument('max_fps', default_value='20.0', description='Max detection FPS'),
        DeclareLaunchArgument('workspace_mb', default_value='0', description='TensorRT workspace MiB (0 = auto by VRAM)'),
        OpaqueFunction(function=_setup),
    ])

"""Launch top RealSense D435 + YOLO detector + YOLO-masked RGB-D visual yaw odometry.

Examples:
    ros2 launch household_navigation realsense_visual_yaw.launch.py
    ros2 launch household_navigation realsense_visual_yaw.launch.py camera_pitch_deg:=40.0
    ros2 launch household_navigation realsense_visual_yaw.launch.py start_camera:=false
    ros2 launch household_navigation realsense_visual_yaw.launch.py start_yolo:=false
"""

import math
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _nodes(context):
    lc = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    params_file = lc("params")
    out = []

    if lc("start_camera") == "true":
        rs_params = {
            "camera_name": "camera",
            "enable_color": True,
            "enable_depth": True,
            "enable_sync": True,
            "align_depth.enable": True,
            "rgb_camera.color_profile": "640,480,30",
            "depth_module.depth_profile": "640,480,30",
            "pointcloud.enable": lc("enable_pointcloud") == "true",
        }
        serial = lc("serial_no").strip()
        if serial:
            rs_params["serial_no"] = f"_{serial}" if not serial.startswith("_") else serial
        out.append(
            Node(
                package="realsense2_camera",
                executable="realsense2_camera_node",
                name="camera",
                namespace="",
                output="screen",
                parameters=[rs_params],
            )
        )

    if lc("publish_camera_tf") == "true":
        out.append(
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="camera_link_static_tf",
                arguments=[
                    "--x", "0.17", "--y", "0.0", "--z", "1.08",
                    "--roll", str(math.radians(float(lc("camera_roll_deg")))),
                    "--pitch", str(math.radians(float(lc("camera_pitch_deg")))),
                    "--yaw", str(math.radians(float(lc("camera_yaw_deg")))),
                    "--frame-id", "base_footprint",
                    "--child-frame-id", "camera_link",
                ],
            )
        )

    if lc("start_yolo") == "true":
        out.append(
            Node(
                package="household_navigation",
                executable="yolo_detector",
                name="yolo_detector",
                output="screen",
                parameters=[
                    params_file,
                    {
                        "model": lc("yolo_model"),
                        "device": lc("yolo_device"),
                    },
                ],
            )
        )

    if lc("start_visual_odom") == "true":
        out.append(
            Node(
                package="household_navigation",
                executable="visual_yaw_odom",
                name="visual_yaw_odom",
                output="screen",
                parameters=[
                    params_file,
                    {
                        "camera_pitch_deg": float(lc("camera_pitch_deg")),
                        "camera_roll_deg": float(lc("camera_roll_deg")),
                        "camera_yaw_deg": float(lc("camera_yaw_deg")),
                    },
                ],
            )
        )
    return out


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory("household_navigation"), "config", "visual_yaw.yaml")
    return LaunchDescription(
        [
            DeclareLaunchArgument("params", default_value=cfg),
            DeclareLaunchArgument("start_camera", default_value="true"),
            DeclareLaunchArgument("publish_camera_tf", default_value="false",
                                  description="Publish base_footprint -> camera_link TF when running standalone without household_bringup"),
            DeclareLaunchArgument("serial_no", default_value="231122072775"),
            DeclareLaunchArgument("enable_pointcloud", default_value="false"),
            DeclareLaunchArgument("start_yolo", default_value="true"),
            DeclareLaunchArgument("start_visual_odom", default_value="true"),
            DeclareLaunchArgument("yolo_model", default_value="yolo11n.pt"),
            DeclareLaunchArgument("yolo_device", default_value="auto"),
            DeclareLaunchArgument("camera_pitch_deg", default_value="16.0"),
            DeclareLaunchArgument("camera_roll_deg", default_value="0.0"),
            DeclareLaunchArgument("camera_yaw_deg", default_value="0.0"),
            OpaqueFunction(function=_nodes),
        ]
    )

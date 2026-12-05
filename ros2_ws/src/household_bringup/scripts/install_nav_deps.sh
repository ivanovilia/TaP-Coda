#!/usr/bin/env bash
# Install everything the base / navigation / BT stack needs on Ubuntu 22.04 + ROS 2 Humble.
set -euo pipefail
sudo apt-get update
sudo apt-get install -y \
  ros-humble-navigation2 ros-humble-nav2-bringup ros-humble-nav2-mppi-controller \
  ros-humble-slam-toolbox ros-humble-pointcloud-to-laserscan \
  ros-humble-robot-state-publisher ros-humble-tf2-ros ros-humble-rviz2 \
  ros-humble-teleop-twist-keyboard ros-humble-teleop-twist-joy ros-humble-joy \
  ros-humble-py-trees ros-humble-pcl-ros python3-tk \
  python3-serial python3-numpy python3-yaml python3-colcon-common-extensions python3-rosdep
# serial ports without sudo
sudo usermod -aG dialout "$USER" || true
echo
echo "Point-LIO and the Unitree L2 driver are not in apt: put your working packages into"
echo "  <ws>/src (e.g. unilidar_sdk2/unitree_lidar_ros2 and your point_lio ROS 2 port)"
echo "then: cd <ws> && rosdep install --from-paths src -iy && colcon build --symlink-install"

# The Unitree SDK ships prebuilt static libs per architecture; make sure the right one is picked.
ARCH=$(uname -m)   # x86_64 on the laptop, aarch64 on Jetson Orin
echo
echo "Host architecture: $ARCH"
for d in "$HOME"/*_ws/src/unilidar_sdk2 "$HOME"/ros2_ws/src/unilidar_sdk2; do
  [ -d "$d" ] || continue
  libs=$(find "$d" -name 'libunitree_lidar_sdk*.a' 2>/dev/null | grep -i "$ARCH" || true)
  if [ -z "$libs" ]; then
    echo "WARNING: no $ARCH Unitree SDK lib found under $d (check its CMakeLists picks lib/$ARCH)"
  else
    echo "Unitree SDK lib for $ARCH: $libs"
  fi
done
echo "Build Point-LIO in Release: colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release"

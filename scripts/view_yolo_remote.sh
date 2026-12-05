#!/usr/bin/env bash
# View live /perception/debug_image from Jetson Orin on a laptop.
set -eo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS="${WS:-$(cd "$SCRIPT_DIR/.." && pwd)/ros2_ws}"
[[ -f "$WS/install/setup.bash" ]] || WS="$(cd "$SCRIPT_DIR/.." && pwd)"
source /opt/ros/humble/setup.bash
source "$WS/install/setup.bash"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
export ROS_DISCOVERY_SERVER="${ROS_DISCOVERY_SERVER:-172.20.10.5:11811}"
export FASTRTPS_DEFAULT_PROFILES_FILE="${FASTRTPS_DEFAULT_PROFILES_FILE:-$HOME/.ros/fastdds_hotspot.xml}"
exec ros2 run rqt_image_view rqt_image_view /perception/debug_image

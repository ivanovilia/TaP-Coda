#!/usr/bin/env bash
# Navigation bench test without the robot: laptop + Unitree L2 carried by hand.
#   ./handheld_test.sh                    AMCL on ~/household_maps/flat.yaml, POIs from locations.yaml next to it
#   ./handheld_test.sh flat slam          live slam_toolbox map instead of the saved one
#   ./handheld_test.sh flat none          saved map + raw Point-LIO only (shows the drift)
#   HOLD=0.8 ./handheld_test.sh           you carry the lidar 0.8 m above the floor (default 0.2)
# Extra launch arguments go after the mode, e.g. ./handheld_test.sh flat amcl rviz:=false
# Start where the map recording started, dome forward, hold STILL for 2 s, then walk slowly.
# In another terminal:  ros2 topic pub -1 /poi/goto std_msgs/String "{data: 'sorting table'}"
set -eo pipefail
NAME="${1:-flat}"; MODE="${2:-amcl}"
ARCH=$(uname -m); . /etc/os-release 2>/dev/null || true
echo "Platform: ${PRETTY_NAME:-unknown} on $ARCH"
[[ "${VERSION_ID:-}" == "22.04" ]] || echo "WARNING: tested on Ubuntu 22.04 + Humble only"
source /opt/ros/humble/setup.bash
if [[ -z "${WS:-}" ]]; then
    script_dir="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
    WS="$(cd "$script_dir/../../.." && pwd)"
    [[ -f "$WS/install/setup.bash" ]] || WS="$HOME/TaP-Coda/ros2_ws"
fi
[[ -f "$WS/install/setup.bash" ]] && source "$WS/install/setup.bash"
for p in household_navigation pointcloud_to_laserscan nav2_amcl nav2_map_server nav2_planner slam_toolbox; do
  ros2 pkg prefix "$p" >/dev/null 2>&1 || { echo "missing ROS package $p: run install_nav_deps.sh and build the workspace"; exit 1; }
done
for p in unitree_lidar_ros2 point_lio; do
  ros2 pkg prefix "$p" >/dev/null 2>&1 || echo "NOTE: $p not found - start it yourself, or pass lidar_pkg:=/lio_pkg:= with your package names"
done
ip -4 addr | grep -q "192.168.1.2/" || echo "NOTE: no 192.168.1.2 address - L2 over ethernet needs ./setup_l2_network.sh"
MAP="$HOME/household_maps/$NAME.yaml"
[[ "$MODE" == slam || -f "$MAP" ]] || { echo "no map $MAP (record one with ./record_rooms.sh $NAME, or use mode slam)"; exit 1; }
exec ros2 launch household_navigation handheld_test.launch.py map:="$MAP" localization:="$MODE" \
  hold_height:="${HOLD:-0.20}" "${@:3}"

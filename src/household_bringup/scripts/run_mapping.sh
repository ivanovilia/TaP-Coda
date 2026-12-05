#!/usr/bin/env bash
# Step 1: build a map. Drive with the keyboard (second terminal opens), then save.
set -eo pipefail
source /opt/ros/humble/setup.bash
if [[ -z "${WS:-}" ]]; then
    script_dir="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
    WS="$(cd "$script_dir/../../.." && pwd)"
    [[ -f "$WS/install/setup.bash" ]] || WS="$HOME/TaP-Coda/ros2_ws"
fi
source "$WS/install/setup.bash"
mkdir -p ~/household_maps
echo "When the map looks complete:  ros2 run nav2_map_server map_saver_cli -f ~/household_maps/flat"
echo "Then mark places:              ros2 run household_navigation save_location home"
(command -v gnome-terminal >/dev/null && gnome-terminal -- bash -c \
  "source /opt/ros/humble/setup.bash; ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -p speed:=0.15 -p turn:=0.4") || \
  echo "run teleop yourself: ros2 run teleop_twist_keyboard teleop_twist_keyboard"
exec ros2 launch household_bringup robot.launch.py mode:=mapping rviz:=true "$@"

#!/usr/bin/env bash
# Step 2: navigate on the saved map. Set goals with "2D Goal Pose" in RViz.
#   ./run_nav_demo.sh                         F767, fused odometry, saved flat map
#   ./run_nav_demo.sh min_height:=0.06 max_height:=1.6   other local obstacle band (default 0.12-0.60)
#   ./run_nav_demo.sh base_profile:=legacy    v1, lidar odometry
set -eo pipefail
source /opt/ros/humble/setup.bash
if [[ -z "${WS:-}" ]]; then
    script_dir="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
    WS="$(cd "$script_dir/../../.." && pwd)"
    [[ -f "$WS/install/setup.bash" ]] || WS="$HOME/TaP-Coda/ros2_ws"
fi
source "$WS/install/setup.bash"
exec ros2 launch household_bringup robot.launch.py mode:=navigation base_profile:=f767 rviz:=true "$@"

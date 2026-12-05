#!/usr/bin/env bash
# Source the robot workspace in both terminals before running this script.
set -eo pipefail

save_map() {
    local root="${MAP_DIR:-$HOME/household_maps}" session
    mkdir -p -- "$root"
    session=$(mktemp -d "$root/robot_$(date +%Y%m%d_%H%M%S)_XXXX")
    ros2 run nav2_map_server map_saver_cli -f "$session/map" --fmt pgm \
        --free 0.196 --occ 0.65 --ros-args -p save_map_timeout:=10.0
    test -s "$session/map.yaml" && test -s "$session/map.pgm" || return 1
    echo "Saved map: $session/map.yaml"
}

case "${1:-help}" in
    start)
        shift
        exec ros2 launch household_bringup robot.launch.py mode:=mapping base_profile:=f767 rviz:=true "$@"
        ;;
    drive)
        [[ -t 0 ]] || { echo "Keyboard control needs an interactive terminal." >&2; exit 1; }
        echo "i forward, comma reverse, j/l turn, k stop. Stop with k, then Ctrl+C to save."
        ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -p speed:=0.15 -p turn:=0.4
        save_map
        ;;
    save)
        save_map
        ;;
    *)
        echo "Usage: $0 start [launch arguments] | drive | save"
        [[ "${1:-help}" == help ]]
        ;;
esac

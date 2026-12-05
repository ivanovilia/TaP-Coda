#!/usr/bin/env bash
# Tag / edit points of interest on a saved map (GUI). ./edit_pois.sh [map name]
source /opt/ros/humble/setup.bash
if [[ -z "${WS:-}" ]]; then
    script_dir="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
    WS="$(cd "$script_dir/../../.." && pwd)"
    [[ -f "$WS/install/setup.bash" ]] || WS="$HOME/TaP-Coda/ros2_ws"
fi
[[ -f "$WS/install/setup.bash" ]] && source "$WS/install/setup.bash"
exec ros2 run household_navigation poi_editor "$HOME/household_maps/${1:-flat}.yaml"

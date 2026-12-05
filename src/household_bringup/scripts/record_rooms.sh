#!/usr/bin/env bash
# Map the rooms with ONLY the laptop + Unitree L2 (no robot needed).
#   ./record_rooms.sh flat                 -> ~/household_maps/flat.yaml (+ session_flat/ with the 3D map)
#   CAMERA=/camera/camera/color/image_raw/compressed ./record_rooms.sh flat   (also store keyframe pictures)
# 1. Hold the lidar still for 2 s after start (gravity), then walk slowly, dome pointing forward,
#    roughly at the height it has on the robot. Close loops: come back through the first room.
# 2. Ctrl+C when done: the session is saved and converted to a 2D Nav2 map.
# 3. The POI editor opens: click to tag places (sorting table, kitchen, home...), Ctrl+S.
# Start the recording where the robot will start ("home"): the map origin is that spot.
set -eo pipefail
NAME="${1:-flat}"
source /opt/ros/humble/setup.bash
if [[ -z "${WS:-}" ]]; then
    script_dir="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
    WS="$(cd "$script_dir/../../.." && pwd)"
    [[ -f "$WS/install/setup.bash" ]] || WS="$HOME/TaP-Coda/ros2_ws"
fi
[[ -f "$WS/install/setup.bash" ]] && source "$WS/install/setup.bash"
MAPS="$HOME/household_maps"; SESSION="$MAPS/session_$NAME"
mkdir -p "$MAPS"
launch_args=("session:=$SESSION")
if [[ -n "${CAMERA:-}" ]]; then
    launch_args+=("camera_topic:=$CAMERA")
fi
manifest="$SESSION/session.yaml"
previous_write=$(stat -c %y "$manifest" 2>/dev/null || true)
launch_status=0
# Let ros2 handle Ctrl+C and finish saving before continuing in this shell.
trap ':' INT
ros2 launch household_navigation record_rooms.launch.py "${launch_args[@]}" "${@:2}" || launch_status=$?
trap - INT
if (( launch_status != 0 && launch_status != 130 )); then
    exit "$launch_status"
fi
if [[ ! -s "$manifest" || "$(stat -c %y "$manifest")" == "$previous_write" ]]; then
    echo "Recording ended without saving a new session to $SESSION." >&2
    exit 1
fi
echo "converting $SESSION -> $MAPS/$NAME.yaml"
ros2 run household_navigation pcd_to_map --session "$SESSION" -o "$MAPS/$NAME"
echo "POIs: ros2 run household_navigation poi_editor $MAPS/$NAME.yaml"
ros2 run household_navigation poi_editor "$MAPS/$NAME.yaml" || true

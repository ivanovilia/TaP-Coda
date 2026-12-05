#!/usr/bin/env bash
# Lock V4L2 camera exposure, white balance, and dynamic framerate before recording.
#
# Usage:
#   ./scripts/lock_cameras.sh                           # reads cameras from VLA_CONFIG_PATH or config/arm_right.yaml
#   ./scripts/lock_cameras.sh /dev/v4l/by-id/...        # locks explicit device paths
#
# Environment overrides:
#   VLA_CONFIG_PATH         path to arm_*.yaml
#   VLA_TOP_EXPOSURE        exposure_time_absolute for camera_top (default: 156)
#   VLA_MID_EXPOSURE        exposure_time_absolute for camera_mid (default: 200)
#   VLA_WRIST_EXPOSURE      exposure_time_absolute for wrist_* cameras (default: 250)
#   VLA_WB_TEMP             white_balance_temperature (default: 4500)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
CONFIG_PATH="${VLA_CONFIG_PATH:-$PKG_ROOT/config/arm_right.yaml}"

if ! command -v v4l2-ctl >/dev/null 2>&1; then
    echo "Error: v4l2-ctl not found. Install with: sudo apt install v4l-utils" >&2
    exit 1
fi

set_ctrl_if_present() {
    local dev="$1" ctrl="$2" val="$3" ctrls="$4"
    if grep -qE "^[[:space:]]*${ctrl}[[:space:]]" <<<"$ctrls"; then
        v4l2-ctl -d "$dev" --set-ctrl="${ctrl}=${val}" >/dev/null 2>&1 || true
    fi
}

lock_cam() {
    local role="$1" dev="$2" exposure="$3"
    local wb_temp="${VLA_WB_TEMP:-4500}"

    if [[ ! -e "$dev" ]]; then
        echo "Error: camera '$role' not found at $dev" >&2
        return 1
    fi
    local ctrls
    ctrls="$(v4l2-ctl -d "$dev" -l 2>/dev/null || true)"
    set_ctrl_if_present "$dev" "exposure_dynamic_framerate" "0" "$ctrls"
    set_ctrl_if_present "$dev" "auto_exposure" "1" "$ctrls"
    set_ctrl_if_present "$dev" "exposure_time_absolute" "$exposure" "$ctrls"
    set_ctrl_if_present "$dev" "white_balance_automatic" "0" "$ctrls"
    set_ctrl_if_present "$dev" "white_balance_temperature" "$wb_temp" "$ctrls"
}

if [[ $# -gt 0 ]]; then
    for dev in "$@"; do
        lock_cam "cli" "$dev" "${VLA_MID_EXPOSURE:-200}"
    done
    exit 0
fi

mapfile -t CAM_LINES < <(python3 - "$CONFIG_PATH" <<'PY'
import sys, yaml
from pathlib import Path
data = yaml.safe_load(Path(sys.argv[1]).read_text())
for k, v in (data.get("cameras", {}).get("feeds", {}) or {}).items():
    if isinstance(v, dict) and v.get("backend", "opencv") == "opencv" and not v.get("auto_exposure", False) and "path" in v:
        print(f"{k}\t{v['path']}")
PY
)

for entry in "${CAM_LINES[@]}"; do
    role="${entry%%$'\t'*}"
    dev="${entry#*$'\t'}"
    case "$role" in
        camera_top) exp="${VLA_TOP_EXPOSURE:-156}" ;;
        camera_mid) exp="${VLA_MID_EXPOSURE:-200}" ;;
        *)          exp="${VLA_WRIST_EXPOSURE:-250}" ;;
    esac
    lock_cam "$role" "$dev" "$exp"
done

#!/usr/bin/env bash
# Step 5: bimanual teleop with live video of all cameras. Followers ease onto the leaders, then track
# them at full speed (position limits only). q in the window or Ctrl+C stops - support the followers!
#   ./steps/05_teleop.sh                 # both arms + cameras
#   ./steps/05_teleop.sh --arms left     # one pair
#   ./steps/05_teleop.sh --rate-limit    # re-enable velocity/accel clamp
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec ./run.sh teleop --arms both --cameras "$@"

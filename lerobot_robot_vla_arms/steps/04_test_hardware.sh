#!/usr/bin/env bash
# Step 4: hardware checks without moving anything.
#   1) environment/config/calibration doctor  2) camera mosaic + FPS  3) arm angles with torque OFF
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
./run.sh check --ping || true
echo; echo ">>> Camera preview (q to close)"
./run.sh cameras "$@" || true
echo; echo ">>> Live joint angles, torque OFF (Ctrl+C to stop). Move each arm by hand."
exec ./run.sh teleop --read-only --arms both

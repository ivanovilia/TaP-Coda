#!/usr/bin/env bash
# Step 1: plug in all 4 arms (12 V followers, 5 V leaders) + 3 cameras, then list and bind them.
# Arms are identified by "move this arm now", wrist cameras by "cover this lens now", RealSense by serial.
#   ./steps/01_scan.sh                 # full guided binding
#   ./steps/01_scan.sh --only right_wrist   # re-bind one role
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
./run.sh scan
echo
read -r -p "Bind roles now (move arms / cover lenses)? [Y/n] " ans
[[ "${ans,,}" == "n" ]] && exit 0
exec ./run.sh scan --assign "$@"

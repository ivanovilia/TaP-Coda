#!/usr/bin/env bash
# Step 3: LeRobot calibration of every arm, one at a time (hold the arm, torque is OFF).
#   ./steps/03_calibrate.sh                 # all four arms
#   ./steps/03_calibrate.sh right-follower  # one arm (also: left-follower left-leader right-leader)
#   ./steps/03_calibrate.sh left-follower --calibrate-motors base_pan   # only the azimuth joint
# Motor chain / inversion / PID changes: ./run.sh config --help (then re-run this step).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ $# -gt 0 ]]; then exec ./run.sh calibrate "$@"; fi
for arm in left-follower right-follower left-leader right-leader; do
    read -r -p ">>> Calibrate $arm now? [Y/n/q] " ans
    [[ "${ans,,}" == "q" ]] && break
    [[ "${ans,,}" == "n" ]] && continue
    ./run.sh calibrate "$arm"
done
./run.sh persist all --check

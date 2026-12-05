#!/usr/bin/env bash
# Unified launcher for vla-can-grasp scripts inside the `lerobot` conda env.
# Cleans ROS PYTHONPATH interference and filters benign libjpeg/Qt stderr noise.
#
# Examples:
#   ./run.sh infer --num-steps 50 --hz-rate 30
#   ./run.sh infer --num-steps 50 --hz-rate 60 --max-retries 3 --max-s 20 --model ~/outputs/act_vla_can_right_v1_best
#   ./run.sh scripts/calibrate_gripper.py --arm right --object can --repeats 5
#   ./run.sh scripts/record_pose.py --arm right HOME PICK_START
#   ./run.sh scripts/record_can_grasp.py --arm right --object can --name can-r-01 --scene table,upright --episodes 20

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Remove ROS Python paths that shadow conda numpy/cv2
if [[ -n "${PYTHONPATH:-}" ]]; then
    CLEAN_PP="$(python3 -c 'import os; print(":".join(p for p in os.environ.get("PYTHONPATH","").split(":") if p and "/opt/ros/" not in p))')"
    export PYTHONPATH="$CLEAN_PP"
fi

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

# Find lerobot conda python
if [[ -x "$HOME/miniforge3/envs/lerobot/bin/python" ]]; then
    PY="$HOME/miniforge3/envs/lerobot/bin/python"
elif [[ -x "$HOME/miniconda3/envs/lerobot/bin/python" ]]; then
    PY="$HOME/miniconda3/envs/lerobot/bin/python"
else
    PY="python3"
fi

if [[ $# -eq 0 ]]; then
    echo "Usage: ./run.sh infer [--num-steps N ...] | ./run.sh scripts/<script>.py [args...]" >&2
    exit 1
fi

if [[ "$1" == "infer" || "$1" == "eval" ]]; then
    shift
    set -- scripts/infer_can_grasp.py "$@"
fi

exec "$PY" "$@" 2> >(grep --line-buffered -v -e "Corrupt JPEG data" -e "QFontDatabase" -e "Qt no longer ships fonts" >&2)

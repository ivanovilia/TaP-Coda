#!/usr/bin/env bash
# Step 9: run a trained checkpoint on the robot (followers only, through the SafetyClamp) with video.
#   ./steps/09_infer.sh ~/outputs/act_vla_bimanual --task "Put the cup on the shelf"
#   ./steps/09_infer.sh ~/outputs/act_vla_bimanual --dry-run   # check action dims/cameras, no motion
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ $# -lt 1 || "$1" == -* ]]; then echo "usage: $0 MODEL_DIR [eval options]"; exit 1; fi
MODEL="$1"; shift
exec ./run.sh eval --model "$MODEL" "$@"

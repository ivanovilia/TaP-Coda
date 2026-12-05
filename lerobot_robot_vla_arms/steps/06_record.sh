#!/usr/bin/env bash
# Step 6: record a bimanual dataset with lerobot-record (14-DOF state/action + all enabled cameras).
#   ./steps/06_record.sh "Put the cup on the shelf" --episodes 20
#   ./steps/06_record.sh "Put the cup on the shelf" --depth          # + RealSense depth (optional)
#   ./steps/06_record.sh "Put the cup on the shelf" --resume         # append to the same dataset
# Keys: Right arrow = end episode early, Left arrow = redo episode, Esc = stop and save.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ $# -lt 1 || "$1" == -* ]]; then echo "usage: $0 \"task description\" [record options]"; exit 1; fi
TASK="$1"; shift
exec ./run.sh record --task "$TASK" --display "$@"

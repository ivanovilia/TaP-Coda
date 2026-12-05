#!/usr/bin/env bash
# Step 7: copy finished datasets to the training PC (resumable rsync) or pack them for USB.
#   ./steps/07_export.sh ~/datasets/vla_bimanual_tasks user@train-pc:~/datasets/
#   ./steps/07_export.sh ~/datasets/vla_bimanual_tasks* /media/$USER/USB
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec ./run.sh export "$@"

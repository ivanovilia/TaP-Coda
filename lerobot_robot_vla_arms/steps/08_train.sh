#!/usr/bin/env bash
# Step 8 (on the training PC): ACT / SmolVLA training on the exported dataset.
#   RUN=act-scratch DATASET=~/datasets/vla_bimanual_tasks REPO_ID=local/vla_bimanual_tasks ./steps/08_train.sh
#   RUN=smolvla     DATASET=~/datasets/vla_bimanual_tasks REPO_ID=local/vla_bimanual_tasks ./steps/08_train.sh
#   SMOKE=1 ./steps/08_train.sh        # 2-step smoke test
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec ./run.sh train "$@"

#!/usr/bin/env bash
# Train ACT or SmolVLA policies on bimanual (14-DOF) or single-arm (7-DOF) datasets.
#
# Examples:
#   DATASET=~/datasets/vla_bimanual_tasks REPO_ID=local/vla_bimanual_tasks RUN=act-scratch ./scripts/train_bimanual.sh
#   DATASET=~/datasets/vla_bimanual_tasks REPO_ID=local/vla_bimanual_tasks RUN=smolvla ./scripts/train_bimanual.sh
#   SMOKE=1 DATASET=~/datasets/vla_bimanual_tasks REPO_ID=local/vla_bimanual_tasks ./scripts/train_bimanual.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

RUN="${RUN:-act-scratch}"
DATASET="${DATASET:-$HOME/datasets/vla_bimanual_tasks}"
REPO_ID="${REPO_ID:-local/vla_bimanual_tasks}"
OUT_ROOT="${OUT_ROOT:-$HOME/outputs}"
TFS_FILE="${TFS_FILE:-$REPO_ROOT/config/augment_v3.json}"
STATE_NOISE="${STATE_NOISE:-0.05}"
DROP_TOP="${DROP_TOP:-0}"

[[ -d "$DATASET" ]] || { echo "[FAIL] Dataset folder not found: $DATASET" >&2; exit 1; }
TFS="$(tr -d '\n' < "$TFS_FILE")"

case "$RUN" in
  act-scratch)
    NAME="${NAME:-act_vla_bimanual}"
    STEPS="${STEPS:-40000}"
    BATCH="${BATCH:-8}"
    ACCUM="${ACCUM:-2}"
    SAVE_FREQ="${SAVE_FREQ:-5000}"
    POLICY=(--policy.type=act --policy.device=cuda)
    ;;
  act-ft)
    ACT_INIT="${ACT_INIT:?Set ACT_INIT=/path/to/pretrained_model for RUN=act-ft}"
    NAME="${NAME:-act_vla_bimanual_ft}"
    STEPS="${STEPS:-20000}"
    BATCH="${BATCH:-8}"
    ACCUM="${ACCUM:-2}"
    SAVE_FREQ="${SAVE_FREQ:-5000}"
    POLICY=(--policy.path="$ACT_INIT" --policy.device=cuda)
    ;;
  smolvla)
    SMOLVLA_INIT="${SMOLVLA_INIT:-lerobot/smolvla_base}"
    NAME="${NAME:-smolvla_vla_bimanual}"
    STEPS="${STEPS:-10000}"
    BATCH="${BATCH:-16}"
    ACCUM="${ACCUM:-4}"
    SAVE_FREQ="${SAVE_FREQ:-2000}"
    POLICY=(--policy.path="$SMOLVLA_INIT" --policy.use_amp=true --policy.optimizer_lr=1e-4)
    ;;
  *)
    echo "Unknown RUN=$RUN (expected: act-scratch | act-ft | smolvla)" >&2
    exit 1
    ;;
esac

if [[ "${SMOKE:-0}" == "1" ]]; then
    OUT_ROOT="$(mktemp -d)"
    NAME="smoke_test"
    STEPS=2
    SAVE_FREQ=2
    BATCH=2
    ACCUM=1
fi

LOOP_STEPS=$((STEPS * ACCUM))
LOOP_SAVE=$((SAVE_FREQ * ACCUM))
OUT="$OUT_ROOT/$NAME"
[[ ! -e "$OUT" ]] || { echo "[FAIL] Output directory already exists: $OUT (set NAME=...)" >&2; exit 1; }

EXTRA=()
[[ "$ACCUM" != "1" ]] && EXTRA+=(--accelerator.gradient_accumulation.steps="$ACCUM")

AUG=()
[[ "$STATE_NOISE" != "0" ]] && AUG+=(--state-noise "$STATE_NOISE")
[[ "$DROP_TOP" != "0" ]] && AUG+=(--drop-camera "top=$DROP_TOP")

mkdir -p "$OUT_ROOT"
LOG="$OUT_ROOT/${NAME}.log"

CMD=(
  python "$REPO_ROOT/scripts/train_policy.py" "${AUG[@]}" --
  "${POLICY[@]}"
  --dataset.repo_id="$REPO_ID"
  --dataset.root="$DATASET"
  --dataset.image_transforms.enable=true
  --dataset.image_transforms.tfs="$TFS"
  --batch_size="$BATCH"
  --steps="$LOOP_STEPS"
  --save_freq="$LOOP_SAVE"
  "${EXTRA[@]}"
  --output_dir="$OUT"
  --job_name="$NAME"
  --policy.push_to_hub=false
  --wandb.enable=false
)

echo ">>> Training $RUN -> $OUT ($STEPS updates, batch=$BATCH x accum=$ACCUM)"
"${CMD[@]}" 2>&1 | tee "$LOG"

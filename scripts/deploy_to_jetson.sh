#!/usr/bin/env bash
# =============================================================================
# Sync TaP-Coda and optional maps from a development laptop to Jetson Orin
# over SSH/rsync, and optionally run scripts/setup_jetson_orin.sh in nohup.
#
# Usage:
#   bash scripts/deploy_to_jetson.sh                      # sync only
#   bash scripts/deploy_to_jetson.sh --run                # sync + run setup in background
#   JETSON=orin@172.20.10.5 bash scripts/deploy_to_jetson.sh --run
# =============================================================================

set -euo pipefail

JETSON="${JETSON:-orin@100.116.80.5}"
REMOTE_DIR="${REMOTE_DIR:-~/TaP-Coda}"
RUN_REMOTE=0
EXTRA_ARGS=()

for arg in "$@"; do
    case "$arg" in
        --run) RUN_REMOTE=1 ;;
        *)     EXTRA_ARGS+=("$arg") ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

echo "[1/4] Checking SSH connectivity to $JETSON..."
ssh -o ConnectTimeout=10 "$JETSON" "hostname && head -n 1 /etc/nv_tegra_release"

echo "[2/4] Creating remote workspace directories..."
ssh "$JETSON" "mkdir -p $REMOTE_DIR ~/household_maps ~/nav_bags ~/nav_logs ~/outputs"

echo "[3/4] Syncing TaP-Coda (excluding .git and build artifacts)..."
rsync -az --delete \
    --exclude '.git/' \
    --exclude 'ros2_ws/build/' --exclude 'ros2_ws/install/' --exclude 'ros2_ws/log/' \
    --exclude 'build/' --exclude 'install/' --exclude 'log/' \
    --exclude '__pycache__/' --exclude '*.pyc' --exclude '.vscode/' \
    --exclude 'logs/' --exclude 'data/' \
    "$REPO_ROOT/" "$JETSON:$REMOTE_DIR/"

if [[ -d "$HOME/household_maps" ]]; then
    echo "[4/4] Syncing ~/household_maps (maps & locations.yaml)..."
    rsync -az "$HOME/household_maps/" "$JETSON:~/household_maps/"
else
    echo "[4/4] ~/household_maps not found locally; skipping maps sync."
fi

ssh "$JETSON" "chmod +x $REMOTE_DIR/scripts/setup_jetson_orin.sh"
echo "Sync complete."

if [[ "$RUN_REMOTE" -eq 1 ]]; then
    echo "Launching setup_jetson_orin.sh in background (nohup) on $JETSON..."
    ssh -t "$JETSON" "sudo -v && nohup bash $REMOTE_DIR/scripts/setup_jetson_orin.sh ${EXTRA_ARGS[*]} > ~/jetson_setup.log 2>&1 < /dev/null & sleep 1 && echo 'Started PID:' \$(pgrep -nf setup_jetson_orin.sh) && echo 'Monitor with: ssh $JETSON \"tail -f ~/jetson_setup.log\"'"
else
    echo ""
    echo "Run setup on Jetson:"
    echo "  ssh -t $JETSON 'cd $REMOTE_DIR && bash scripts/setup_jetson_orin.sh'"
    echo "Or in background:"
    echo "  ssh -t $JETSON 'sudo -v && nohup bash $REMOTE_DIR/scripts/setup_jetson_orin.sh > ~/jetson_setup.log 2>&1 < /dev/null &'"
fi

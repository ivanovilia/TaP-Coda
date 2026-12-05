#!/usr/bin/env bash
# =============================================================================
# Sync private repos, maps, and setup_jetson_orin.sh from this laptop to Jetson
# Orin over Tailscale SSH, and optionally start the overnight setup in nohup.
#
# Usage:
#   bash scripts/deploy_to_jetson.sh                      # sync only
#   bash scripts/deploy_to_jetson.sh --run                # sync + start overnight setup in background
#   JETSON=orin@100.116.80.5 bash scripts/deploy_to_jetson.sh --run
# =============================================================================

set -euo pipefail

JETSON="${JETSON:-orin@100.116.80.5}"
RUN_REMOTE=0
EXTRA_ARGS=()

for arg in "$@"; do
    case "$arg" in
        --run) RUN_REMOTE=1 ;;
        *)     EXTRA_ARGS+=("$arg") ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROBOCUP_ROS2_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
HOUSEHOLD_BOT_DIR="$(cd "$ROBOCUP_ROS2_DIR/.." && pwd)"

echo "[1/5] Checking SSH connectivity to $JETSON..."
ssh -o ConnectTimeout=10 "$JETSON" "hostname && head -n 1 /etc/nv_tegra_release"

echo "[2/5] Creating remote workspace directories..."
ssh "$JETSON" "mkdir -p ~/household_bot/robocup-ros2 ~/household_bot/base_pan_debug ~/household_maps ~/nav_bags ~/nav_logs ~/outputs"

echo "[3/5] Syncing robocup-ros2 (excluding build/install/log)..."
rsync -az --delete \
    --exclude 'build/' --exclude 'install/' --exclude 'log/' \
    --exclude '__pycache__/' --exclude '*.pyc' --exclude '.vscode/' \
    "$ROBOCUP_ROS2_DIR/" "$JETSON:~/household_bot/robocup-ros2/"

if [[ -d "$HOUSEHOLD_BOT_DIR/base_pan_debug" ]]; then
    echo "[3b/5] Syncing base_pan_debug..."
    rsync -az --exclude '__pycache__/' --exclude '*.pyc' \
        "$HOUSEHOLD_BOT_DIR/base_pan_debug/" "$JETSON:~/household_bot/base_pan_debug/"
fi

CAN_GRASP_SRC="${CAN_GRASP_DIR:-$HOME/can_grasp_dataset}"
if [[ -d "$CAN_GRASP_SRC" ]]; then
    echo "[3c/5] Syncing can_grasp_dataset from $CAN_GRASP_SRC..."
    rsync -az --exclude '__pycache__/' --exclude '*.pyc' --exclude 'logs/' --exclude 'data/' \
        "$CAN_GRASP_SRC/" "$JETSON:~/can_grasp_dataset/"
fi

if [[ -d "$HOME/household_maps" ]]; then
    echo "[4/5] Syncing ~/household_maps (maps & locations.yaml)..."
    rsync -az "$HOME/household_maps/" "$JETSON:~/household_maps/"
fi

if [[ -f "$HOME/yolo11n.pt" ]]; then
    echo "[4b/5] Syncing ~/yolo11n.pt..."
    rsync -az "$HOME/yolo11n.pt" "$JETSON:~/yolo11n.pt"
fi

echo "[5/5] Copying setup_jetson_orin.sh to $JETSON:~/setup_jetson_orin.sh..."
rsync -az "$SCRIPT_DIR/setup_jetson_orin.sh" "$JETSON:~/setup_jetson_orin.sh"
ssh "$JETSON" "chmod +x ~/setup_jetson_orin.sh"

echo "Sync complete!"

if [[ "$RUN_REMOTE" -eq 1 ]]; then
    echo "Launching ~/setup_jetson_orin.sh in background (nohup) on $JETSON..."
    ssh -t "$JETSON" "sudo -v && nohup bash ~/setup_jetson_orin.sh ${EXTRA_ARGS[*]} > ~/jetson_setup.log 2>&1 < /dev/null & sleep 1 && echo 'Started PID:' \$(pgrep -nf setup_jetson_orin.sh) && echo 'Monitor with: ssh $JETSON \"tail -f ~/jetson_setup.log\"'"
else
    echo ""
    echo "To run overnight on the Jetson:"
    echo "  ssh -t $JETSON 'sudo -v && nohup bash ~/setup_jetson_orin.sh > ~/jetson_setup.log 2>&1 < /dev/null &'"
    echo "To monitor progress:"
    echo "  ssh $JETSON 'tail -f ~/jetson_setup.log'"
fi

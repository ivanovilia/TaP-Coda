#!/usr/bin/env bash
# Unified launcher for VLA_Bot 2x 7-DOF LeRobot scripts (`./run.sh <subcommand> [args...]`).
#
# Automatically activates conda env `lerobot`, strips ROS 2 PYTHONPATH conflicts,
# sets HF_HUB_OFFLINE=1 (unless `--online`), and checks USB serial permissions.
#
# Subcommands:
#   ./run.sh scan [--assign] [--only ROLE] [--json]   # find arms/cameras/RealSense, bind roles
#   ./run.sh permissions [--use-symlinks] [--dry-run] # persistent udev names + permissions (sudo)
#   ./run.sh cameras [--depth] [--only KEY]           # live camera mosaic + FPS (no arms)
#   ./run.sh check [--discover] [--ping]
#   ./run.sh ports [--list --ping | --interactive]
#   ./run.sh config [--save-yaml ...]
#   ./run.sh setup-motors <arm> [--scan | --only-base-pan | --full-chain]
#   ./run.sh calibrate <left-follower|right-follower|left-leader|right-leader|followers|leaders|all> [flags]
#   ./run.sh persist <arm|all> [--check]
#   ./run.sh limits [--write]
#   ./run.sh teleop [--read-only | --standard] [--arms both|left|right] [--cameras]
#   ./run.sh record [--task "..." --episodes 30] [--depth] [--display] [--resume]
#   ./run.sh export DATASET... user@host:~/datasets/   # copy datasets to the training PC
#   ./run.sh train [args...]
#   ./run.sh eval [--model ... --dry-run]
#   ./run.sh tmp-ports [--list --ping | --interactive]
#   ./run.sh tmp-config
#   ./run.sh tmp-calibrate [both|left|right|master] [flags]
#   ./run.sh tmp-test [both|left|right] [--read-only | --invert-base | --lock-shoulder-pan 0]
#   ./run.sh test
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

ENV_NAME="${LEROBOT_CONDA_ENV:-lerobot}"
ONLINE=0

if [[ $# -eq 0 || "$1" == "-h" || "$1" == "--help" ]]; then
    sed -n '2,27p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 0
fi

SUBCMD="$1"
shift

ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --env)
            ENV_NAME="$2"
            shift 2
            ;;
        --online)
            ONLINE=1
            shift
            ;;
        *)
            ARGS+=("$1")
            shift
            ;;
    esac
done

# Shell-only subcommands (no conda env needed)
if [[ "$SUBCMD" == "permissions" ]]; then
    exec bash "$REPO_ROOT/scripts/install_permissions.sh" "${ARGS[@]}"
fi
if [[ "$SUBCMD" == "export" ]]; then
    exec bash "$REPO_ROOT/scripts/export_dataset.sh" "${ARGS[@]}"
fi

if [[ "${PYTHONPATH:-}" == *"/opt/ros"* ]]; then
    unset PYTHONPATH
fi
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}"

if [[ "$ONLINE" -eq 1 ]]; then
    export HF_HUB_OFFLINE=0
else
    export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
fi

activate_conda() {
    if [[ "${CONDA_DEFAULT_ENV:-}" == "$ENV_NAME" ]]; then
        return 0
    fi
    for dir in "$HOME/miniforge3" "$HOME/miniconda3" "$HOME/mambaforge" "$HOME/anaconda3" "/opt/conda"; do
        if [[ -f "$dir/etc/profile.d/conda.sh" ]]; then
            # shellcheck disable=SC1090
            source "$dir/etc/profile.d/conda.sh"
            conda activate "$ENV_NAME"
            return 0
        fi
    done
    echo "[FAIL] Conda environment '$ENV_NAME' not found." >&2
    exit 1
}

activate_conda

if [[ "$(uname -s)" == "Linux" && "$SUBCMD" != "test" && "$SUBCMD" != "config" && "$SUBCMD" != "cameras" && ! -f /etc/udev/rules.d/99-vla-bot.rules ]]; then
    NEED_CHMOD=()
    for dev in /dev/ttyACM* /dev/ttyUSB*; do
        [[ -e "$dev" ]] || continue
        if [[ ! -r "$dev" || ! -w "$dev" ]]; then
            NEED_CHMOD+=("$dev")
        fi
    done
    if [[ ${#NEED_CHMOD[@]} -gt 0 ]]; then
        echo "[INFO] Granting read/write access to serial port(s): ${NEED_CHMOD[*]}" >&2
        sudo chmod a+rw "${NEED_CHMOD[@]}"
    fi
fi

run_py() {
    local script="$1"
    shift
    exec python "$REPO_ROOT/scripts/$script" "$@" \
        2> >(grep --line-buffered -v -e "Corrupt JPEG data" -e "QFontDatabase" -e "Qt no longer ships fonts" >&2)
}

case "$SUBCMD" in
    scan)         run_py scan_devices.py "${ARGS[@]}" ;;
    cameras)      run_py camera_test.py "${ARGS[@]}" ;;
    check)        run_py check_hardware.py "${ARGS[@]}" ;;
    ports)        run_py find_ports.py "${ARGS[@]}" ;;
    config)       run_py make_lerobot_config.py "${ARGS[@]}" ;;
    setup-motors) run_py setup_motors.py "${ARGS[@]}" ;;
    calibrate)    exec python "$REPO_ROOT/scripts/calibrate.py" "${ARGS[@]}" ;;
    persist)      run_py persist_calibration.py "${ARGS[@]}" ;;
    limits)       run_py seed_safety_limits.py "${ARGS[@]}" ;;
    teleop)       run_py teleop_test.py "${ARGS[@]}" ;;
    record)       run_py record_dataset.py "${ARGS[@]}" ;;
    train)         exec bash "$REPO_ROOT/scripts/train_bimanual.sh" "${ARGS[@]}" ;;
    eval)          run_py eval_policy.py "${ARGS[@]}" ;;
    tmp-ports)     exec python "$REPO_ROOT/tmp_single_master/find_ports_arms_only.py" "${ARGS[@]}" ;;
    tmp-config)    exec python "$REPO_ROOT/tmp_single_master/make_tmp_configs.py" "${ARGS[@]}" ;;
    tmp-calibrate) exec python "$REPO_ROOT/tmp_single_master/calibrate_arms_only.py" "${ARGS[@]}" ;;
    tmp-test)      exec python "$REPO_ROOT/tmp_single_master/test_mapped_teleop.py" "${ARGS[@]}" ;;
    test)          exec python -m unittest discover -s "$REPO_ROOT/tests" -t "$REPO_ROOT" "${ARGS[@]}" ;;
    *)
        echo "[FAIL] Unknown subcommand: $SUBCMD (run './run.sh --help')" >&2
        exit 1
        ;;
esac

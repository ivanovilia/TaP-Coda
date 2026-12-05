#!/usr/bin/env bash
# Install `lerobot_robot_vla_arms` editable plugin into the `lerobot` Conda environment,
# seed reference calibrations from `config/calibration/` into `~/.cache/huggingface/lerobot/calibration/`,
# and generate standard LeRobot draccus configs in `config/lerobot/`.
#
#   ./install.sh                      # env 'lerobot' already exists (LeRobot installed)
#   ./install.sh --apt --create-env   # fresh Ubuntu 22.04 laptop: system packages + Miniforge env
#
# Options:
#   --apt          sudo apt install v4l-utils ffmpeg rsync zstd acl libusb + GUI OpenCV deps
#   --create-env   create conda env 'lerobot' (Python 3.12) and pip install LeRobot with
#                  feetech + intelrealsense + smolvla extras (LEROBOT_PIP_SPEC overrides the spec).
#                  On a Jetson (JetPack 6, aarch64) torch/torchvision come from NVIDIA's wheel index
#                  (JETSON_TORCH_INDEX) and are pinned; pyrealsense2 must be built from source.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

ENV_NAME="${LEROBOT_CONDA_ENV:-lerobot}"
DO_APT=0
CREATE_ENV=0
IS_JETSON=0
if [[ -f /etc/nv_tegra_release ]] || grep -qi "jetson\|tegra" /proc/device-tree/model 2>/dev/null; then
    IS_JETSON=1
fi
for arg in "$@"; do
    case "$arg" in
        --apt) DO_APT=1 ;;
        --create-env) CREATE_ENV=1 ;;
        -h|--help) sed -n '2,14p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "[FAIL] unknown option $arg" >&2; exit 1 ;;
    esac
done

if [[ "$DO_APT" -eq 1 ]]; then
    echo ">>> Installing system packages (sudo)"
    sudo apt-get update
    sudo apt-get install -y v4l-utils ffmpeg rsync zstd acl usbutils libusb-1.0-0 libgl1 libglib2.0-0 git curl
fi

if [[ "$CREATE_ENV" -eq 1 ]]; then
    CONDA_BASE=""
    for dir in "$HOME/miniforge3" "$HOME/miniconda3" "$HOME/mambaforge" "$HOME/anaconda3" "/opt/conda"; do
        [[ -f "$dir/etc/profile.d/conda.sh" ]] && { CONDA_BASE="$dir"; break; }
    done
    if [[ -z "$CONDA_BASE" ]]; then
        echo ">>> Installing Miniforge into ~/miniforge3"
        curl -fsSL -o /tmp/miniforge.sh "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
        bash /tmp/miniforge.sh -b -p "$HOME/miniforge3"
        CONDA_BASE="$HOME/miniforge3"
    fi
    # shellcheck disable=SC1091
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
        conda create -y -n "$ENV_NAME" python=3.12
    fi
    conda activate "$ENV_NAME"
    conda install -y -c conda-forge ffmpeg
    if [[ "$IS_JETSON" -eq 1 ]]; then
        # PyPI has no CUDA torch for Jetson (Tegra iGPU): install NVIDIA's JetPack wheels first and
        # pin them, so installing LeRobot cannot replace them with the CPU-only aarch64 wheel.
        JETSON_TORCH_INDEX="${JETSON_TORCH_INDEX:-https://pypi.jetson-ai-lab.io/jp6/cu126}"
        echo ">>> Jetson detected ($(tr -d '\0' </proc/device-tree/model 2>/dev/null || echo Tegra)): torch from $JETSON_TORCH_INDEX"
        python -m pip install --index-url "$JETSON_TORCH_INDEX" torch torchvision
        python - <<'PY'
import sys, torch
if not torch.cuda.is_available():
    sys.exit("[FAIL] torch has no CUDA on this Jetson: pick the wheel index matching your JetPack "
             "(JETSON_TORCH_INDEX=...) and Python version, or use a jetson-containers image.")
print(f"[OK] torch {torch.__version__} CUDA on {torch.cuda.get_device_name(0)}")
PY
        python -m pip freeze | grep -E "^(torch|torchvision)==" > /tmp/jetson-torch-constraints.txt
        # pyrealsense2 has no reliable aarch64 wheel: build librealsense (RSUSB backend) separately.
        python -m pip install -c /tmp/jetson-torch-constraints.txt "${LEROBOT_PIP_SPEC:-lerobot[feetech,smolvla]}"
        python -c "import pyrealsense2" 2>/dev/null || echo "[WARN] pyrealsense2 missing: build librealsense with -DBUILD_PYTHON_BINDINGS=ON -DFORCE_RSUSB_BACKEND=ON"
    else
        python -m pip install "${LEROBOT_PIP_SPEC:-lerobot[feetech,intelrealsense,smolvla]}"
    fi
    # GUI OpenCV so the teleop / camera windows can open (LeRobot pulls the headless wheel)
    python -m pip uninstall -y opencv-python-headless || true
    python -m pip install opencv-python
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
    echo "[FAIL] Could not find Conda environment '$ENV_NAME'." >&2
    exit 1
}

activate_conda
if [[ "${PYTHONPATH:-}" == *"/opt/ros"* ]]; then
    unset PYTHONPATH
fi

echo ">>> Installing editable LeRobot plugin (lerobot_robot_vla_arms) into conda:$ENV_NAME"
python -m pip install -e "$REPO_ROOT" --no-deps --no-build-isolation

mkdir -p \
    "$REPO_ROOT/config/calibration/robots/extended_so101_follower" \
    "$REPO_ROOT/config/calibration/teleoperators/extended_so101_leader" \
    "$REPO_ROOT/config/calibration/teleoperators/so_leader" \
    "$REPO_ROOT/config/lerobot"

CALIB_CACHE="${HF_LEROBOT_CALIBRATION:-$HOME/.cache/huggingface/lerobot/calibration}"
for rel in \
    "robots/extended_so101_follower" \
    "teleoperators/extended_so101_leader" \
    "teleoperators/so_leader"
do
    src_dir="$REPO_ROOT/config/calibration/$rel"
    dst_dir="$CALIB_CACHE/$rel"
    [[ -d "$src_dir" ]] || continue
    mkdir -p "$dst_dir"
    for jf in "$src_dir"/*.json; do
        [[ -f "$jf" ]] || continue
        target="$dst_dir/$(basename "$jf")"
        if [[ ! -f "$target" || "${FORCE_CALIBRATIONS:-0}" == "1" ]]; then
            cp "$jf" "$target"
            echo "  [calib] Installed $(basename "$jf") -> $target"
        fi
    done
done

echo ">>> Generating standard LeRobot draccus configs in config/lerobot/"
python "$REPO_ROOT/scripts/make_lerobot_config.py"
python "$REPO_ROOT/tmp_single_master/make_tmp_configs.py"

echo ">>> Running unit tests"
python -m unittest discover -s "$REPO_ROOT/tests" -t "$REPO_ROOT"

echo "[OK] Setup complete. Run './run.sh check --discover' next."

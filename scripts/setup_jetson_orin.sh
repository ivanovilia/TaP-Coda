#!/usr/bin/env bash
# =============================================================================
# TaP-Coda (VLA_Bot) — Jetson Orin (JetPack 6.2 / L4T R36.5 / Ubuntu 22.04 aarch64)
# Idempotent setup script runnable directly from a cloned TaP-Coda repository.
#
# Installs & builds:
#   1. OS tweaks (disable sleep, user groups, udev rules, Unitree L2 Ethernet)
#   2. ROS 2 Humble + Nav2 + slam_toolbox + robot_localization + RealSense + RTAB-Map
#   3. Unitree L2 SDK (unilidar_sdk2, aarch64) + unitree_lidar_ros2
#   4. Point-LIO (point_lio_ws) patched with mapping.imu_meas_omg_cov: 1000.0
#   5. TaP-Coda ROS 2 workspace (<repo>/ros2_ws, all 10 packages)
#   6. Miniforge3 (aarch64) + `lerobot` env (Python 3.10) with JetPack 6.2 CUDA
#      PyTorch + TorchVision (cu126), LeRobot[feetech], Ultralytics, OpenCV,
#      editable installs of lerobot_robot_vla_arms + vla-can-grasp, and default
#      servo calibration seeding (never overwrites existing calibrations)
#   7. Shell helpers (source_robot / source_lerobot) in ~/.bashrc + compatibility
#      symlink ~/can_grasp_dataset -> <repo>/manipulation/can_grasp_dataset
#
# Usage (from cloned TaP-Coda directory on Jetson):
#   bash scripts/setup_jetson_orin.sh                  # full setup (nav + manip)
#   bash scripts/setup_jetson_orin.sh --nav-only       # ROS 2 + L2 + Point-LIO + ros2_ws
#   bash scripts/setup_jetson_orin.sh --manip-only     # Miniforge3 + CUDA PyTorch + LeRobot + arms
#   bash scripts/setup_jetson_orin.sh --skip-eth       # skip Unitree L2 Ethernet nmcli profile
# =============================================================================

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
if [[ -d "$REPO_ROOT/ros2_ws/src" ]]; then ROS2_WS="$REPO_ROOT/ros2_ws"; else ROS2_WS="$REPO_ROOT"; fi
MANIP_DIR="$REPO_ROOT/manipulation"
CAN_GRASP_DIR="$MANIP_DIR/can_grasp_dataset"
VLA_ARMS_DIR="$MANIP_DIR/lerobot_robot_vla_arms"

DO_NAV=1
DO_MANIP=1
SKIP_ETH=0
L2_IFACE="${L2_IFACE:-}"
L2_LOCAL_IP="${L2_LOCAL_IP:-192.168.1.2/24}"

for arg in "$@"; do
    case "$arg" in
        --nav-only)   DO_MANIP=0 ;;
        --manip-only) DO_NAV=0 ;;
        --skip-eth)   SKIP_ETH=1 ;;
        -h|--help)
            sed -n '2,27p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 2
            ;;
    esac
done

export DEBIAN_FRONTEND=noninteractive
export NEEDRESTART_MODE=a
export PIP_DISABLE_PIP_VERSION_CHECK=1

LOG_SUMMARY="$HOME/jetson_setup_summary.txt"
: > "$LOG_SUMMARY"

STAGE_FAILURES=0

ts() { date "+%Y-%m-%d %H:%M:%S"; }
log() { echo "[$(ts)] $*"; }

run_stage() {
    local name="$1"
    shift
    log "======================================================================"
    log "STAGE START: $name"
    log "======================================================================"
    local t0
    t0=$(date +%s)
    if "$@"; then
        local dt=$(( $(date +%s) - t0 ))
        log "STAGE PASS:  $name (${dt}s)"
        echo "PASS  ${dt}s  $name" >> "$LOG_SUMMARY"
    else
        local rc=$?
        local dt=$(( $(date +%s) - t0 ))
        log "STAGE FAIL:  $name (exit $rc after ${dt}s) — continuing remaining stages"
        echo "FAIL  ${dt}s  $name (rc=$rc)" >> "$LOG_SUMMARY"
        STAGE_FAILURES=$((STAGE_FAILURES + 1))
    fi
}

SUDO_KEEPALIVE_PID=""
ASKPASS_FILE=""
cleanup_auth() {
    [[ -n "$SUDO_KEEPALIVE_PID" ]] && kill "$SUDO_KEEPALIVE_PID" 2>/dev/null || true
    [[ -n "$ASKPASS_FILE" ]] && rm -f "$ASKPASS_FILE" 2>/dev/null || true
}
trap cleanup_auth EXIT

start_sudo_keepalive() {
    if [[ -n "${SUDO_PASS:-}" ]]; then
        ASKPASS_FILE=$(mktemp /tmp/.jetson_askpass.XXXXXX)
        chmod 700 "$ASKPASS_FILE"
        printf '#!/bin/sh\nprintf "%%s\\n" %q\n' "$SUDO_PASS" > "$ASKPASS_FILE"
        export SUDO_ASKPASS="$ASKPASS_FILE"
        unset SUDO_PASS
        sudo() { command sudo -A "$@"; }
        sudo -v
        return 0
    fi
    if ! sudo -n true 2>/dev/null; then
        log "Requesting sudo credentials once..."
        sudo -v
    fi
    (
        while true; do
            sudo -n true 2>/dev/null || exit 0
            sleep 45
        done
    ) &
    SUDO_KEEPALIVE_PID=$!
}

# -----------------------------------------------------------------------------
# Stage 1: OS base tools, sleep mask, user groups, udev rules, L2 Ethernet
# -----------------------------------------------------------------------------
stage_system_base() {
    set -eo pipefail
    log "Repo root: $REPO_ROOT"
    log "Architecture: $(uname -m), Kernel: $(uname -r)"
    head -n 1 /etc/nv_tegra_release 2>/dev/null || true

    sudo systemctl mask sleep.target suspend.target hibernate.target hybrid-sleep.target || true

    sudo apt-get update
    sudo apt-get install -y \
        build-essential cmake git curl wget gnupg2 lsb-release ca-certificates \
        software-properties-common pkg-config rsync tmux htop vim unzip \
        python3-pip python3-venv python3-dev python3-yaml python3-numpy \
        python3-serial python3-tk \
        libopenblas-dev libeigen3-dev libpcl-dev libyaml-cpp-dev \
        portaudio19-dev v4l-utils usbutils net-tools iputils-ping openssh-client

    for grp in dialout video plugdev i2c gpio audio; do
        if getent group "$grp" >/dev/null; then
            sudo usermod -aG "$grp" "$USER" || true
        fi
    done

    sudo tee /etc/udev/rules.d/99-household-bot.rules >/dev/null <<'EOF'
# TaP-Coda (VLA_Bot) stable udev symlinks & permissions
# Ignore robot serial adapters in ModemManager so ttyACM* is never probed.

# STM32 ST-Link / NUCLEO-F767ZI swerve base
SUBSYSTEM=="tty", ATTRS{idVendor}=="0483", MODE="0666", GROUP="dialout", ENV{ID_MM_DEVICE_IGNORE}="1"
SUBSYSTEM=="tty", ATTRS{idVendor}=="0483", ATTRS{idProduct}=="374b", ATTRS{serial}=="066DFF3932504E3043102625", SYMLINK+="vla_bot/base_f767"

# Feetech / Waveshare SO-101 USB-TTL adapters (CH340/CH341/CH343, CP210x, FTDI)
SUBSYSTEM=="tty", ATTRS{idVendor}=="1a86", MODE="0666", GROUP="dialout", ENV{ID_MM_DEVICE_IGNORE}="1"
SUBSYSTEM=="tty", ATTRS{idVendor}=="10c4", MODE="0666", GROUP="dialout", ENV{ID_MM_DEVICE_IGNORE}="1"
SUBSYSTEM=="tty", ATTRS{idVendor}=="0403", MODE="0666", GROUP="dialout", ENV{ID_MM_DEVICE_IGNORE}="1"
SUBSYSTEM=="tty", ATTRS{idVendor}=="1a86", ATTRS{idProduct}=="55d3", ATTRS{serial}=="5A7A015777", SYMLINK+="vla_bot/left_follower"
SUBSYSTEM=="tty", ATTRS{idVendor}=="1a86", ATTRS{idProduct}=="55d3", ATTRS{serial}=="5B7B014664", SYMLINK+="vla_bot/right_follower"

# Wrist cameras (index 0 = video capture node)
SUBSYSTEM=="video4linux", ATTR{index}=="0", ATTRS{idVendor}=="0c45", ATTRS{idProduct}=="6366", ATTRS{serial}=="UC621", MODE="0666", GROUP="video", SYMLINK+="vla_bot/cam_left_wrist"
SUBSYSTEM=="video4linux", ATTR{index}=="0", ATTRS{idVendor}=="32e4", ATTRS{idProduct}=="0234", MODE="0666", GROUP="video", SYMLINK+="vla_bot/cam_right_wrist"

# Intel RealSense D435
SUBSYSTEM=="usb", ATTRS{idVendor}=="8086", MODE="0666", GROUP="plugdev"
EOF
    sudo udevadm control --reload-rules || true
    sudo udevadm trigger || true

    if [[ "$SKIP_ETH" -eq 0 ]] && command -v nmcli >/dev/null 2>&1; then
        local iface="$L2_IFACE"
        if [[ -z "$iface" ]]; then
            iface=$(nmcli -t -f DEVICE,TYPE device status | awk -F: '$2=="ethernet"{print $1; exit}')
        fi
        if [[ -n "$iface" ]]; then
            log "Configuring NetworkManager profile 'unitree-l2' on $iface ($L2_LOCAL_IP, never-default=yes)"
            if ! nmcli -t -f NAME connection show | grep -qx "unitree-l2"; then
                sudo nmcli connection add type ethernet ifname "$iface" con-name "unitree-l2" \
                    ipv4.method manual ipv4.addresses "$L2_LOCAL_IP" ipv4.never-default yes \
                    connection.autoconnect yes || true
            else
                sudo nmcli connection modify "unitree-l2" \
                    ipv4.method manual ipv4.addresses "$L2_LOCAL_IP" ipv4.never-default yes \
                    connection.autoconnect yes || true
            fi
        else
            log "No ethernet interface detected via nmcli; skipping unitree-l2 profile"
        fi
    fi
}

# -----------------------------------------------------------------------------
# Stage 2: ROS 2 Humble + Navigation + RealSense + RTAB-Map
# -----------------------------------------------------------------------------
stage_ros2_humble() {
    set -eo pipefail
    sudo apt-get update
    sudo apt-get install -y locales software-properties-common
    sudo locale-gen en_US en_US.UTF-8 || true
    sudo add-apt-repository -y universe || true

    if [[ ! -f /usr/share/keyrings/ros-archive-keyring.gpg ]]; then
        sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
            -o /usr/share/keyrings/ros-archive-keyring.gpg
    fi
    local codename
    codename=$(. /etc/os-release && echo "${UBUNTU_CODENAME:-jammy}")
    echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu ${codename} main" \
        | sudo tee /etc/apt/sources.list.d/ros2.list >/dev/null

    sudo apt-get update
    sudo apt-get install -y \
        ros-humble-desktop \
        python3-colcon-common-extensions \
        python3-rosdep \
        python3-vcstool \
        ros-humble-navigation2 \
        ros-humble-nav2-bringup \
        ros-humble-nav2-mppi-controller \
        ros-humble-nav2-regulated-pure-pursuit-controller \
        ros-humble-slam-toolbox \
        ros-humble-robot-localization \
        ros-humble-pointcloud-to-laserscan \
        ros-humble-pcl-ros \
        ros-humble-pcl-conversions \
        ros-humble-xacro \
        ros-humble-robot-state-publisher \
        ros-humble-teleop-twist-keyboard \
        ros-humble-vision-msgs \
        ros-humble-tf2-geometry-msgs \
        ros-humble-cv-bridge \
        ros-humble-image-transport \
        ros-humble-py-trees \
        ros-humble-py-trees-ros \
        ros-humble-realsense2-camera \
        ros-humble-realsense2-description \
        ros-humble-rtabmap-ros \
        ros-humble-rosbag2-storage-default-plugins

    if [[ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]]; then
        sudo rosdep init || true
    fi
    rosdep update || true

    # Optional Python deps for koda_wakeword and TensorRT CUDA buffer fallback on JetPack 6
    python3 -m pip install --user --prefer-binary \
        "cuda-python>=12.6,<13" onnxruntime openwakeword vosk sounddevice || true
}

# -----------------------------------------------------------------------------
# Stage 3: Unitree L2 SDK (unilidar_sdk2) + unitree_lidar_ros2 (aarch64)
# -----------------------------------------------------------------------------
stage_unilidar_sdk2() {
    set -eo pipefail
    if [[ ! -d "$HOME/unilidar_sdk2/.git" ]]; then
        git clone https://github.com/unitreerobotics/unilidar_sdk2.git "$HOME/unilidar_sdk2"
    else
        log "unilidar_sdk2 already cloned"
    fi

    sed -i 's/cmake_minimum_required(VERSION 3\.0)/cmake_minimum_required(VERSION 3.5)/' \
        "$HOME/unilidar_sdk2/unitree_lidar_sdk/CMakeLists.txt"

    set +u
    source /opt/ros/humble/setup.bash
    set -u
    cd "$HOME/unilidar_sdk2/unitree_lidar_ros2"
    MAKEFLAGS="-j4" colcon build --parallel-workers 2 --cmake-args -DCMAKE_BUILD_TYPE=Release
}

# -----------------------------------------------------------------------------
# Stage 4: Point-LIO (point_lio_ws) with verified L2 yaw-lock fix
# -----------------------------------------------------------------------------
stage_point_lio() {
    set -eo pipefail
    mkdir -p "$HOME/point_lio_ws/src"
    if [[ ! -d "$HOME/point_lio_ws/src/point_lio_ros2/.git" ]]; then
        git clone https://github.com/dfloreaa/point_lio_ros2.git "$HOME/point_lio_ws/src/point_lio_ros2"
    else
        log "point_lio_ros2 already cloned"
    fi

    local l2_cfg="$HOME/point_lio_ws/src/point_lio_ros2/config/unilidar_l2.yaml"
    if [[ -f "$l2_cfg" ]]; then
        sed -i -E 's/(imu_meas_omg_cov:[[:space:]]*)0\.1.*/\11000.0 # raised from 0.1 to mitigate L2 firmware slow-turn yaw zeroing (<0.25 rad\/s)/' "$l2_cfg"
        grep -n "imu_meas_omg_cov" "$l2_cfg"
    fi

    set +u
    source /opt/ros/humble/setup.bash
    set -u
    cd "$HOME/point_lio_ws"
    MAKEFLAGS="-j4" colcon build --symlink-install --parallel-workers 2 \
        --cmake-args -DCMAKE_BUILD_TYPE=Release
}

# -----------------------------------------------------------------------------
# Stage 5: Build TaP-Coda ROS 2 workspace (<repo>/ros2_ws)
# -----------------------------------------------------------------------------
stage_ros2_ws() {
    set -eo pipefail
    if [[ ! -d "$ROS2_WS/src" ]]; then
        log "ERROR: $ROS2_WS/src not found."
        return 1
    fi

    set +u
    source /opt/ros/humble/setup.bash
    [[ -f "$HOME/point_lio_ws/install/local_setup.bash" ]] && source "$HOME/point_lio_ws/install/local_setup.bash"
    [[ -f "$HOME/unilidar_sdk2/unitree_lidar_ros2/install/local_setup.bash" ]] && source "$HOME/unilidar_sdk2/unitree_lidar_ros2/install/local_setup.bash"
    set -u

    cd "$ROS2_WS"
    rosdep install --from-paths src --ignore-src -r -y || true
    MAKEFLAGS="-j4" colcon build --symlink-install --parallel-workers 2

    PYTHONPATH="$ROS2_WS/src/household_navigation:$ROS2_WS/src/household_bringup:$ROS2_WS/src/household_perception" \
        python3 -m pytest -p no:launch_testing \
            "$ROS2_WS/src/household_navigation/test" \
            "$ROS2_WS/src/household_bringup/test" || true
}

# -----------------------------------------------------------------------------
# Stage 6: Miniforge3 (aarch64) + JetPack 6.2 CUDA PyTorch + LeRobot + Arms
# -----------------------------------------------------------------------------
stage_manip_python() {
    set -eo pipefail

    sudo apt-get update
    sudo apt-get install -y \
        ffmpeg libavcodec-dev libavformat-dev libswscale-dev \
        libjpeg-dev zlib1g-dev libpython3-dev libopenblas-dev \
        libcusparselt-dev || true
    sudo apt-get install -y cusparselt-cuda-12 cuda-cupti-12-6 || true

    if [[ ! -x "$HOME/miniforge3/bin/conda" ]]; then
        local mf_sh="/tmp/Miniforge3-Linux-aarch64.sh"
        curl -fL "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh" -o "$mf_sh"
        bash "$mf_sh" -b -p "$HOME/miniforge3"
        rm -f "$mf_sh"
    else
        log "Miniforge3 already installed at $HOME/miniforge3"
    fi

    local CONDA="$HOME/miniforge3/bin/conda"
    if [[ ! -x "$HOME/miniforge3/envs/lerobot/bin/python" ]]; then
        "$CONDA" create -y -n lerobot python=3.10
    else
        log "conda env 'lerobot' already exists"
    fi

    local PY="$HOME/miniforge3/envs/lerobot/bin/python"
    "$PY" -m pip install --upgrade pip setuptools wheel

    log "Installing JetPack 6.2 (cu126) PyTorch 2.8.0 + TorchVision 0.23.0..."
    "$PY" -m pip install --prefer-binary \
        filelock fsspec jinja2 MarkupSafe mpmath networkx sympy typing-extensions pillow
    if ! "$PY" -m pip install --no-deps --force-reinstall \
        --index-url https://pypi.jetson-ai-lab.io/jp6/cu126 \
        torch==2.8.0 torchvision==0.23.0; then
        log "Primary jetson-ai-lab.io mirror failed; trying jetson-ai-lab.dev mirror..."
        "$PY" -m pip install --no-deps --force-reinstall \
            --index-url https://pypi.jetson-ai-lab.dev/jp6/cu126 \
            torch==2.8.0 torchvision==0.23.0
    fi

    "$PY" -m pip install --prefer-binary \
        "numpy<2.0" pyyaml pyserial pytest matplotlib opencv-python \
        feetech-servo-sdk pyrealsense2 ultralytics

    if ! "$PY" -c "import lerobot" 2>/dev/null; then
        "$PY" -m pip install --prefer-binary --no-deps lerobot || true
        "$PY" -m pip install --prefer-binary \
            datasets diffusers draccus einops gymnasium huggingface-hub \
            imageio imageio-ffmpeg jsonlines packaging pillow pynput \
            safetensors scipy termcolor tqdm av deepdiff || true
    fi

    # Install 7-DOF SO-101 LeRobot plugin (required by arm_worker.py and hardware.py)
    if [[ -f "$VLA_ARMS_DIR/pyproject.toml" ]]; then
        "$PY" -m pip install --no-deps -e "$VLA_ARMS_DIR"
    fi

    # Install vla-can-grasp (ACT inference, FSM, safety clamp, trajectories)
    if [[ -f "$CAN_GRASP_DIR/pyproject.toml" ]]; then
        "$PY" -m pip install --no-deps -e "$CAN_GRASP_DIR"
    fi

    # Seed bundled servo calibrations without overwriting existing files
    if [[ -d "$CAN_GRASP_DIR/config/calibration" ]]; then
        mkdir -p "$HOME/.cache/huggingface/lerobot/calibration"
        cp -rn "$CAN_GRASP_DIR/config/calibration/." "$HOME/.cache/huggingface/lerobot/calibration/"
    fi

    "$PY" -c 'import torch, torchvision, cv2, lerobot_robot_vla_arms, vla_can_grasp; print("torch:", torch.__version__, "cuda:", torch.cuda.is_available(), "device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")'
}

# -----------------------------------------------------------------------------
# Stage 7: Shell helpers, directories, and compatibility symlink
# -----------------------------------------------------------------------------
stage_shell_helpers() {
    set -eo pipefail
    mkdir -p "$HOME/household_maps" "$HOME/nav_bags" "$HOME/nav_logs" "$HOME/outputs"

    if [[ -d "$CAN_GRASP_DIR" && ! -e "$HOME/can_grasp_dataset" ]]; then
        ln -s "$CAN_GRASP_DIR" "$HOME/can_grasp_dataset"
        log "Created symlink ~/can_grasp_dataset -> $CAN_GRASP_DIR"
    fi

    local marker="# >>> tap-coda-jetson >>>"
    if ! grep -q "$marker" "$HOME/.bashrc" 2>/dev/null; then
        cat >> "$HOME/.bashrc" <<EOF

# >>> tap-coda-jetson >>>
export TAP_CODA_ROOT="$REPO_ROOT"
export CAN_GRASP_DIR="$CAN_GRASP_DIR"
source_robot() {
    source /opt/ros/humble/setup.bash
    [ -f "\$HOME/point_lio_ws/install/local_setup.bash" ] && source "\$HOME/point_lio_ws/install/local_setup.bash"
    [ -f "\$HOME/unilidar_sdk2/unitree_lidar_ros2/install/local_setup.bash" ] && source "\$HOME/unilidar_sdk2/unitree_lidar_ros2/install/local_setup.bash"
    [ -f "$ROS2_WS/install/setup.bash" ] && source "$ROS2_WS/install/setup.bash"
}
source_lerobot() {
    export PYTHONPATH="\$(python3 -c 'import os; print(":".join(p for p in os.environ.get("PYTHONPATH","").split(":") if p and "/opt/ros/" not in p))')"
    source "\$HOME/miniforge3/etc/profile.d/conda.sh"
    conda activate lerobot
}
# <<< tap-coda-jetson <<<
EOF
        log "Added source_robot / source_lerobot helpers to ~/.bashrc"
    fi
}

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
main() {
    log "Starting TaP-Coda Jetson Orin setup (REPO_ROOT=$REPO_ROOT, DO_NAV=$DO_NAV, DO_MANIP=$DO_MANIP)"
    start_sudo_keepalive

    run_stage "1. System base, groups, udev, L2 ethernet" stage_system_base
    if [[ "$DO_NAV" -eq 1 ]]; then
        run_stage "2. ROS 2 Humble + Nav2 + RealSense + RTAB-Map" stage_ros2_humble
        run_stage "3. Unitree L2 SDK + unitree_lidar_ros2" stage_unilidar_sdk2
        run_stage "4. Point-LIO (imu_meas_omg_cov=1000.0)" stage_point_lio
        run_stage "5. TaP-Coda ROS 2 workspace (ros2_ws)" stage_ros2_ws
    fi
    if [[ "$DO_MANIP" -eq 1 ]]; then
        run_stage "6. Miniforge3 + JP6.2 CUDA PyTorch + LeRobot + Arms" stage_manip_python
    fi
    run_stage "7. Shell helpers & directories" stage_shell_helpers

    log "======================================================================"
    log "SETUP COMPLETE — SUMMARY ($LOG_SUMMARY):"
    cat "$LOG_SUMMARY"
    log "======================================================================"
    if [[ "$STAGE_FAILURES" -gt 0 ]]; then
        log "WARNING: $STAGE_FAILURES stage(s) had errors. Check ~/jetson_setup.log."
        exit 1
    fi
    log "All stages succeeded. Re-login or reboot once so group memberships take effect."
}

main "$@"

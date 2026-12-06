#!/usr/bin/env bash
# Install runtime dependencies for household_perception (YOLO11m-seg + NVIDIA TensorRT)
# on Ubuntu 22.04 + ROS 2 Humble (x86_64 NVIDIA GPU or aarch64 Jetson Orin / JetPack 6).
set -euo pipefail

ARCH=$(uname -m)
echo "Architecture: $ARCH"

echo "=== 1. ROS 2 vision_msgs and base packages ==="
sudo apt-get update
sudo apt-get install -y \
  ros-humble-vision-msgs \
  ros-humble-tf2-geometry-msgs \
  python3-opencv \
  python3-numpy

echo "=== 2. Check NVIDIA TensorRT and CUDA ==="
if [[ -f /etc/nv_tegra_release ]]; then
  echo "Detected Jetson (Tegra). TensorRT ships with JetPack (nvidia-jetpack / python3-libnvinfer)."
  echo "If 'import tensorrt' fails inside a venv, recreate the venv with --system-site-packages"
  echo "or install system packages: sudo apt-get install -y python3-libnvinfer tensorrt"
  echo "For CUDA buffers use the NVIDIA Jetson PyTorch wheel or: pip install \"cuda-python>=12.6,<13\""
  echo "(cuda-python 13.x requires CUDA 13; JetPack 6 ships CUDA 12.6)"
else
  echo "Detected x86_64 NVIDIA workstation."
  echo "Recommended Python TensorRT + CUDA runtime installation (Ubuntu 22.04):"
  echo "  python3 -m pip install --user --upgrade pip \"setuptools<70\" wheel"
  echo "  python3 -m pip install --user --upgrade --extra-index-url https://pypi.nvidia.com tensorrt-cu12 \"cuda-python>=12.6,<13\""
  echo "  # (or use an existing CUDA-enabled PyTorch installation + tensorrt-cu12)"
fi

echo
echo "=== 3. Quick availability check ==="
python3 - <<'PY'
for mod in ("tensorrt", "torch", "cuda.bindings.runtime", "cv2", "vision_msgs"):
    try:
        m = __import__(mod, fromlist=["*"])
        print(f"  [OK     ] {mod}: {getattr(m, '__version__', 'ok')}")
    except Exception as exc:
        print(f"  [MISSING] {mod}: {exc}")
PY

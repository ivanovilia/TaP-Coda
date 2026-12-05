#!/usr/bin/env bash
# Установка зависимостей для household_perception (YOLO26s + NVIDIA TensorRT)
# на Ubuntu 22.04 + ROS 2 Humble (x86_64 RTX 2070 или aarch64 Jetson Orin / JetPack 6).
set -euo pipefail

ARCH=$(uname -m)
echo "Architecture: $ARCH"

echo "=== 1. ROS 2 vision_msgs и базовые пакеты ==="
sudo apt-get update
sudo apt-get install -y \
  ros-humble-vision-msgs \
  ros-humble-tf2-geometry-msgs \
  python3-opencv \
  python3-numpy

echo "=== 2. Проверка NVIDIA TensorRT и CUDA ==="
if [[ -f /etc/nv_tegra_release ]]; then
  echo "Detected Jetson (Tegra). TensorRT ships with JetPack (nvidia-jetpack / python3-libnvinfer)."
  echo "Если python3 -c 'import tensorrt' не работает в venv, создайте venv с --system-site-packages"
  echo "или поставьте системный пакет: sudo apt-get install -y python3-libnvinfer tensorrt"
  echo "Для буферов CUDA используйте NVIDIA Jetson PyTorch wheel или: pip install \"cuda-python>=12.6,<13\""
  echo "(cuda-python 13.x требует драйвер CUDA 13; в JetPack 6 драйвер CUDA 12.6, иначе cudaSetDevice падает)"
else
  echo "Detected x86_64 NVIDIA workstation (например, RTX 2070 / RTX 4060)."
  echo "Рекомендуемая установка TensorRT + CUDA runtime в Python (Ubuntu 22.04):"
  echo "  python3 -m pip install --user --upgrade pip \"setuptools<70\" wheel"
  echo "  python3 -m pip install --user --upgrade --extra-index-url https://pypi.nvidia.com tensorrt-cu12 \"cuda-python>=12.6,<13\""
  echo "  # (либо используйте уже установленный PyTorch с CUDA + tensorrt-cu12)"
fi

echo
echo "=== 3. Быстрая проверка доступности ==="
python3 - <<'PY'
for mod in ("tensorrt", "torch", "cuda.bindings.runtime", "cv2", "vision_msgs"):
    try:
        m = __import__(mod, fromlist=["*"])
        print(f"  [OK     ] {mod}: {getattr(m, '__version__', 'ok')}")
    except Exception as exc:
        print(f"  [MISSING] {mod}: {exc}")
PY

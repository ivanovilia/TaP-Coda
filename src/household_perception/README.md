# `household_perception` — YOLO11m-seg на NVIDIA TensorRT и ONNX Runtime (RTX / Jetson Orin)

Пакет инстанс-сегментации и детекции объектов (**YOLO11m-seg**, встроенные веса `weights/yolo11m_seg_6class_v5_aux_fp16.onnx`, FP16 `800×800`, 5 целевых классов `can`, `bowl`, `cup`, `trash_bin`, `sink` + вспомогательный 6-й класс-отсекатель `other_vessel`, исключаемый из вывода и расчётов; `conf=0.75`, `max_fps=20`) с ускорением через **NVIDIA TensorRT** или чистый **ONNX Runtime** (CUDA/CPU) для работы на роботе в ROS 2 Humble и для автономного тестирования.

## Особенности под RTX 2070 и Jetson Orin с неизвестным объёмом VRAM

- **Автосборка и кэширование `.engine` на целевом устройстве:** TensorRT-движки непереносимы между архитектурами GPU (`sm_75` у RTX 2070 ≠ `sm_87` у Jetson Orin) и версиями TensorRT. В Git хранятся только веса `weights/yolo11m_seg_6class_v5_aux_fp16.onnx` (43 МБ), а `.engine` собирается один раз на целевой машине в `~/.cache/household_perception/` и добавлен в `.gitignore`.
- **Отдельные launch-файлы под ONNX Runtime и TensorRT:**
  - `live_onnx.launch.py` / `perception_onnx.launch.py` — чистый ONNX Runtime (работает даже без установленного TensorRT).
  - `live_tensorrt.launch.py` / `perception_tensorrt.launch.py` — NVIDIA TensorRT (FP16).
  - `live_detection.launch.py` / `perception.launch.py` — режим `auto` (берёт TensorRT, если установлен, иначе ONNX Runtime).
- **Адаптивный лимит VRAM (`workspace_mb: 0`):** при запуске автоматически определяется доступная память GPU (или unified memory на Jetson):
  - `≤ 4.5 ГБ` → `256 MiB` workspace (Jetson Orin Nano 4 GB)
  - `≤ 9 ГБ` → `512 MiB` workspace (RTX 2070 8 GB / Orin Nano 8 GB)
  - `> 9 ГБ` → `1024 MiB` workspace (Orin NX 16 GB / AGX Orin)
- **Совместимость с TensorRT 10.x и 8.x (JetPack 5/6):** автоматически выбирает `execute_async_v3` или `execute_async_v2`; для CUDA-буферов использует PyTorch CUDA (если установлен) или `cuda-python` (без сборки `pycuda`).
- **Без `cv_bridge`:** конвертация `sensor_msgs/Image` идёт напрямую через NumPy, поэтому пакет не падает при несовместимости NumPy 1.x/2.x в ROS 2 Humble.

## 1. Сборка пакета

```bash
cd ~/Desktop/leroro/robocup-ros2
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select household_perception household_bringup
source install/setup.bash
```

Установка зависимостей на целевом NVIDIA-устройстве: `src/household_perception/scripts/install_trt_deps.sh`.

## 2. Предварительная сборка TensorRT-движка (опционально)

Чтобы первый запуск ноды на роботе не ждал ~30–90 с на оптимизацию ONNX → TRT:

```bash
ros2 run household_perception build_trt_engine
# или с явным ограничением памяти:
ros2 run household_perception build_trt_engine --workspace-mb 256
```

## 3. Тестовый инференс (без ROS 2 и робота)

```bash
# Бенчмарк производительности (p50/p95 ms, FPS) на синтетических кадрах 640x480 -> 640x640:
ros2 run household_perception test_yolo_trt --source benchmark --iters 100

# Проверка на картинке или папке с картинками:
ros2 run household_perception test_yolo_trt --source /path/to/photo.jpg --save-dir /tmp/yolo_out

# Проверка в реальном времени с USB-камеры или видеофайла:
ros2 run household_perception test_yolo_trt --source 0 --show
```

## 4. Рабочий запуск на роботе (интеграция со стеком ROS 2)

### Всё в одной команде (камера + детектор + окно просмотра)
```bash
# Автоматически находит RGB-модуль RealSense / USB-камеру, запускает детектор и rqt_image_view:
ros2 launch household_perception live_detection.launch.py

# Без GUI-окна (на роботе / по SSH):
ros2 launch household_perception live_detection.launch.py view:=false

# Явно указать устройство или драйвер RealSense с глубиной:
ros2 launch household_perception live_detection.launch.py camera:=/dev/video6
ros2 launch household_perception live_detection.launch.py camera:=realsense use_depth:=true
```

### Отдельный запуск детектора (если камера уже запущена)
```bash
ros2 launch household_perception perception.launch.py
# с глубиной Intel RealSense D435 (публикует 3D-позу цели в /perception/target_pose):
ros2 launch household_perception perception.launch.py use_depth:=true
```

### Вместе со всем стеком робота (`household_bringup`)
```bash
ros2 launch household_bringup robot.launch.py \
  base_profile:=f767 \
  perception:=true \
  perception_use_depth:=true
```

## Топики ROS 2

| Направление | Топик | Тип | Описание |
| :--- | :--- | :--- | :--- |
| Вход | `/camera/camera/color/image_raw` | `sensor_msgs/Image` | RGB/BGR поток камеры (настраивается `image_topic`) |
| Вход (опц.) | `/camera/camera/aligned_depth_to_color/image_raw` | `sensor_msgs/Image` | Выровненная глубина D435 (`use_depth:=true`) |
| Вход (опц.) | `/camera/camera/color/camera_info` | `sensor_msgs/CameraInfo` | Калибровка камеры (`use_depth:=true`) |
| Выход | `/perception/detections` | `vision_msgs/Detection2DArray` | Детекции в стандартном формате ROS 2 |
| Выход | `/perception/detections_json` | `std_msgs/String` | JSON для `household_bt` и скриптов (`class_name`, `score`, `bbox`, `position_cam_m`) |
| Выход (опц.) | `/perception/target_pose` | `geometry_msgs/PoseStamped` | 3D-поза цели с максимальным `score` (в `base_footprint` при наличии TF) |
| Выход | `/perception/debug_image` | `sensor_msgs/Image` | Аннотированное видео (рисуется только при наличии подписчика) |

# TaP-Coda — ветка `ros2`

Подпроект ROS 2 Humble (Ubuntu 22.04 `aarch64` / `x86_64`) для сервисного робота **VLA_Bot** (`household_bot`). Для полной установки на Jetson Orin вместе с модулями манипуляции используйте ветку `main`.

## Пакеты в `src/`

| Пакет | Назначение |
| :--- | :--- |
| `household_interfaces` | Сообщения и actions для базы (`SwerveState`), лифта (`MoveLift`), рук (`MoveToNamedPose`) и миссий (`MissionStatus`) |
| `household_bot_description` | URDF-модель `VLA_Bot_FOR_URDF_V2.urdf` (16 суставов) и 17 STL-мешей |
| `household_base` | Драйверы 4WD swerve-базы (`swerve_driver`, протоколы F767/v2/v1) и лифта (`lift_driver`), утилита `wheel_test` |
| `household_navigation` | Мост Point-LIO (`lio_odom_bridge`), EKF-конфиги, Nav2 (MPPI Omni и RPP), `fine_align`, `save_location`, `poi_editor`, `pcd_to_map` |
| `household_perception` | Сегментация YOLO11m-seg на TensorRT и ONNX Runtime (`yolo_detector`, веса `yolo11m_seg_6class_v5_aux_fp16.onnx`), `clean_kitchen_table`, `grasp_bridge`, `dropoff_bridge`, кинематика 7-DOF SO-101 |
| `household_bt` | Дерево поведения миссий (`mission_bt` на `py_trees`) и разбор голосовых интентов |
| `household_bringup` | Launch-файлы `robot.launch.py`, `description.launch.py`, `handheld.launch.py`, тестовая карта `maps/flat.yaml` и сервисные скрипты |
| `koda_wakeword` | Детектор слова «Koda» (`koda.onnx`, openWakeWord) и офлайн ASR (`vosk-model-small-en-us-0.15`) |
| `vla_interfaces` | Action-интерфейс `RunPolicy` |
| `lerobot_ros2` | ROS 2 action-сервер и клиент (`policy_action_server`, `policy_action_client`) для политик LeRobot |

## Сборка

```bash
source /opt/ros/humble/setup.bash
# При установленных драйверах Unitree L2 и Point-LIO подключите их до сборки:
[ -f ~/point_lio_ws/install/local_setup.bash ] && source ~/point_lio_ws/install/local_setup.bash
[ -f ~/unilidar_sdk2/unitree_lidar_ros2/install/local_setup.bash ] && source ~/unilidar_sdk2/unitree_lidar_ros2/install/local_setup.bash

rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
source install/setup.bash
```

Зависимости TensorRT на Jetson Orin (JetPack 6, CUDA 12.6) проверяются скриптом `src/household_perception/scripts/install_trt_deps.sh`.

## Основные запуски

```bash
# База F767 без навигации (проверка колёс на вывешенном роботе)
ros2 launch household_bringup robot.launch.py mode:=base base_profile:=f767

# Навигация по карте с контроллером MPPI Omni
ros2 launch household_bringup robot.launch.py mode:=navigation base_profile:=f767 controller:=omni map:=$HOME/household_maps/test_map.yaml rviz:=false

# Аварийная остановка базы и лифта
src/household_bringup/scripts/stop_base.sh

# Детекция YOLO11m-seg на TensorRT с RealSense D435
ros2 launch household_perception live_tensorrt.launch.py camera:=realsense use_depth:=true view:=false

# Голосовое пробуждение Koda
ros2 launch koda_wakeword wakeword.launch.py threshold:=0.5
```

Подробная документация по навигации и известным особенностям F767 лежит в `docs/`.

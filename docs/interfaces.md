# Контракты интерфейсов TaP-Coda

Спецификация стыков между подсистемами робота **VLA_Bot** (`household_bot`): контроллерами STM32 (ветка `firmware`), ROS 2 (`ros2_ws/`) и манипуляцией (`manipulation/`).

## 1. Нижний уровень (STM32) ↔ ROS 2

### 1.1. Мобильная база на NUCLEO-F767ZI (протокол v2, основной)

- Канал связи: Jetson Orin (ROS 2 `household_base/swerve_driver`, `base_profile:=f767`) → ST-LINK USB VCP (`USART3`, 115200 8N1) → `swerve_base_f767` (STM32F767ZI, 216 МГц).
- Шины приводов: 4 мотор-колеса Waveshare DDSM115 (RS485 `USART2`, 115200) и 4 рулевых сервопривода Feetech ST3215 (half-duplex `USART6`, 1 Мбод).
- Порядок ID в прошивке `swerve_base_f767`: 1 = FR, 2 = FL, 3 = RL, 4 = RR. Драйвер `swerve_driver` сам переводит порядок в ROS-конвенцию (FL, FR, RL, RR). Ограничение угла руления: `±100°` (`STEER_MAX_CDEG`).
- Формат кадра: `A5 5A type len payload... crc8` (CRC8/MAXIM по `type + len + payload`, поля little-endian). Заголовок в ветке `firmware`: `swerve_base_f767/Core/Inc/swerve_proto_v2.h`; Python-модуль: `ros2_ws/src/household_base/household_base/wheel_proto.py`.

| `type` | Направление | Поля payload |
| :--- | :--- | :--- |
| `0x01 DRIVE` | Jetson → STM | `seq u8, flags u8, 4×{steer i16 (0.01°), speed i16 (0.1 об/мин)}` |
| `0x02 STOP` | Jetson → STM | — |
| `0x03 CALIB` | Jetson → STM | `mask u8` (текущая позиция серво принимается за центр) |
| `0x04 CONFIG` | Jetson → STM | `watchdog_ms u16, steer_speed u16, ddsm_accel u8` |
| `0x05 PING` | Jetson → STM | — (ответ `0x82 PONG`) |
| `0x06 SET_DDSM_ID` / `0x07 SET_SERVO_ID` | Jetson → STM | `new_id u8` (на шине должен быть один привод) |
| `0x81 STATE` | STM → Jetson | 46 байт: `seq u8, t_ms u32, status u8, 4×{steer_raw u16, wheel_pos u16, wheel_rpm i16, current i16, err u8, flags u8}`, 50 Гц |
| `0x83 TEXT` | STM → Jetson | Отладочная строка |

- Watchdog: при отсутствии кадра `DRIVE` дольше `watchdog_ms` (по умолчанию 250 мс) все мотор-колёса сбрасываются в 0 об/мин.

### 1.2. Мобильная база legacy (протокол v1: `swerve_master_f401` + 4 × `swerve_wheel_f103`)

- Канал: Jetson → USB-VCP (`USART2`) → `swerve_master_f401` → `USART1` (115200) → 4 × `swerve_wheel_f103`.
- Кадр фиксированной длины 8 байт: `[0]=0xAA`, `[1]=wheel_id (0..4)`, `[2]=cmd (0x01 SET / 0x02 CALIB)`, `[3..4]=angle i16 BE (-90..+90°)`, `[5..6]=speed i16 BE (-330..+330 об/мин)`, `[7]=CRC8/MAXIM (полином 0x8C, init 0x00)`.
- Watchdog: 300 мс (`WHEEL_CMD_TIMEOUT_MS`), частота выдачи ROS-драйвера 20 Гц.

### 1.3. Вертикальный лифт (`lift_stepper_f411`)

- Канал: Jetson (`household_base/lift_driver`) → `USART2` (ASCII-строки с `\n` или `\r`) → STM32F411RE.
- Механика: `1000` шаг/об, программный ход `66 000` шагов, скорость `250..20 000` шаг/с, ускорение `8 000` шаг/с². Концевики NC на GND: `PB0` (верх), `PB1` (низ).
- Команды:
  - `<revs> <dir> <maxspeed>\n` — движение (`dir`: `+`/`1`/`cw` вверх, `-`/`-1`/`ccw` вниз).
  - `pos\n` → `POS: <pos> / travel <travel>\r\n`.
  - `lim\n` → `LIM: top=<0|1>  bot=<0|1>\r\n`.
  - `stop\n` → `OK: stop\r\n` (вызывается при отмене action и E-Stop).

## 2. Описание робота (URDF)

- Файл URDF: `ros2_ws/src/household_bot_description/VLA_Bot_FOR_URDF_V2/VLA_Bot_FOR_URDF_V2.urdf`.
- Меши: `ros2_ws/src/household_bot_description/VLA_Bot_FOR_URDF_V2/meshes/` (17 STL-файлов).
- Суставы манипуляторов (14 в URDF): `base_link` → `shoulder_l/r` → `column_arm_l/r` → `upper_arm_l/r` → `lower_arm_l/r` → `wrist_l/r` → `gripper_l/r` → `jaw_l/r`.
- Суставы головы (2 DOF): `head_yaw` (`±165°`), `head_pitch` (`-50°..+40°`). Камеры: `Camera_top`, `Camera_mid`.

## 3. Топики и Actions ROS 2

### 3.1. База, навигация и миссии

| Интерфейс | Тип | Источник → потребитель |
| :--- | :--- | :--- |
| `/cmd_vel` | `geometry_msgs/Twist` | Nav2 / teleop / fine_align → `swerve_driver` (watchdog 0.5 с) |
| `/base/estop` | `std_msgs/Bool` | `stop_base.sh` / кнопка → `swerve_driver`, `lift_driver`, `mission_bt`, `clean_kitchen_table` |
| `/lio_odom` | `nav_msgs/Odometry` | `lio_odom_bridge` (из Point-LIO `/aft_mapped_to_init`) → `base_ekf` |
| `/wheel_odom` | `nav_msgs/Odometry` | `swerve_driver` (v2/F767) → `base_ekf` |
| `/odom` + TF `odom→base_footprint` | `nav_msgs/Odometry` | `base_ekf` (`robot_localization`) → Nav2 |
| `/swerve/state` | `household_interfaces/SwerveState` | `swerve_driver` → диагностика |
| `/scan` | `sensor_msgs/LaserScan` | `pointcloud_to_laserscan` из `/unilidar/cloud` → AMCL / `slam_toolbox` |
| `lift/move` | `household_interfaces/action/MoveLift` | `lift_driver` ← `mission_bt` |
| `/lift/height` | `std_msgs/Float32` (м) | `lift_driver` |
| `navigate_to_pose`, `drive_on_heading`, `spin` | `nav2_msgs` actions | Nav2 ← `mission_bt` / `clean_kitchen_table` |
| `run_policy` | `vla_interfaces/action/RunPolicy` | `lerobot_ros2` ← `mission_bt` |
| `arm/move_to_named_pose` | `household_interfaces/action/MoveToNamedPose` | стек рук ← `mission_bt` |
| `/mission/command` | `std_msgs/String` | оператор / голос → `mission_bt` / `clean_kitchen_table` |
| `/mission/status` | `household_interfaces/MissionStatus` | `mission_bt` → статус миссии |
| Точки POI | `~/household_maps/locations.yaml` | `save_location` / `poi_editor` → `mission_bt`, `clean_kitchen_table`, `visit_poi.py` |

### 3.2. Восприятие (`household_perception`)

| Интерфейс | Тип | Назначение |
| :--- | :--- | :--- |
| `/camera/color/image_raw` | `sensor_msgs/Image` | Вход RGB от RealSense D435 |
| `/camera/aligned_depth_to_color/image_raw` | `sensor_msgs/Image` | Выровненная глубина D435 (`use_depth:=true`) |
| `/camera/color/camera_info` | `sensor_msgs/CameraInfo` | Калибровка камеры |
| `/perception/detections` | `vision_msgs/Detection2DArray` | Детекции YOLO11m-seg |
| `/perception/detections_json` | `std_msgs/String` | JSON детекций (`class_name`, `score`, `bbox`, `position_cam_m`, `position_base_m`) для `grasp_bridge` и `clean_kitchen_table` |
| `/perception/target_pose` | `geometry_msgs/PoseStamped` | 3D-поза цели с максимальным `score` |
| `/perception/debug_image` | `sensor_msgs/Image` | Аннотированное изображение (рендерится при наличии подписчика) |

Классы детектора: `can`, `cup`, `bowl`, `trash_bin`, `sink` (вспомогательный 6-й класс `other_vessel` отфильтровывается на постобработке).

### 3.3. Голосовое пробуждение и команды (`koda_wakeword`)

Модель wakeword лежит в `ros2_ws/src/koda_wakeword/models/koda.onnx` (синхронизируется с `my_custom_model/koda.onnx` в ветке `wakeword`), офлайн ASR — в `ros2_ws/src/koda_wakeword/models/vosk-model-small-en-us-0.15`.

| Направление | Топик | Тип | Назначение |
| :--- | :--- | :--- | :--- |
| Вход (`use_microphone:=false`) | `/audio/raw` | `std_msgs/Int16MultiArray` | 16 кГц, 16-bit mono PCM (чанки по 1280 отсчётов / 80 мс) |
| Выход | `/koda/wakeword_detected` | `std_msgs/Bool` | Срабатывание слова `Koda` |
| Выход | `/koda/wakeword_score` | `std_msgs/Float32` | Уверенность модели `[0.0..1.0]` |
| Выход | `/koda/wakeword_event` | `std_msgs/String` | JSON с `timestamp`, `score` и именем модели |
| Выход | `/koda/voice_command` | `std_msgs/String` | Распознанная команда после wakeword |
| Выход | `/koda/voice_intent` | `std_msgs/String` | JSON с текстом, разобранным интентом и `timestamp` |

## 4. Стык ROS 2 ↔ манипуляция (`manipulation/`)

- Узел `clean_kitchen_table` запускает фоновый процесс `manipulation/can_grasp_dataset/scripts/arm_worker.py` внутри conda-окружения `lerobot` (через `manipulation/can_grasp_dataset/run.sh`).
- `arm_worker.py` и `vla_can_grasp/hardware.py` импортируют плагин `lerobot_robot_vla_arms` (`manipulation/lerobot_robot_vla_arms/`), регистрирующий типы `extended_so101_follower` и `extended_so101_leader` (7 DOF: `base_pan` + 6 суставов SO-101).
- Перед запуском ACT-захвата `grasp_bridge` останавливает ROS-узел RealSense D435 и `yolo_detector`, чтобы освободить USB-камеру и GPU Jetson для `pyrealsense2` и PyTorch.
- Поиск пути `can_grasp_dataset` идёт в порядке: переменная `CAN_GRASP_DIR` → путь из `table_demo.yaml` (`~/can_grasp_dataset`) → автопоиск `<repo>/manipulation/can_grasp_dataset`.

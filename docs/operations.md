# Шпаргалка запуска и калибровки на Jetson Orin

Рабочие команды для повседневных тестов робота **VLA_Bot** на **NVIDIA Jetson Orin**. Во всех ROS 2 терминалах сначала выполните `source_robot` (функция добавляется в `~/.bashrc` скриптом `scripts/setup_jetson_orin.sh`).

Режим питания Jetson на максимум:

```bash
sudo nvpmodel -m 0 && sudo jetson_clocks
nvpmodel -q
```

Правило работы с камерой RealSense D435: не запускайте `live_detection.launch.py` одновременно с `clean_kitchen_table`, `grasp_bridge` или `can_grasp_dataset/run.sh infer` — USB-интерфейс D435 держит только один процесс.

## 1. Аварийная остановка и парковка рук

| Действие | Команда |
| :--- | :--- |
| Включить E-Stop базы и лифта | `ros2_ws/src/household_bringup/scripts/stop_base.sh` |
| Снять E-Stop | `ros2_ws/src/household_bringup/scripts/stop_base.sh release` |
| Остановить миссию или руки | `Ctrl+C` в терминале (снимает момент с сервоприводов) |
| Припарковать руку в `HOME` с открытием схвата | `cd manipulation/can_grasp_dataset && ./run.sh scripts/park_arm.py --arm right --open` |
| Припарковать руку в `HOME`, сохранив хват | `cd manipulation/can_grasp_dataset && ./run.sh scripts/park_arm.py --arm right` |
| Немедленно снять момент (придерживайте руку) | `cd manipulation/can_grasp_dataset && ./run.sh scripts/park_arm.py --arm right --torque-off` |
| Развести обе руки в `SCAN_WIDE` и удерживать | `cd manipulation/can_grasp_dataset && ./run.sh scripts/spread_arms.py --hold` |

Для левой руки передайте `--arm left`.

## 2. Картографирование, навигация и POI

### Съёмка новой карты

```bash
# Терминал 1 (Jetson) — база F767 + L2 + Point-LIO + SLAM Toolbox:
ros2_ws/src/household_bringup/scripts/manual_mapping.sh start rviz:=false

# Терминал 2 (Jetson) — ручное вождение и автосохранение карты по Ctrl+C:
ros2_ws/src/household_bringup/scripts/manual_mapping.sh drive

# Ноутбук (при необходимости) — удалённый RViz2:
bash scripts/rviz_remote.sh
```

Либо сохранить карту вручную в любой момент:

```bash
ros2 run nav2_map_server map_saver_cli -f ~/household_maps/test_map --fmt pgm --free 0.196 --occ 0.65
```

### Навигация по сохранённой карте (MPPI Omni)

```bash
# Терминал 1 (Jetson):
ros2 launch household_bringup robot.launch.py \
  mode:=navigation base_profile:=f767 controller:=omni \
  map:=$HOME/household_maps/test_map.yaml rviz:=false

# Изменение отступа footprint (по умолчанию 0.05 м):
ros2 launch household_bringup robot.launch.py \
  mode:=navigation base_profile:=f767 controller:=omni \
  map:=$HOME/household_maps/test_map.yaml footprint_padding:=0.03 rviz:=false

# Резервный контроллер Regulated Pure Pursuit (только движение вперёд):
ros2 launch household_bringup robot.launch.py \
  mode:=navigation base_profile:=f767 controller:=demo \
  map:=$HOME/household_maps/test_map.yaml rviz:=false
```

После запуска навигации задайте начальную позу в RViz кнопкой **2D Pose Estimate**.

### Точки интереса (`~/household_maps/locations.yaml`)

Подведите робота в нужную точку с клавиатуры, остановите телеоп и сохраните POI:

```bash
ros2 run household_navigation save_location home
ros2 run household_navigation save_location kitchen_table --type table --xy-tol 0.025 --yaw-tol-deg 2.5
ros2 run household_navigation save_location sink          --xy-tol 0.04  --yaw-tol-deg 3.0
ros2 run household_navigation save_location trash_bin     --xy-tol 0.04  --yaw-tol-deg 3.0
```

Проверка переезда и точной доводки (Stage-1 Nav2 + Stage-2 swerve fine-dock):

```bash
python3 scripts/visit_poi.py --list
python3 scripts/visit_poi.py kitchen_table
python3 scripts/visit_poi.py sink trash_bin home
```

Боковой стрейф с контролем препятствий по `/scan` (`+` влево, `-` вправо, метры):

```bash
ros2 run household_navigation fine_align --strafe 0.15
ros2 run household_navigation fine_align --strafe -0.15
```

## 3. Детекция YOLO11m-seg (TensorRT / ONNX)

```bash
# Одноразовая сборка TensorRT FP16 .engine в ~/.cache/household_perception/:
ros2 run household_perception build_trt_engine --workspace-mb 512

# Сборка .engine под отдельный файл весов (например v6):
ros2 run household_perception build_trt_engine \
  --onnx ros2_ws/src/household_perception/weights/yolo11m_seg_6class_v6_aux_fp16.onnx \
  --workspace-mb 512

# Онлайн-детекция с RealSense D435 без GUI на Jetson:
ros2 launch household_perception live_tensorrt.launch.py camera:=realsense use_depth:=true view:=false

# Просмотр /perception/debug_image с ноутбука:
bash scripts/view_yolo_remote.sh
```

## 4. Калибровка рук, позы и траектории сброса

Все команды выполняются из `manipulation/can_grasp_dataset/`:

```bash
cd manipulation/can_grasp_dataset
```

Запись лимитов суставов из калибровки LeRobot (`~/.cache/huggingface/lerobot/calibration/`) в `config/arm_*.yaml`:

```bash
./run.sh scripts/seed_safety_limits.py --arm right --write
./run.sh scripts/seed_safety_limits.py --arm left  --write
```

Калибровка порогов схвата под `can`, `cup`, `bowl`:

```bash
./run.sh scripts/calibrate_gripper.py --arm right --object can  --repeats 5
./run.sh scripts/calibrate_gripper.py --arm right --object cup  --repeats 5
./run.sh scripts/calibrate_gripper.py --arm right --object bowl --repeats 5
./run.sh scripts/calibrate_gripper.py --arm left  --object can  --repeats 5
```

Запись именованных поз вручную со снятым моментом (лидер-рука не нужна; удерживайте руку и жмите `Enter`, `s` — пропуск):

```bash
./run.sh scripts/record_pose.py --arm right --teach --force HOME PICK_START SCAN_WIDE TRANSPORT_CAN TRANSPORT_CUP TRANSPORT_BOWL
./run.sh scripts/record_pose.py --arm left  --teach --force HOME PICK_START SCAN_WIDE TRANSPORT_CAN TRANSPORT_CUP TRANSPORT_BOWL
```

Запись и проверка траекторий сброса в `config/trajectories/<name>.json` (клавиши: `Enter`/`c` — точка переноса, `v` — вертикально, `o` — раскрыть схват, `e` — быстрый возврат пустой руки, `h` — добавить `HOME` и сохранить, `u` — отмена точки, `q` — выход):

```bash
./run.sh scripts/record_trajectory.py --arm right --name sink_right --force
./run.sh scripts/record_trajectory.py --arm left  --name sink_left  --force
./run.sh scripts/record_trajectory.py --arm right --name bin_right  --force
./run.sh scripts/record_trajectory.py --arm left  --name bin_left   --force

# Проверка по лимитам без движения:
./run.sh scripts/exec_waypoints.py --arm right --name sink_right --dry-run

# Воспроизведение на роботе:
./run.sh scripts/exec_waypoints.py --arm right --name sink_right
```

## 5. Отдельная проверка ACT-политик и мостов

Остановите live-детекцию YOLO перед запуском:

```bash
cd manipulation/can_grasp_dataset
./run.sh infer --no-hud --arm right --object can  --model ~/outputs/can_right_v2
./run.sh infer --no-hud --arm right --object cup  --model ~/outputs/cup_right_v1
./run.sh infer --no-hud --arm right --object bowl --model ~/outputs/bowl_right_v1
./run.sh infer --no-hud --arm left  --object cup  --model ~/outputs/cup_left_v1
./run.sh infer --no-hud --arm left  --object bowl --model ~/outputs/bowl_left_v1
```

Клавиши в терминале `infer --no-hud`: `Enter` — старт/повтор, `o` — открыть схват, `s` — `PICK_START`, `h` — `HOME`, `q` — выход со снятием момента.

Отдельная проверка сканирования, захвата и сброса через ROS 2 мосты:

```bash
ros2 run household_perception grasp_bridge --scan-only --frames 4
ros2 run household_perception grasp_bridge --no-strafe
ros2 run household_perception dropoff_bridge --arm right --object bowl --scan-only
ros2 run household_perception dropoff_bridge --arm right --object bowl --mode trajectory
```

## 6. Автономная уборка стола (`clean_kitchen_table`)

1. В терминале 1 на Jetson запустите навигацию (`robot.launch.py mode:=navigation base_profile:=f767 controller:=omni`) и задайте начальную позу в RViz.
2. В терминале 2 на Jetson выполните проверку и запуск миссии:

```bash
# Предполётная проверка без движения:
ros2 run household_perception clean_kitchen_table --dry-run

# Тест на один предмет одной рукой:
ros2 run household_perception clean_kitchen_table --single-hand --max-objects 1

# Полный цикл уборки стола (перенос двумя руками, до 3 предметов):
ros2 run household_perception clean_kitchen_table --max-objects 3

# Ожидание команды из ROS 2 (/mission/command):
ros2 run household_perception clean_kitchen_table --listen
# Отправка команды из другого терминала:
ros2 topic pub --once /mission/command std_msgs/msg/String "{data: 'clean_kitchen_table'}"
```

Основные флаги: `--single-hand`, `--max-objects N`, `--skip-initial-nav`, `--no-strafe`, `--search-strafes 4`, `--search-step-m 0.18`, `--table-backup-m 0.10`, `--verify-pick`, `--no-return-home`, `--dropoff-mode {trajectory,ik,auto}`.

## 7. Основные конфиги

| Файл | За что отвечает |
| :--- | :--- |
| `ros2_ws/src/household_perception/config/table_demo.yaml` | Пути к ACT-чекпоинтам, `num_steps`/`hz_rate`, лимиты стрейфа, порог `sink_conf_threshold: 0.47`, `yolo_model`, траектории сброса |
| `ros2_ws/src/household_base/config/base_f767.yaml` | Порт F767, порядок колёс, геометрия шасси и watchdog |
| `ros2_ws/src/household_base/config/base_slow.yaml` | Ограничения скорости и ускорения базы (`0.16 м/с`, `0.45 рад/с`) |
| `ros2_ws/src/household_navigation/config/nav2_slow.yaml` | Скорости MPPI Omni и заднего хода (`vx_min: -0.08`, `vy_max: 0.14`) |
| `manipulation/can_grasp_dataset/config/arm_right.yaml` и `arm_left.yaml` | Порты рук, лимиты суставов, пороги схвата и именованные позы |
| `~/household_maps/locations.yaml` | Координаты точек POI (`home`, `kitchen_table`, `sink`, `trash_bin`) и допуски парковки |

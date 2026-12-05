# TaP-Coda

Бортовое ПО сервисного робота **VLA_Bot** (`household_bot`) под **NVIDIA Jetson Orin** (JetPack 6.2, Ubuntu 22.04 `aarch64`, ROS 2 Humble).

Репозиторий переносит из исходного монорепо `Allozavra/robocup` только пакеты, нужные для работы робота на Jetson, без Git-сабмодулей и Git LFS. Максимальный файл в истории — 42,9 МБ (`yolo11m_seg_6class_v5_aux_fp16.onnx`). Тяжёлые CAD-сборки, MATLAB/Simscape и медиафайлы в репозиторий не входят.

## Ветки репозитория

Подпроекты исходного репозитория вынесены в отдельные ветки. Клонировать на Jetson нужно ветку `main` — в ней собрано всё, что требуется для сборки и запуска на борту.

| Ветка | Назначение | Нужна на Jetson |
| :--- | :--- | :--- |
| `main` | Единый рабочий проект для Jetson Orin (`ros2_ws`, `manipulation`, `scripts`, `docs`) | Да (по умолчанию) |
| `ros2` | Автономный подпроект из 10 пакетов ROS 2 Humble | Входит в `main` |
| `manipulation` | Пакеты манипуляции `can_grasp_dataset` и плагин `lerobot_robot_vla_arms` | Входит в `main` |
| `firmware` | Прошивки STM32 (`swerve_base_f767`, `lift_stepper_f411`, `swerve_base_f401`, `swerve_master_f401`, `swerve_wheel_f103`) | Нет (прошивка с ПК) |
| `wakeword` | Обучение и оценка модели стартового слова `Koda` (`openWakeWord`) | Нет (`koda.onnx` уже в `main`) |

Если на Jetson не нужна история других веток, клонируйте только `main`:

```bash
git clone --single-branch -b main git@github.com:ivanovilia/TaP-Coda.git
```

Чтобы переключиться на прошивки или обучение wakeword на рабочем ПК:

```bash
git checkout firmware
git checkout wakeword
```

## Состав ветки `main`

```text
TaP-Coda/
├── docs/
│   ├── interfaces.md                    # Протоколы STM32, URDF, топики и actions ROS 2
│   ├── operations.md                    # Команды запуска, калибровки и E-Stop на Jetson
│   ├── navigation_f767.md               # Навигация на NUCLEO-F767ZI, Unitree L2 и Point-LIO
│   ├── navigation_plan.md               # Архитектура навигации и карты
│   ├── known_issues_f767_navigation.md  # Известные ограничения F767 и Point-LIO
│   └── handheld_test.md                 # Проверка навигации с рук (ноутбук + L2)
├── scripts/
│   ├── setup_jetson_orin.sh             # Полная установка окружения и сборка на Jetson Orin
│   ├── deploy_to_jetson.sh              # Синхронизация репозитория с ноутбука на Jetson по SSH
│   ├── rviz_remote.sh                   # Удалённый RViz2 с ноутбука
│   ├── view_yolo_remote.sh              # Просмотр /perception/debug_image с ноутбука
│   └── visit_poi.py                     # Переезд и проверка сохранённых точек POI
├── ros2_ws/src/
│   ├── household_interfaces/            # Сообщения и actions базы, лифта и миссий
│   ├── household_bot_description/       # URDF (VLA_Bot_FOR_URDF_V2) и 17 STL-мешей
│   ├── household_base/                  # Драйверы 4WD swerve (F767/v2/v1) и лифта (F411)
│   ├── household_navigation/            # Мост Point-LIO, EKF, конфиги Nav2, fine_align, POI
│   ├── household_perception/            # YOLO11m-seg (TensorRT/ONNX), clean_kitchen_table, IK
│   ├── household_bt/                    # Дерево поведения миссий (py_trees) и голосовые интенты
│   ├── household_bringup/               # Launch-файлы запуска робота и сервисные скрипты
│   ├── koda_wakeword/                   # Детектор слова «Koda» (koda.onnx) + офлайн ASR Vosk
│   ├── vla_interfaces/                  # Action-интерфейс RunPolicy
│   └── lerobot_ros2/                    # ROS 2 action-сервер и клиент для политик LeRobot
└── manipulation/
    ├── can_grasp_dataset/               # Инференс ACT (arm_worker, infer_can_grasp), конфиги рук и траектории
    └── lerobot_robot_vla_arms/          # Плагин LeRobot для двух 7-DOF рук SO-101 (+base_pan)
```

## Аппаратная конфигурация

- Бортовой компьютер: NVIDIA Jetson Orin (JetPack 6.2, L4T R36.5, CUDA 12.6).
- Мобильная база: 4WD swerve на плате STM32 `NUCLEO-F767ZI` (протокол v2 по ST-LINK USB VCP, 4 мотор-колеса Waveshare DDSM115 по RS485, 4 рулевых сервопривода Feetech ST3215).
- Лидар и одометрия: Unitree L2 по Ethernet (`192.168.1.62`, хост `192.168.1.2/24`), Point-LIO и `robot_localization` EKF.
- Камеры: Intel RealSense D435 на голове робота и две USB-камеры на запястьях рук.
- Манипуляторы: две 7-DOF руки SO-101 (6 базовых суставов + `base_pan` с ID 7) на сервоприводах Feetech STS3215.
- Голос: микрофон 16 кГц, модель `koda.onnx` (openWakeWord) и офлайн-распознаватель речи Vosk (`vosk-model-small-en-us-0.15`).

## Установка на Jetson Orin

1. Клонируйте репозиторий на Jetson:

```bash
git clone --single-branch -b main git@github.com:ivanovilia/TaP-Coda.git ~/TaP-Coda
cd ~/TaP-Coda
```

2. Запустите скрипт установки. Он ставит udev-правила, ROS 2 Humble, Nav2, RealSense, Unitree L2 SDK (`aarch64`), Point-LIO с патчем `imu_meas_omg_cov: 1000.0`, собирает `ros2_ws`, разворачивает Miniforge3 с окружением `lerobot` (Python 3.10, PyTorch 2.8.0 `cu126`, LeRobot), устанавливает `lerobot_robot_vla_arms` и `vla-can-grasp`, копирует базовые калибровки и добавляет в `~/.bashrc` функции `source_robot` и `source_lerobot`.

```bash
bash scripts/setup_jetson_orin.sh
```

Доступны частичные режимы установки:

```bash
bash scripts/setup_jetson_orin.sh --nav-only    # Только ОС, ROS 2, Unitree L2, Point-LIO, ros2_ws
bash scripts/setup_jetson_orin.sh --manip-only  # Только Miniforge3, CUDA PyTorch, LeRobot, плагин рук
bash scripts/setup_jetson_orin.sh --skip-eth    # Пропустить настройку Ethernet-профиля unitree-l2
```

3. После завершения перезайдите в сессию (или перезагрузите Jetson), чтобы применились группы `dialout`, `video`, `plugdev`, `audio`, и проверьте окружение:

```bash
source_robot
ros2 pkg list | grep -E "household_|koda_wakeword|lerobot_ros2|vla_interfaces"
```

Для Jetson Orin на максимальной производительности перед запуском миссий переключите питание в режим `MAXN`:

```bash
sudo nvpmodel -m 0 && sudo jetson_clocks
```

## Что нужно положить на Jetson отдельно

В Git не хранятся персональные карты помещений и веса обученных ACT-политик (они занимают гигабайты и зависят от конкретного помещения и стенда):

- Карта помещения и точки интереса: `~/household_maps/<map>.yaml`, `~/household_maps/<map>.pgm` и `~/household_maps/locations.yaml`. Для базового теста в пакет `household_bringup` вложена карта `maps/flat.yaml`.
- Чекпоинты обученных ACT-политик манипуляции: `~/outputs/can_right_v2`, `~/outputs/cup_right_v1`, `~/outputs/bowl_right_v1`, `~/outputs/cup_left_v1`, `~/outputs/bowl_left_v1` (пути задаются в `ros2_ws/src/household_perception/config/table_demo.yaml`).
- Детектор объектов: в `ros2_ws/src/household_perception/weights/` уже лежит `yolo11m_seg_6class_v5_aux_fp16.onnx`. TensorRT `.engine` собирается один раз на целевом Jetson в `~/.cache/household_perception/`. Если положить рядом `yolo11m_seg_6class_v6_aux_fp16.onnx`, `clean_kitchen_table` подхватит его автоматически.

## Быстрый запуск на роботе

Подключите окружение в каждом новом терминале командой `source_robot`.

Аварийная остановка базы и лифта (защёлка E-Stop):

```bash
ros2_ws/src/household_bringup/scripts/stop_base.sh
ros2_ws/src/household_bringup/scripts/stop_base.sh release
```

Проверка базы на вывешенных колёсах:

```bash
ros2 launch household_bringup robot.launch.py mode:=base base_profile:=f767
ros2 topic echo /swerve/state --once
```

Построение карты нового помещения (в первом терминале запуск, во втором телеоп с клавиатуры и сохранение карты):

```bash
ros2_ws/src/household_bringup/scripts/manual_mapping.sh start
ros2_ws/src/household_bringup/scripts/manual_mapping.sh drive
```

Автономная навигация на сохранённой карте (контроллер MPPI Omni):

```bash
ros2 launch household_bringup robot.launch.py \
  mode:=navigation base_profile:=f767 controller:=omni \
  map:=$HOME/household_maps/test_map.yaml rviz:=false
```

Предварительная сборка TensorRT-движка для YOLO11m-seg (выполняется один раз на Jetson):

```bash
ros2 run household_perception build_trt_engine --workspace-mb 512
```

Запуск автономного сценария уборки стола (`clean_kitchen_table`) при работающей навигации:

```bash
# Предполётная проверка POI, чекпоинтов ACT и траекторий без движения
ros2 run household_perception clean_kitchen_table --dry-run

# Рабочий запуск (до 3 предметов, перенос двумя руками)
ros2 run household_perception clean_kitchen_table --max-objects 3

# Режим ожидания команды по топику /mission/command
ros2 run household_perception clean_kitchen_table --listen
```

Не запускайте `household_perception` live-детекцию одновременно с `clean_kitchen_table`, `grasp_bridge` или `can_grasp_dataset/run.sh infer`: камеру RealSense D435 по USB держит только один процесс.

Запуск голосового модуля (стартовое слово `Koda` + Vosk ASR):

```bash
ros2 launch koda_wakeword wakeword.launch.py threshold:=0.5
```

Подробные команды калибровки рук, записи поз и траекторий, проверки POI и удалённого RViz собраны в [docs/operations.md](docs/operations.md). Протоколы обмена с STM32 и контракты топиков ROS 2 описаны в [docs/interfaces.md](docs/interfaces.md).

## Офлайн-тесты без железа

```bash
# Тесты ROS 2 пакетов навигации, bringup, базы, BT и восприятия
PYTHONPATH=ros2_ws/src/household_navigation:ros2_ws/src/household_bringup:ros2_ws/src/household_perception:ros2_ws/src/household_base:ros2_ws/src/household_bt \
  python3 -m pytest -p no:launch_testing \
    ros2_ws/src/household_base/test \
    ros2_ws/src/household_navigation/test \
    ros2_ws/src/household_bringup/test \
    ros2_ws/src/household_perception/test \
    ros2_ws/src/household_bt/test

# Тесты модуля манипуляции (в окружении lerobot)
cd manipulation/can_grasp_dataset && ./run.sh -m unittest discover -s tests -t . -v
cd ../lerobot_robot_vla_arms && ./run.sh test
```

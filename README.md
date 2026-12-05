# TaP-Coda — ветка `manipulation`

Подпроект манипуляции и политик ACT для двух 7-DOF рук SO-101 робота **VLA_Bot** (`household_bot`) на сервоприводах Feetech STS3215 (6 суставов руки + основание `base_pan` с ID 7). На ветке `main` эти же модули лежат в каталоге `manipulation/`.

## Состав ветки

| Каталог | Пакет Python | Назначение |
| :--- | :--- | :--- |
| `lerobot_robot_vla_arms/` | `lerobot_robot_vla_arms` | Плагин LeRobot для одиночных и двуруких 7-DOF рук (`extended_so101_follower`, `extended_so101_leader`, `bi_extended_so101_follower`, `bi_extended_so101_leader`), пошаговая настройка `steps/`, udev и калибровка |
| `can_grasp_dataset/` | `vla-can-grasp` | Конечный автомат захвата и инференса ACT (`arm_worker.py`, `infer_can_grasp.py`), откалиброванные конфиги `arm_left.yaml` / `arm_right.yaml`, сохранённые траектории сброса (`bin_*.json`, `sink_*.json`), запись и сборка датасетов для `can`, `cup`, `bowl` |

Узел ROS 2 `clean_kitchen_table` (ветки `main` и `ros2`) запускает `can_grasp_dataset/scripts/arm_worker.py`, а тот импортирует `lerobot_robot_vla_arms`. Оба пакета должны стоять в одном conda-окружении `lerobot`.

## Установка в окружение `lerobot`

```bash
conda activate lerobot
pip install --no-deps -e lerobot_robot_vla_arms
pip install --no-deps -e can_grasp_dataset

# Скопировать базовые калибровки без перезаписи существующих
mkdir -p ~/.cache/huggingface/lerobot/calibration
cp -rn can_grasp_dataset/config/calibration/. ~/.cache/huggingface/lerobot/calibration/
```

На чистом Jetson Orin окружение `lerobot` с PyTorch 2.8.0 (`cu126`) и LeRobot ставится автоматически командой `bash scripts/setup_jetson_orin.sh --manip-only` из ветки `main`.

## Проверка и запуск

Все скрипты в `can_grasp_dataset/` запускаются через `./run.sh`: скрипт убирает ROS-пути из `PYTHONPATH` и вызывает Python из `~/miniforge3/envs/lerobot`.

```bash
cd can_grasp_dataset

# Парковка правой руки в HOME и открытие схвата
./run.sh scripts/park_arm.py --arm right --open

# Проверка сохранённой траектории сброса по лимитам (без движения)
./run.sh scripts/exec_waypoints.py --arm right --name sink_right --dry-run

# Автономный инференс обученной ACT-политики (headless)
./run.sh infer --no-hud --arm right --object can --model ~/outputs/can_right_v2
```

## Офлайн-тесты без железа

```bash
cd can_grasp_dataset && ./run.sh -m unittest discover -s tests -t . -v
cd ../lerobot_robot_vla_arms && ./run.sh test
```

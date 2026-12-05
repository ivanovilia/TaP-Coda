# `robocup-lerobot` — 2× 7-DOF LeRobot для `VLA_Bot` (`household_bot`)

Чистый LeRobot-плагин (`lerobot_robot_vla_arms`) и набор скриптов для калибровки, генерации стандартных конфигов `draccus`, безопасного телеопа, записи датасетов и обучения политик (**ACT**, **SmolVLA**) для двурукого робота **VLA_Bot** (2 манипулятора SO-101 + дополнительная степень подвижности `base_pan` на сервоприводе Feetech STS3215 с `ID = 7` в основании каждой руки, итого **7 DOF на руку / 14 DOF на обе руки**).

---

## Зарегистрированные типы в стандартном LeRobot (`0.6.2`)

После `./install.sh` пакет устанавливается в Conda-окружение `lerobot` в editable-режиме и автоматически подхватывается `register_third_party_plugins()` во **всех** стандартных утилитах (`lerobot-calibrate`, `lerobot-teleoperate`, `lerobot-record`, `lerobot-train`, `lerobot-rollout`, `lerobot-setup-motors`):

| Тип (`--robot.type` / `--teleop.type`) | Назначение | Суставы по умолчанию |
| :--- | :--- | :--- |
| `extended_so101_follower` | Одиночная 7-DOF рука-фолловер (12 В) | `base_pan` (7), `shoulder_pan` (1) .. `gripper` (6) |
| `extended_so101_leader` | Одиночная 7-DOF рука-лидер (5 В) | `base_pan` (7), `shoulder_pan` (1) .. `gripper` (6) |
| `bi_extended_so101_follower` | Двурукий 14-DOF фолловер (`left_*` + `right_*`) | `left_base_pan` .. `right_gripper` (14 DOF) |
| `bi_extended_so101_leader` | Двурукий 14-DOF лидер (`left_*` + `right_*`) | `left_base_pan` .. `right_gripper` (14 DOF) |

> **Важно:** `bi_extended_so101_follower` и одиночный `extended_so101_follower` читают и пишут **одни и те же** файлы калибровки в `~/.cache/huggingface/lerobot/calibration/robots/extended_so101_follower/<id>.json` (аналогично для лидеров). Поэтому калибровать руки можно **по одной** (что физически гораздо удобнее и безопаснее), а затем сразу запускать двурукий телеоп, запись датасета и обучение!

---

## Ноутбук телеопа: всё по шагам (`steps/`)

Все устройства телеопа и зрения подключаются к одному ноутбуку (Ubuntu 22.04): 4 руки (2 лидера 5 В + 2 фолловера 12 В, у каждой 7 DOF с азимутальным `base_pan`), 2 глобал-шаттер камеры на запястьях (UVC) и верхняя Intel RealSense. Каждый шаг — отдельный короткий скрипт, все они вызывают `./run.sh <подкоманда>`:

| Скрипт | Что делает |
| :--- | :--- |
| `./steps/00_install.sh` | apt-пакеты (`v4l-utils`, `ffmpeg`, `rsync`, `zstd`…), Miniforge + env `lerobot` (Python 3.12, LeRobot с `feetech,intelrealsense,smolvla`), плагин, тесты. Своя версия LeRobot: `LEROBOT_PIP_SPEC="lerobot[...]==X"` |
| `./steps/01_scan.sh` | Список всех шин/камер/RealSense (ID сервоприводов, **напряжение питания → лидер или фолловер**), затем мастер привязки ролей **без выдёргивания кабелей**: «пошевели левым лидером» → определяется по движению энкодеров; «закрой рукой объектив левой запястной камеры» → по падению яркости; RealSense — по серийному номеру. Пишет `config/robot.yaml`, `config/device_identity.yaml`, пересобирает `config/lerobot/*.yaml` |
| `./steps/02_permissions.sh` | (sudo) udev-правила `/etc/udev/rules.d/99-vla-bot.rules`: постоянные имена `/dev/vla_bot/{left,right}_{follower,leader}`, `/dev/vla_bot/cam_{left,right}_wrist`, права `0666` на все адаптеры Feetech, UVC-камеры и RealSense, `ID_MM_DEVICE_IGNORE` (ModemManager не трогает порты), группы `dialout/video/plugdev`; переключает `robot.yaml` на `/dev/vla_bot/*`. Больше никаких `sudo chmod` после перезагрузки |
| `./steps/03_calibrate.sh` | Калибровка LeRobot по одной руке (`./steps/03_calibrate.sh right-follower`, только азимут: `... left-follower --calibrate-motors base_pan`), затем проверка EEPROM |
| `./steps/04_test_hardware.sh` | Диагностика (`./run.sh check --ping`), мозаика всех камер с реальным FPS (`./run.sh cameras`), углы рук с выключенным моментом |
| `./steps/05_teleop.sh` | Двуручный телеоп **с видео со всех камер** в одном окне. Фолловеры плавно подъезжают к лидерам, дальше повторяют их **без ограничения скорости/ускорения** (остаются только пределы суставов). `--rate-limit` / `--speed 120` возвращают ограничитель |
| `./steps/06_record.sh "задача" [--episodes N] [--depth] [--resume]` | Запись датасета стандартным `lerobot-record` (14 DOF + все включённые камеры, Rerun-вьюер). `--depth` дополнительно пишет глубину RealSense (`top_depth`, uint16 мм, `is_depth_map`) — **опционально**, `robot.yaml` не меняется. Существующая папка датасета не перезаписывается (добавляется метка времени) |
| `./steps/07_export.sh DATASET... user@train-pc:~/datasets/` | Перенос на ПК для обучения (`rsync`, докачка) или архив на флешку |
| `./steps/08_train.sh` | (на ПК обучения) ACT / SmolVLA: `RUN=act-scratch DATASET=... REPO_ID=... ./steps/08_train.sh` |
| `./steps/09_infer.sh MODEL [--task ...] [--dry-run]` | Инференс на роботе через `SafetyClamp` (здесь ограничитель скорости включён) с окном камер; лишние для политики камеры (например глубина) отбрасываются, отсутствующие — ошибка |

**Почему фолловер не «прыгает» при старте записи/инференса.** У `extended_so101_follower` есть `connect_sync_speed` (по умолчанию 60 град/с, `motor_defaults` в `robot.yaml`): после подключения первые команды ограничиваются по скорости, пока все суставы не окажутся в пределах `connect_sync_tolerance` (3°), затем команды идут напрямую. Работает и в стандартных `lerobot-record` / `lerobot-teleoperate` / `lerobot-rollout`. `connect_sync_speed: null` — выключить.

**Камеры.** `cameras.feeds` в `robot.yaml`: `top` (`backend: realsense`, `path_or_serial` = серийник, `use_depth: false`, опционально `exposure/gain/white_balance`), `left_wrist` / `right_wrist` (`backend: opencv`, MJPG 640×480@30). Две одинаковые глобал-шаттер камеры часто имеют одинаковый серийник — тогда они привязываются к **физическому USB-порту** (`/dev/v4l/by-path`, `ENV{ID_PATH}` в udev): после сканирования не переставляй их кабели между портами. Если RealSense на USB 2, скан предупредит. Включить глубину навсегда: `./run.sh config --camera-depth top=on --save-yaml`.

**Перенос на Jetson Orin (JetPack 6, aarch64).** Скрипты сканирования, udev, телеопа, записи и инференса не зависят от архитектуры. Отличается только установка: `install.sh --create-env` определяет Jetson, ставит CUDA-сборку `torch/torchvision` с индекса NVIDIA (`JETSON_TORCH_INDEX`, по умолчанию `jp6/cu126`), фиксирует её и только потом ставит LeRobot (иначе pip поставит CPU-колесо с PyPI). Подводные камни: LeRobot ≥0.7 требует Python 3.12, а колёса torch для JetPack в основном под 3.10 — нужна сборка torch под 3.12 или контейнер `jetson-containers` с LeRobot; `pyrealsense2` нужно собрать из исходников librealsense (`-DFORCE_RSUSB_BACKEND=ON -DBUILD_PYTHON_BINDINGS=ON`); SmolVLA на Orin запускать в fp16 и проверить FPS (на Orin Nano 8 ГБ памяти впритык, ACT — без проблем); запись датасетов (кодирование видео) лучше оставить на ноутбуке.

**Ubuntu 22.04 + CH340.** Если порт руки (`/dev/ttyUSB*`) пропадает сразу после подключения, его забирает `brltty`: `./steps/02_permissions.sh --remove-brltty`.

## Быстрый старт и пошаговая калибровка

> **Правило питания:** **Follower = 12 В**, **Leader = 5 В**. Никогда не путай блоки питания 12 В и 5 В!

### Шаг 1. Проверка окружения и привязка USB-портов (`/dev/serial/by-id/...`)
Подключи USB-кабели рук и запусти интерактивный мастер привязки портов (по очереди попросит выдернуть/вставить USB каждой руки, определит постоянный `/dev/serial/by-id/...`, пропингует сервы `1..7`, сохранит в `config/robot.yaml` и пересоберёт `config/lerobot/*.yaml`):

```bash
cd ~/Projects/robocup-lerobot
./run.sh ports --interactive
./run.sh check --discover --ping
```

### Шаг 2. (Только если новый мотор `base_pan` ещё не прошит на `ID = 7`)
Если на какой-то руке новый базовый мотор ещё имеет заводской `ID = 1`, оставь на шине **только его одного** (отключи шлейф остальных 6 моторов) и выполни:

```bash
./run.sh setup-motors left-follower --only-base-pan
# аналогично при необходимости для right-follower / left-leader / right-leader
```

Проверить, что на собранной руке отвечают все 7 сервоприводов (`ID 1..7`):
```bash
./run.sh setup-motors left-follower --scan
```

### Шаг 3. Стандартная калибровка LeRobot (`lerobot-calibrate`)
Рекомендуется калибровать по одной руке, чтобы свободно придерживать её двумя руками:

```bash
./run.sh calibrate left-follower
./run.sh calibrate right-follower
./run.sh calibrate left-leader
./run.sh calibrate right-leader
```
*(Либо сразу парой: `./run.sh calibrate followers` и `./run.sh calibrate leaders`, или напрямую стандартной командой `lerobot-calibrate --config_path=config/lerobot/calibrate_left_follower.yaml`.)*

**Как проходит стандартная калибровка каждой 7-DOF руки:**
1. Моторы переводятся в `Torque_Enable = 0` (рука расслаблена — придерживай её!). Если для этого `id` уже есть файл калибровки, нажми **`c` + `Enter`**, чтобы перегенерировать калибровку с нуля.
2. **Центр (Homing Offset):** поставь все суставы (включая поворотное основание `base_pan` и полуоткрытый схват `gripper`) в **середину безопасного рабочего диапазона** (так, чтобы кабели не натягивались, а рука не упиралась в корпус) и нажми **`Enter`**.
3. **Диапазоны (Range Min / Max):** плавно проведи рукой по очереди каждый из 6 записываемых суставов (`base_pan`, `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `gripper`) от одного безопасного края до другого (сустав `wrist_roll` — полнооборотный `0..4095`, его крутить не нужно). На экране в реальном времени бегут `MIN | POS | MAX`. Нажми **`Enter`** для завершения.
4. Скрипт автоматически:
   - записывает калибровку в моторы и **закрывает `Lock = 1` в EEPROM** с проверкой чтения (калибровка не слетит после выключения питания);
   - сохраняет JSON в `~/.cache/huggingface/lerobot/calibration/...` и делает резервную копию в `config/calibration/`;
   - пересчитывает программные лимиты безопасности `limits:` в `config/robot.yaml`.

### Шаг 4. Изменение конфигурации (при необходимости)
И генератор `make_lerobot_config.py`, и сама стандартная калибровка поддерживают изменение конфигурации без правки кода:

```bash
# Перекалибровать ТОЛЬКО base_pan на левом фолловере, сохранив суставы 1..6:
./run.sh calibrate left-follower --calibrate-motors base_pan

# Инвертировать направление base_pan на правом фолловере и пересобрать все конфиги:
./run.sh config --right-follower-inverted base_pan --save-yaml
./run.sh calibrate right-follower --calibrate-motors base_pan

# Поменять P/D/ускорение базового мотора или добавить/убрать сустав:
./run.sh config --base-pan-p 12 --base-pan-d 32 --base-pan-accel 30 --save-yaml
./run.sh config --extra-motor torso_yaw=8 --save-yaml
./run.sh config --no-base-pan   # режим обычной 6-DOF SO-101
```

### Шаг 5. Безопасная проверка и телеоп

```bash
# 1) Проверить совпадение EEPROM всех моторов с JSON-файлами (без движения):
./run.sh persist all --check

# 2) Проверить углы в реальном времени с ВЫКЛЮЧЕННЫМ моментом (двигаешь руками — смотришь градусы):
./run.sh teleop --read-only --arms both

# 3) Плавный безопасный двурукий телеоп (плавная синхронизация 30 град/с + SafetyClamp):
./run.sh teleop --arms both
# (или по одной паре: ./run.sh teleop --arms left | ./run.sh teleop --arms right)
# (или чистый стандартный CLI: ./run.sh teleop --standard --arms both)
```

### Шаг 6. Запись датасета, обучение и инференс

```bash
# Запись двуручного датасета (14 DOF):
./run.sh record --repo-id local/vla_bimanual_pick --task "Take the object with both hands" --episodes 30

# Smoke-тест и обучение ACT / SmolVLA:
SMOKE=1 ./run.sh train
RUN=act-scratch DATASET=~/datasets/vla_bimanual_tasks REPO_ID=local/vla_bimanual_tasks ./run.sh train
RUN=smolvla     DATASET=~/datasets/vla_bimanual_tasks REPO_ID=local/vla_bimanual_tasks ./run.sh train

# Проверка чекпоинта и запуск инференса через SafetyClamp:
./run.sh eval --model ~/outputs/act_vla_bimanual --dry-run
./run.sh eval --model ~/outputs/act_vla_bimanual --task "Take the object with both hands"
```

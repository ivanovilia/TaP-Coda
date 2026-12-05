# Запись датасета захвата предметов одной рукой (`VLA_Bot`: банка / стакан / миска)

Модуль `robot/can_grasp_dataset/` адаптирует архитектуру записи датасетов из [so101-cell](https://github.com/ivanovilia/so101-cell) (ветка `feat/ubuntu-deploy-restructure`) под платформу **VLA_Bot (`household_bot`)**:

- **Выбор предмета флагом (`--object can | cup | bowl`)** — предустановки задач (`task`), порогов проверки открытия схвата и тегов сессии для алюминиевой банки (`can`), стакана (`cup`) и миски (`bowl`, захват за край/ободок).
- **Одна рука за раз** (`--arm left` или `--arm right`) — независимые конфиги `config/arm_left.yaml` и `config/arm_right.yaml` (порты, лимиты, калибровка схвата, позы `HOME`/`PICK_START`, направление подъёма `lift_sign`).
- **Конечный автомат записи (FSM):**
  `SYNC` → `WAIT` (`GO TO START` / `PUT IT AWAY` / `HOLD STILL` / `ARMED`) → `RECORDING` → автосохранение (`SAVING`) / отмена с плавной парковкой в `HOME` (`PARKING` → `RETRY`) → `DONE`.
- **Автоматический старт эпизода (`StartGate`):** когда рука неподвижна в позе `PICK_START` — система автоматически переходит в `ARMED`, а запись начинается в момент первого движения оператора (с сохранением `0.2 с` pre-roll буфера).
- **Автоматический детект захвата и завершения эпизода (`GripMonitor` + `EndRule`):** отслеживает сжатие губок на банке (`HOLDING` с гистерезисом и проверкой `squeeze_margin`), фиксирует подъём `shoulder_lift` на `takeover_lift_deg` (или удержание `takeover_after_holding_s`), дописывает `tail_s` (`0.7 с`) и автоматически сохраняет эпизод в формат **LeRobot**.
- **Слой безопасности (`SafetyClamp` + `LeaderSync`):** все команды проходят через ограничение углов, скорости, ускорения и watchdog; при подключении `Goal_Position` привязывается к `Present_Position` до включения момента.

---

## 1. Установка (в conda/venv окружение с LeRobot)

```bash
cd robot/can_grasp_dataset
pip install -e ".[vision]" --no-deps
```

## 2. Первичная настройка для выбранной руки (`left` или `right`)

1. Пропишите реальные пути устройств (`/dev/serial/by-id/...` и `/dev/v4l/by-id/...`) в `config/arm_right.yaml` (или `config/arm_left.yaml`).
2. Проверьте знак `fsm.lift_sign`: `-1`, если при подъёме руки `shoulder_lift` уменьшается (как на стандартной SO-101), или `+1`, если увеличивается (зеркальная рука).
3. Запишите лимиты суставов из калибровки LeRobot:
   ```bash
   python scripts/seed_safety_limits.py --arm right --write
   ```
4. Откалибруйте схват под нужные предметы (режим `--single` по умолчанию измеряет `empty` и `one`; каждый следующий предмет добавляется в тот же конфиг):
   ```bash
   python scripts/calibrate_gripper.py --arm right --object can  --repeats 5
   python scripts/calibrate_gripper.py --arm right --object cup  --repeats 5
   python scripts/calibrate_gripper.py --arm right --object bowl --repeats 5   # захват за ободок миски
   ```
5. Запишите стартовую и парковочную позы:
   ```bash
   python scripts/record_pose.py --arm right HOME PICK_START
   ```

## 3. Запись датасета

Выбор целевого предмета задаётся флагом `--object` (`can` | `cup` | `bowl`, по умолчанию `can`):

```bash
# Алюминиевая банка (правая рука, 20 эпизодов)
python scripts/record_can_grasp.py --arm right --object can  --name can-r-01  --scene table,upright,330ml --episodes 20

# Стакан (правая рука, 20 эпизодов)
python scripts/record_can_grasp.py --arm right --object cup  --name cup-r-01  --scene table,plastic --episodes 20

# Миска — захват за ободок (левая рука, 20 эпизодов)
python scripts/record_can_grasp.py --arm left  --object bowl --name bowl-l-01 --scene table,rim-grasp --episodes 20

# Валидационная сессия (будет выделена в eval_split при сборке)
python scripts/record_can_grasp.py --arm right --object cup  --name val-cup-01 --kind val --scene table,mixed --episodes 10

# Recovery-демонстрации (свободный старт по Space)
python scripts/record_can_grasp.py --arm right --object bowl --name rec-bowl-01 --kind recovery --scene tilted --episodes 10
```

### Горячие клавиши во время записи (в окне HUD или в терминале с `--no-hud`)

| Клавиша | Действие |
| :--- | :--- |
| `n` / `d` | Отменить текущий эпизод, плавно увести руку в `HOME` (`PARKING` → `RETRY`), поставить телеоп на паузу |
| `g` | После парковки: плавно синхронизировать follower с leader и продолжить запись |
| `e` | Принудительно завершить и сохранить текущий эпизод |
| `x` | Пометить последний сохранённый эпизод как брак (`build_dataset.py` его исключит) |
| `Space` | Взвести `ARMED` (в режиме `recovery` / `--start free`) |
| `q` | Остановить запись, оставив телеоп активным (чтобы безопасно опустить руку) |
| `Esc` | Завершить сессию и снять момент с сервоприводов |

## 4. Проверка качества и сборка финального датасета

```bash
# Проверка всех эпизодов + ускоренное видео + контакт-лист + авто-флаг брака
python scripts/review_sessions.py --arm right ~/datasets/vla-bot-can-grasp-raw/can-r-* --flag

# Предпросмотр плана сборки датасета
python scripts/build_dataset.py --out ~/datasets/vla-bot-can-right-v1 \
  --sessions ~/datasets/vla-bot-can-grasp-raw/can-r-* \
  --val ~/datasets/vla-bot-can-grasp-raw/val-r-*

# Сборка датасета (удаление брака, слияние, пересчёт статистик)
python scripts/build_dataset.py --out ~/datasets/vla-bot-can-right-v1 \
  --sessions ~/datasets/vla-bot-can-grasp-raw/can-r-* \
  --val ~/datasets/vla-bot-can-grasp-raw/val-r-* --run
```

## 5. Запуск юнит-тестов (без железа)

```bash
cd robot/can_grasp_dataset
python -m unittest discover -s tests -t . -v
```

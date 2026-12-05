/*
 * stepper.h - управление шаговым двигателем через TIM2 PWM + прерывание.
 * Импульсы STEP генерирует аппаратный таймер (PA0 / TIM2_CH1).
 * Профиль скорости (трапеция, постоянное ускорение) пересчитывается
 * в прерывании обновления таймера - по одному короткому ISR на шаг.
 *
 * Концевики: PB0 (верх) / PB1 (низ), NC-контакт на GND + внутренний pull-up.
 * Срабатывание = переход в высокий уровень (контакт разомкнулся или обрыв).
 *
 * Хоминг (блокирующий): отъезд вверх -> поиск нуля внизу -> калибровка хода
 * вверх -> парковка в околонижнее. После хоминга - рабочий режим с мягкими
 * пределами по позиции; концевик остаётся аппаратной страховкой.
 */
#ifndef STEPPER_H
#define STEPPER_H

#include "main.h"
#include <stdint.h>
#include <stdbool.h>

/* --- Привязка к периферии CubeMX --- */
#define STEPPER_TIM_INSTANCE   TIM2
#define STEPPER_TIM_CHANNEL    TIM_CHANNEL_1
#define STEPPER_TIMER_HZ       1000000UL   /* PSC=99 -> 1 тик = 1 мкс */

/* --- Пины DIR / ENA (PA1 / PA4) --- */
#define DIR_GPIO_Port          GPIOA
#define DIR_Pin                GPIO_PIN_1
#define ENA_GPIO_Port          GPIOA
#define ENA_Pin                GPIO_PIN_4

/* --- Пины концевиков (PB0 верх / PB1 низ) --- */
#define LIMIT_TOP_GPIO_Port    GPIOB
#define LIMIT_TOP_Pin          GPIO_PIN_0
#define LIMIT_BOT_GPIO_Port    GPIOB
#define LIMIT_BOT_Pin          GPIO_PIN_1
/* Уровень пина при НАЖАТОМ концевике (NC + pull-up => высокий). */
#define LIMIT_ACTIVE_LEVEL     GPIO_PIN_SET

/* --- Полярность драйвера --- */
#define DIR_POSITIVE_LEVEL     GPIO_PIN_SET     /* DIR для "+" (вверх) */
#define ENA_ACTIVE_LEVEL       GPIO_PIN_RESET   /* ENA "включено" */

/* --- Механика и пределы --- */
#define STEPS_PER_REV          1000U

#define STEP_MIN_SPS           200.0f    /* старт/стоп, шаг/с */
#define STEP_ACCEL_SPS2        8000.0f   /* ускорение, шаг/с^2 */
#define STEP_SPEED_MIN         250.0f    /* нижняя граница maxspeed */
#define STEP_SPEED_MAX         20000.0f  /* верхняя */
#define STEP_REVS_MIN          0.01f
#define STEP_REVS_MAX          1000.0f

/* --- Параметры хоминга/калибровки --- */
#define HOMING_SEARCH_SPS      2500.0f                         /* поиск концевика (медленно для малого перебега) */
#define HOMING_BACKOFF_STEPS   ((int32_t)(2 * STEPS_PER_REV))   /* отъезд 2 об. */
#define SOFT_MARGIN_STEPS      ((int32_t)(3 * STEPS_PER_REV))   /* запас 3 об. */
#define PARK_FROM_BOTTOM_STEPS ((int32_t)(5 * STEPS_PER_REV))   /* парковка 5 об. */

/* Полный ход задаётся ПРОГРАММНО (хоминг только по нижнему концевику).
   Чуть меньше реально измеренного (~67000), чтобы верхний мягкий предел
   гарантированно был ниже физического верха и каретка не доезжала до
   верхнего концевика в штатной работе. Верхний концевик - аварийный. */
#define TRAVEL_STEPS           ((int32_t)66000)

/* "+" движение направлено ВВЕРХ (к верхнему концевику). "-" - вниз. */

typedef enum { STEP_IDLE = 0, STEP_ACCEL, STEP_CRUISE, STEP_DECEL } StepPhase;

/* Режим окончания движения. */
typedef enum {
    MOVE_BY_STEPS = 0,   /* пройти фиксированное число шагов */
    MOVE_TO_LIMIT        /* ехать, пока не сработает концевик */
} MoveMode;

void     Stepper_Init(void);
void     Stepper_Enable(bool en);

/* Неблокирующий запуск на фиксированное число шагов.
   Применяет мягкие пределы, если откалиброваны (после хоминга).
   Возвращает false при неверных параметрах, занятости или блокировке. */
bool     Stepper_MoveSteps(int32_t relative_steps, float maxsps);

/* Едет в сторону dir (+1 вверх / -1 вниз) до срабатывания концевика.
   Игнорирует мягкие пределы и блокировку - для хоминга. Неблокирующий. */
bool     Stepper_MoveUntilLimit(int8_t dir, float maxsps);

void     Stepper_Stop(void);            /* плавная остановка */
bool     Stepper_IsBusy(void);
int32_t  Stepper_GetPosition(void);
int8_t   Stepper_GetDir(void);

/* Блокирующий хоминг + калибровка хода. true при успехе.
   После успеха устанавливает ноль и мягкие пределы. */
bool     Stepper_RunHoming(void);
bool     Stepper_IsHomed(void);
int32_t  Stepper_GetTravel(void);       /* полный ход в шагах (0 до хоминга) */

/* Вызывается из ISR обновления TIM2. */
void     Stepper_OnPulse(void);

/* Опциональный логгер для отладки хоминга. main.c задаёт функцию печати;
   если не задан, модуль молчит. */
typedef void (*StepperLogFn)(const char *s);
void     Stepper_SetLogger(StepperLogFn fn);

/* Аварийный стоп по концевику. which: +1 верх, -1 низ. */
void     Stepper_EmergencyStop(int8_t which);

/* Флаги концевиков для главного цикла; сбрасываются после обработки. */
extern volatile bool   g_limit_hit;
extern volatile int8_t g_limit_which;

#endif

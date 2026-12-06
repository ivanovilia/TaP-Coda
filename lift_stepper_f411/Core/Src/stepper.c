/*
 * stepper.c - see stepper.h.
 * Profile: constant-acceleration trapezoid (Eiderman/Austin recurrence).
 *
 * HOMING uses the BOTTOM limit switch only. Total travel is configured in
 * software (TRAVEL_STEPS). The top limit switch is an emergency stop via
 * EXTI and is not approached during normal homing.
 */
#include "stepper.h"
#include "tim.h"
#include <math.h>

extern TIM_HandleTypeDef htim2;

/* --- motion state (accessed from ISR -> volatile) --- */
static volatile int32_t   position    = 0;
static volatile int32_t   steps_total = 0;
static volatile int32_t   steps_done  = 0;
static volatile int32_t   accel_end   = 0;
static volatile int32_t   decel_start = 0;
static volatile int8_t    dir_sign    = 1;
static volatile StepPhase phase       = STEP_IDLE;
static volatile MoveMode  move_mode   = MOVE_BY_STEPS;

/* ramp variables */
static volatile float     cur_period;
static volatile float     min_period;
static volatile float     start_period;
static volatile float     ramp_c0;
static volatile uint32_t  n;

/* --- calibration / soft limits --- */
static bool    homed        = false;
static int32_t travel_steps = 0;        /* total travel (from TRAVEL_STEPS) */
static int32_t soft_min     = 0;        /* lower soft limit (position) */
static int32_t soft_max     = 0;        /* upper soft limit */

/* --- limit switch flags --- */
volatile bool   g_limit_hit   = false;
volatile int8_t g_limit_which = 0;

/* Limit switch whose emergency stop is temporarily suppressed (for backoff). */
static volatile int8_t ignore_limit = 0;

/* --- debug logger (optional) --- */
#include <stdio.h>
static StepperLogFn log_fn = 0;
void Stepper_SetLogger(StepperLogFn fn) { log_fn = fn; }

static void dbg(const char *s)
{
    if (log_fn) log_fn(s);
}
static void dbg_num(const char *label, int32_t v)
{
    if (!log_fn) return;
    char m[64];
    snprintf(m, sizeof(m), "%s%ld\r\n", label, (long)v);
    log_fn(m);
}

static inline void load_period(float ticks)
{
    uint32_t arr = (uint32_t)(ticks + 0.5f);
    if (arr < 2U) arr = 2U;
    __HAL_TIM_SET_AUTORELOAD(&htim2, arr - 1U);
    uint32_t ccr = (arr / 2U < 5U) ? (arr / 2U) : 5U;
    __HAL_TIM_SET_COMPARE(&htim2, STEPPER_TIM_CHANNEL, ccr);
}

void Stepper_Init(void)
{
    start_period = (float)STEPPER_TIMER_HZ / STEP_MIN_SPS;
    ramp_c0      = (float)STEPPER_TIMER_HZ * sqrtf(2.0f / STEP_ACCEL_SPS2);
    Stepper_Enable(true);
}

void Stepper_Enable(bool en)
{
    GPIO_PinState on  = ENA_ACTIVE_LEVEL;
    GPIO_PinState off = (ENA_ACTIVE_LEVEL == GPIO_PIN_RESET) ? GPIO_PIN_SET : GPIO_PIN_RESET;
    HAL_GPIO_WritePin(ENA_GPIO_Port, ENA_Pin, en ? on : off);
}

bool    Stepper_IsBusy(void)      { return phase != STEP_IDLE; }
int32_t Stepper_GetPosition(void) { return position; }
int8_t  Stepper_GetDir(void)      { return dir_sign; }
bool    Stepper_IsHomed(void)     { return homed; }
int32_t Stepper_GetTravel(void)   { return travel_steps; }

static inline GPIO_PinState read_limit(int8_t dir)
{
    if (dir > 0) return HAL_GPIO_ReadPin(LIMIT_TOP_GPIO_Port, LIMIT_TOP_Pin);
    else         return HAL_GPIO_ReadPin(LIMIT_BOT_GPIO_Port, LIMIT_BOT_Pin);
}

static bool limit_released_stable(int8_t dir)
{
    for (int i = 0; i < 8; i++) {
        if (read_limit(dir) == LIMIT_ACTIVE_LEVEL) return false;
        for (volatile int d = 0; d < 200; d++) { }
    }
    return true;
}

static bool limit_pressed_stable(int8_t dir)
{
    for (int i = 0; i < 8; i++) {
        if (read_limit(dir) != LIMIT_ACTIVE_LEVEL) return false;
        for (volatile int d = 0; d < 200; d++) { }
    }
    return true;
}

static void set_dir(int8_t sign)
{
    dir_sign = sign;
    HAL_GPIO_WritePin(DIR_GPIO_Port, DIR_Pin,
        (sign > 0) ? DIR_POSITIVE_LEVEL
                   : (DIR_POSITIVE_LEVEL == GPIO_PIN_SET ? GPIO_PIN_RESET : GPIO_PIN_SET));
}

static void start_move(int8_t sign, int32_t total_steps, float maxsps, MoveMode mode)
{
    min_period = (float)STEPPER_TIMER_HZ / maxsps;
    set_dir(sign);

    move_mode   = mode;
    steps_total = total_steps;
    steps_done  = 0;
    n           = 0;
    cur_period  = ramp_c0;
    if (cur_period > start_period) cur_period = start_period;

    if (mode == MOVE_BY_STEPS) {
        int32_t to_cruise = (int32_t)((maxsps * maxsps) / (2.0f * STEP_ACCEL_SPS2));
        if (to_cruise * 2 <= total_steps) {
            accel_end   = to_cruise;
            decel_start = total_steps - to_cruise;
        } else {
            accel_end   = total_steps / 2;
            decel_start = accel_end;
        }
    } else {
        int32_t to_cruise = (int32_t)((maxsps * maxsps) / (2.0f * STEP_ACCEL_SPS2));
        accel_end   = to_cruise;
        decel_start = 0x7FFFFFFF;
    }
    phase = STEP_ACCEL;

    HAL_TIM_PWM_Stop_IT(&htim2, STEPPER_TIM_CHANNEL);
    __HAL_TIM_CLEAR_IT(&htim2, TIM_IT_UPDATE);
    TIM2->CCER |= TIM_CCER_CC1E;

    load_period(cur_period);
    __HAL_TIM_SET_COUNTER(&htim2, 0);
    HAL_TIM_PWM_Start_IT(&htim2, STEPPER_TIM_CHANNEL);
}

bool Stepper_MoveSteps(int32_t relative_steps, float maxsps)
{
    if (phase != STEP_IDLE)            return false;
    if (relative_steps == 0)           return false;
    if (maxsps < STEP_SPEED_MIN ||
        maxsps > STEP_SPEED_MAX)       return false;

    int8_t want = (relative_steps > 0) ? 1 : -1;
    int32_t mag = (relative_steps > 0) ? relative_steps : -relative_steps;

    /* Block motion into an already active limit switch. */
    if (read_limit(want) == LIMIT_ACTIVE_LEVEL) return false;

    /* Soft limits (after homing only): clamp target distance. */
    if (homed) {
        int32_t target = position + want * mag;
        if (target > soft_max) mag = soft_max - position;
        if (target < soft_min) mag = position - soft_min;
        if (mag <= 0) return false;
    }

    start_move(want, mag, maxsps, MOVE_BY_STEPS);
    return true;
}

bool Stepper_MoveUntilLimit(int8_t dir, float maxsps)
{
    if (phase != STEP_IDLE)            return false;
    if (dir == 0)                      return false;
    if (maxsps < STEP_SPEED_MIN ||
        maxsps > STEP_SPEED_MAX)       return false;

    int8_t want = (dir > 0) ? 1 : -1;
    if (read_limit(want) == LIMIT_ACTIVE_LEVEL) return false;

    start_move(want, 0x7FFFFFFF, maxsps, MOVE_TO_LIMIT);
    return true;
}

void Stepper_Stop(void)
{
    if (phase == STEP_IDLE) return;
    decel_start = steps_done;
    if (steps_done < accel_end) accel_end = steps_done;
    phase = STEP_DECEL;
}

void Stepper_EmergencyStop(int8_t which)
{
    if (ignore_limit != 0 && which == ignore_limit) {
        return;
    }

    if (phase != STEP_IDLE && which != 0 && dir_sign != 0) {
        if ((which > 0 && dir_sign < 0) || (which < 0 && dir_sign > 0)) {
            return;
        }
    }

    __HAL_TIM_DISABLE(&htim2);
    TIM2->CCER &= ~TIM_CCER_CC1E;

    phase = STEP_IDLE;
    g_limit_which = which;
    g_limit_hit   = true;
}

void Stepper_OnPulse(void)
{
    position += dir_sign;
    steps_done++;

    if (move_mode == MOVE_BY_STEPS && steps_done >= steps_total) {
        HAL_TIM_PWM_Stop_IT(&htim2, STEPPER_TIM_CHANNEL);
        phase = STEP_IDLE;
        return;
    }

    if (phase == STEP_ACCEL && steps_done >= accel_end)   phase = STEP_CRUISE;
    if (steps_done >= decel_start && phase != STEP_DECEL)  phase = STEP_DECEL;

    if (phase == STEP_ACCEL) {
        n++;
        cur_period -= (2.0f * cur_period) / (4.0f * n + 1.0f);
        if (cur_period < min_period) cur_period = min_period;
    } else if (phase == STEP_DECEL) {
        if (n > 0) {
            cur_period += (2.0f * cur_period) / (4.0f * n - 1.0f);
            n--;
        }
        if (cur_period > start_period) cur_period = start_period;
    }

    load_period(cur_period);
}

/* ---- Blocking homing helpers ---- */

static void recover_after_limit(void)
{
    HAL_TIM_PWM_Stop_IT(&htim2, STEPPER_TIM_CHANNEL);
    __HAL_TIM_CLEAR_IT(&htim2, TIM_IT_UPDATE);
    TIM2->CCER |= TIM_CCER_CC1E;
    __HAL_TIM_SET_COUNTER(&htim2, 0);
    Stepper_Enable(true);
    g_limit_hit   = false;
    g_limit_which = 0;
}

static void arm_limit_wait(void)
{
    __disable_irq();
    g_limit_hit   = false;
    g_limit_which = 0;
    __enable_irq();
}

/* Wait for a confirmed trigger on limit switch `want`. If a spurious edge
   occurs (e.g. current spike), confirmation fails and motion restarts.
   want/maxsps are used to resume seeking after a spurious edge. */
static bool wait_limit_moving(int8_t want, float maxsps, uint32_t timeout_ms)
{
    uint32_t t0 = HAL_GetTick();
    for (;;) {
        if (g_limit_hit) {
            bool mine = (g_limit_which == want);
            g_limit_hit   = false;
            g_limit_which = 0;

            if (mine && limit_pressed_stable(want)) {
                return true;                 /* confirmed contact */
            }
            /* Spurious edge (EMI) or opposite switch: timer was stopped by
               emergency stop, carriage is halted. Restart motion. */
            HAL_TIM_PWM_Stop_IT(&htim2, STEPPER_TIM_CHANNEL);
            __HAL_TIM_CLEAR_IT(&htim2, TIM_IT_UPDATE);
            TIM2->CCER |= TIM_CCER_CC1E;
            phase = STEP_IDLE;
            /* if the target limit is genuinely active, do not drive into it */
            if (limit_pressed_stable(want)) return true;
            start_move(want, 0x7FFFFFFF, maxsps, MOVE_TO_LIMIT);
        }
        if (HAL_GetTick() - t0 > timeout_ms) return false;
    }
}

static bool wait_release(int8_t dir, uint32_t timeout_ms)
{
    uint32_t t0 = HAL_GetTick();
    while (!limit_released_stable(dir)) {
        if (HAL_GetTick() - t0 > timeout_ms) {
            arm_limit_wait();
            return false;
        }
    }
    HAL_Delay(20);
    arm_limit_wait();
    return true;
}

static bool wait_idle(uint32_t timeout_ms)
{
    uint32_t t0 = HAL_GetTick();
    while (Stepper_IsBusy()) {
        if (HAL_GetTick() - t0 > timeout_ms) return false;
    }
    return true;
}

/* Back off limit switch `lim_side` in `off_dir` with its e-stop suppressed. */
static bool back_off_limit(int8_t lim_side, int8_t off_dir, uint32_t timeout_ms)
{
    for (int tries = 0; tries < 6; tries++) {
        if (limit_released_stable(lim_side)) {
            ignore_limit = 0;
            return true;
        }
        ignore_limit = lim_side;
        if (Stepper_MoveSteps(off_dir * HOMING_BACKOFF_STEPS, HOMING_SEARCH_SPS)) {
            wait_idle(timeout_ms);
        }
        ignore_limit = 0;
        HAL_Delay(30);
    }
    arm_limit_wait();
    return limit_released_stable(lim_side);
}

bool Stepper_RunHoming(void)
{
    homed = false;
    ignore_limit = 0;
    dbg("[H] start (bottom-only homing)\r\n");

    /* 1. Back off upward (in case we started on the bottom limit). */
    dbg("[H] step1: backoff up\r\n");
    dbg_num("[H]   bot_pin=", read_limit(-1) == LIMIT_ACTIVE_LEVEL);
    dbg_num("[H]   top_pin=", read_limit(+1) == LIMIT_ACTIVE_LEVEL);
    if (limit_pressed_stable(-1)) {
        back_off_limit(-1, +1, 20000);
    } else if (Stepper_MoveSteps(HOMING_BACKOFF_STEPS, HOMING_SEARCH_SPS)) {
        if (!wait_idle(20000)) { dbg("[H] FAIL: backoff timeout\r\n"); return false; }
    }

    /* 2. Seek zero: move down to the bottom limit switch. */
    dbg("[H] step2: seek DOWN to bottom\r\n");
    arm_limit_wait();
    if (!Stepper_MoveUntilLimit(-1, HOMING_SEARCH_SPS)) {
        dbg("[H] FAIL: seek down not started (bottom already active?)\r\n");
        return false;
    }
    dbg("[H]   moving down, waiting bottom limit...\r\n");
    if (!wait_limit_moving(-1, HOMING_SEARCH_SPS, 60000)) { dbg("[H] FAIL: bottom limit timeout\r\n"); return false; }
    recover_after_limit();
    position = 0;
    dbg("[H]   bottom hit, zero set\r\n");

    /* 2b. Back off upward from the bottom limit switch. */
    dbg("[H] step2b: backoff up off bottom\r\n");
    if (!back_off_limit(-1, +1, 20000)) {
        dbg("[H] FAIL: cannot release bottom limit\r\n");
        return false;
    }
    dbg("[H]   bottom released\r\n");

    /* 3. Total travel is set in software. Top limit switch is not used here. */
    travel_steps = TRAVEL_STEPS;
    soft_min = SOFT_MARGIN_STEPS;
    soft_max = travel_steps - SOFT_MARGIN_STEPS;
    homed = true;
    dbg_num("[H]   travel (programmed)=", travel_steps);
    dbg_num("[H]   soft_min=", soft_min);
    dbg_num("[H]   soft_max=", soft_max);

    /* 4. Park near bottom (5 rev above bottom limit). */
    dbg("[H] step4: park\r\n");
    {
        int32_t park_pos = PARK_FROM_BOTTOM_STEPS;
        int32_t delta    = park_pos - position;
        dbg_num("[H]   park delta=", delta);
        if (delta != 0) {
            if (Stepper_MoveSteps(delta, HOMING_SEARCH_SPS)) {
                if (!wait_idle(120000)) { dbg("[H] FAIL: park timeout\r\n"); return false; }
            }
        }
    }
    dbg("[H] done OK\r\n");

    return true;
}

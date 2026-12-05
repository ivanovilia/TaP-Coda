/* USER CODE BEGIN Header */
/**
  ******************************************************************************
  * @file           : main.c
  * @brief          : Main program body
  ******************************************************************************
  * @attention
  *
  * Copyright (c) 2026 STMicroelectronics.
  * All rights reserved.
  *
  * This software is licensed under terms that can be found in the LICENSE file
  * in the root directory of this software component.
  * If no LICENSE file comes with this software, it is provided AS-IS.
  *
  ******************************************************************************
  */
/* USER CODE END Header */
/* Includes ------------------------------------------------------------------*/
#include "main.h"
#include "usart.h"
#include "gpio.h"

/* Private includes ----------------------------------------------------------*/
/* USER CODE BEGIN Includes */
#include <string.h>
#include "swerve_proto_v2.h"
/* USER CODE END Includes */

/* Private typedef -----------------------------------------------------------*/
/* USER CODE BEGIN PTD */

/* USER CODE END PTD */

/* Private define ------------------------------------------------------------*/
/* USER CODE BEGIN PD */
#define LOOP_PERIOD_MS        20u
#define DEFAULT_WATCHDOG_MS   250u
/* Wait for a DDSM115 reply, measured from the end of our packet. The old 3 ms HAL
   timeout was counted in whole SysTick milliseconds (3-4 ms real) from the start of the
   receive call, so a reply finishing near 3 ms passed or failed depending on the tick
   phase. ddsm_reply_us_max shows the real worst case per motor. */
#define DDSM_RX_TIMEOUT_US    3200u
/* Quiet time between DDSM replies and the next motor command so the previous
   motor transceiver and auto-direction RS485 adapter release the bus. */
#define DDSM_INTER_FRAME_US   500u
#define DDSM_RETRY_BUDGET_US  15500u   /* keep retry cycles under the 20 ms period */
#define SERVO_RX_TIMEOUT_MS   3u
#define DDSM_MAX_RPM          330
#define STEER_MAX_CDEG        10000    /* +-100 deg mechanical range (20 deg hysteresis past +-90) */

/* DDSM115 (Waveshare) */
#define DDSM_CMD_DRIVE        0x64u
#define DDSM_CMD_MODE         0xA0u
#define DDSM_MODE_VELOCITY    0x02u

/* ST3215 / Feetech STS */
#define STS_INST_READ         0x02u
#define STS_INST_WRITE        0x03u
#define STS_INST_SYNC_READ    0x82u
#define STS_INST_SYNC_WRITE   0x83u
#define STS_BROADCAST         0xFEu
#define STS_REG_ID            5u
#define STS_REG_TORQUE        40u
#define STS_REG_GOAL_POS      42u
#define STS_REG_LOCK          55u
#define STS_REG_PRESENT_POS   56u
/* USER CODE END PD */

/* Private macro -------------------------------------------------------------*/
/* USER CODE BEGIN PM */

/* USER CODE END PM */

/* Private variables ---------------------------------------------------------*/

/* USER CODE BEGIN PV */
extern UART_HandleTypeDef huart2;   /* RS485 -> DDSM115 x4          */
extern UART_HandleTypeDef huart3;   /* USB-UART -> PC            */
extern UART_HandleTypeDef huart6;   /* half-duplex -> ST3215 x4     */

#define RX_RING_SIZE 256u
static volatile uint8_t  rx_ring[RX_RING_SIZE];
static volatile uint16_t rx_head = 0, rx_tail = 0;
static uint8_t rx_byte;

static uint8_t  pc_buf[4 + SP_MAX_PAYLOAD + 1];
static uint16_t pc_pos = 0;

/* commanded state */
static int16_t  goal_cdeg[SP_N_MODULES];   /* 0.01 deg */
static int16_t  goal_rpm[SP_N_MODULES];
static uint8_t  brake = 0;
static uint8_t  last_seq = 0;
static uint32_t last_drive_ms = 0;
static uint16_t watchdog_ms = DEFAULT_WATCHDOG_MS;
static uint16_t steer_speed = 0;           /* STS goal speed, 0 = max */
static uint8_t  ddsm_accel = 5;            /* 0.1 ms per rpm          */

static sp_state_t state;

/* debug (Live Expressions) */
volatile uint32_t good_frames = 0, crc_errors = 0, wd_trips = 0, ddsm_timeouts = 0, servo_timeouts = 0;
volatile uint32_t control_cycle_max_cycles;
/* Per drive motor (index 0 = ID 1), why an exchange failed: */
volatile uint32_t ddsm_rx_ok[SP_N_MODULES];       /* valid reply                                 */
volatile uint32_t ddsm_rx_silent[SP_N_MODULES];   /* no byte at all before the timeout           */
volatile uint32_t ddsm_rx_short[SP_N_MODULES];    /* 1..9 bytes, reply cut off or too late       */
volatile uint32_t ddsm_rx_invalid[SP_N_MODULES];  /* >= 10 bytes but no frame with our ID and CRC */
volatile uint32_t ddsm_rx_line_err[SP_N_MODULES]; /* overrun / framing / noise flags seen        */
volatile uint32_t ddsm_reply_us_max[SP_N_MODULES];/* end of our packet -> end of a valid reply    */
volatile uint32_t ddsm_rx_retry_ok[SP_N_MODULES]; /* first poll failed, immediate retry succeeded */
volatile uint32_t control_cycle_max_cycles_with_motor_feedback;
/* USER CODE END PV */

/* Private function prototypes -----------------------------------------------*/
void SystemClock_Config(void);
/* USER CODE BEGIN PFP */
static void pc_send(uint8_t type, const uint8_t *payload, uint8_t len);
static void pc_text(const char *s);
/* USER CODE END PFP */

/* Private user code ---------------------------------------------------------*/
/* USER CODE BEGIN 0 */

/* ============================ PC link (USART3) ============================ */
void HAL_UART_RxCpltCallback(UART_HandleTypeDef *huart)
{
    if (huart->Instance == USART3) {
        uint16_t next = (uint16_t)((rx_head + 1u) % RX_RING_SIZE);
        if (next != rx_tail) {
            rx_ring[rx_head] = rx_byte;
            rx_head = next;
        }
        HAL_UART_Receive_IT(&huart3, &rx_byte, 1);
    }
}

void HAL_UART_ErrorCallback(UART_HandleTypeDef *huart)
{
    if (huart->Instance == USART3) {          /* overrun etc.: restart reception */
        __HAL_UART_CLEAR_OREFLAG(huart);
        HAL_UART_Receive_IT(&huart3, &rx_byte, 1);
    }
}

static int ring_get(uint8_t *b)
{
    if (rx_head == rx_tail) return 0;
    *b = rx_ring[rx_tail];
    rx_tail = (uint16_t)((rx_tail + 1u) % RX_RING_SIZE);
    return 1;
}

/* Interrupt-driven so the 51-byte STATE frame (about 4.4 ms at 115200) no longer
   blocks the control cycle. Waits only if the previous frame is still going out. */
static void pc_send(uint8_t type, const uint8_t *payload, uint8_t len)
{
    static uint8_t out[5 + SP_MAX_PAYLOAD];
    uint32_t t0 = HAL_GetTick();
    while (huart3.gState != HAL_UART_STATE_READY) {
        if (HAL_GetTick() - t0 > 10u) return;   /* link stuck: drop this frame */
    }
    uint16_t n = SP_Pack(out, type, payload, len);
    HAL_UART_Transmit_IT(&huart3, out, n);
}

static void pc_text(const char *s)
{
    size_t n = strlen(s);
    pc_send(SP_TEXT, (const uint8_t *)s, (uint8_t)(n > SP_MAX_PAYLOAD ? SP_MAX_PAYLOAD : n));
}

static int16_t rd_i16(const uint8_t *p) { return (int16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8)); }
static uint16_t rd_u16(const uint8_t *p) { return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8)); }

/* ============================ DDSM115 (USART2, RS485) ===================== */
static uint8_t ddsm_crc(const uint8_t *d, uint8_t n) { return SP_CRC8(d, n); } /* same CRC-8/MAXIM */

static void rs485_tx(const uint8_t *pkt, uint16_t n)
{
    HAL_GPIO_WritePin(DDSM_DE_GPIO_Port, DDSM_DE_Pin, GPIO_PIN_SET);
    HAL_UART_Transmit(&huart2, (uint8_t *)pkt, n, 5);
    while (__HAL_UART_GET_FLAG(&huart2, UART_FLAG_TC) == RESET) { }
    HAL_GPIO_WritePin(DDSM_DE_GPIO_Port, DDSM_DE_Pin, GPIO_PIN_RESET);
}

static void ddsm_set_mode(uint8_t id, uint8_t mode)
{
    uint8_t p[10] = { id, DDSM_CMD_MODE, 0, 0, 0, 0, 0, 0, 0, mode };   /* no CRC for mode switch */
    rs485_tx(p, 10);
}

static uint32_t us_to_cycles(uint32_t us) { return us * (SystemCoreClock / 1000000u); }

static void delay_us(uint32_t us)
{
    uint32_t start = DWT->CYCCNT, ticks = us_to_cycles(us);
    while (DWT->CYCCNT - start < ticks) { }
}

/* Collect bytes until a 10-byte frame starting with `id` has a valid CRC. Bytes before it
   (a glitch when the RS485 adapter turns the bus around, a late reply from the previous
   motor) are skipped instead of failing the exchange. Line errors are cleared so one bad
   byte cannot abort the receive the way the HAL does on overrun. */
static int ddsm_receive(uint8_t id, uint8_t r[10])
{
    const uint8_t k = (uint8_t)(id - 1u);
    uint8_t buf[24];
    uint8_t n = 0, total = 0;
    const uint32_t start = DWT->CYCCNT, limit = us_to_cycles(DDSM_RX_TIMEOUT_US);
    while (DWT->CYCCNT - start < limit) {
        uint32_t isr = USART2->ISR;
        if (isr & (USART_ISR_ORE | USART_ISR_FE | USART_ISR_NE | USART_ISR_PE)) {
            USART2->ICR = USART_ICR_ORECF | USART_ICR_FECF | USART_ICR_NCF | USART_ICR_PECF;
            ddsm_rx_line_err[k]++;
        }
        if (!(isr & USART_ISR_RXNE)) continue;
        if (n == sizeof(buf)) { memmove(buf, buf + 1, sizeof(buf) - 1u); n--; }
        buf[n++] = (uint8_t)USART2->RDR;
        if (total < 255u) total++;
        if (n >= 10u) {
            const uint8_t *f = &buf[n - 10u];
            if (f[0] == id && ddsm_crc(f, 9) == f[9]) {
                memcpy(r, f, 10);
                uint32_t us = (DWT->CYCCNT - start) / (SystemCoreClock / 1000000u);
                if (us > ddsm_reply_us_max[k]) ddsm_reply_us_max[k] = us;
                ddsm_rx_ok[k]++;
                return 1;
            }
        }
    }
    if (total == 0u) ddsm_rx_silent[k]++;
    else if (total < 10u) ddsm_rx_short[k]++;
    else ddsm_rx_invalid[k]++;
    return 0;
}

/* Velocity command; returns 1 and fills m if the motor answered. On failure m keeps its
   previous feedback (including ddsm_err), and the caller clears SP_MOD_DDSM_OK. */
static int ddsm_drive(uint8_t id, int16_t rpm, uint8_t accel, uint8_t brk, sp_module_t *m)
{
    /* Front right and back left drive motors are mounted with reversed polarity. */
    const int direction = (id == 1u || id == 3u) ? -1 : 1;
    const uint16_t motor_rpm = (uint16_t)(direction * rpm);
    uint8_t p[10] = { id, DDSM_CMD_DRIVE, (uint8_t)(motor_rpm >> 8), (uint8_t)motor_rpm, 0, 0,
                      accel, brk ? 0xFF : 0x00, 0, 0 };
    p[9] = ddsm_crc(p, 9);
    USART2->ICR = USART_ICR_ORECF | USART_ICR_FECF | USART_ICR_NCF | USART_ICR_PECF;
    __HAL_UART_SEND_REQ(&huart2, UART_RXDATA_FLUSH_REQUEST);
    rs485_tx(p, 10);
    uint8_t r[10];
    if (!ddsm_receive(id, r)) {
        return 0;
    }
    /* feedback: ID, mode, current H L, velocity H L, position H L, error, CRC (big-endian) */
    m->current_raw = (int16_t)(((uint16_t)r[2] << 8) | r[3]);
    const int16_t measured_rpm = (int16_t)(((uint16_t)r[4] << 8) | r[5]);
    const uint16_t encoder = (uint16_t)(((uint16_t)r[6] << 8) | r[7]);
    m->wheel_rpm = direction * measured_rpm;
    m->wheel_pos = (uint16_t)(direction * encoder) & 0x7FFFu;
    m->ddsm_err    = r[8];
    return 1;
}

/* Waveshare ID-set sequence (send 5 times, exactly one motor on the bus).
   TODO verify against the current DDSM115 wiki before using. */
static void ddsm_set_id(uint8_t new_id)
{
    uint8_t p[10] = { 0xAA, 0x55, 0x53, new_id, 0, 0, 0, 0, 0, 0 };
    for (int i = 0; i < 5; i++) { rs485_tx(p, 10); HAL_Delay(5); }
}

/* ============================ ST3215 (USART6, half-duplex) ================= */
static void sts_tx(const uint8_t *pkt, uint16_t n)
{
    HAL_HalfDuplex_EnableTransmitter(&huart6);
    HAL_UART_Transmit(&huart6, (uint8_t *)pkt, n, 5);
    while (__HAL_UART_GET_FLAG(&huart6, UART_FLAG_TC) == RESET) { }
    HAL_HalfDuplex_EnableReceiver(&huart6);
}

static uint16_t sts_packet(uint8_t *out, uint8_t id, uint8_t inst, const uint8_t *params, uint8_t n)
{
    out[0] = 0xFF; out[1] = 0xFF; out[2] = id; out[3] = (uint8_t)(n + 2); out[4] = inst;
    uint8_t sum = (uint8_t)(id + n + 2 + inst);
    for (uint8_t i = 0; i < n; i++) { out[5 + i] = params[i]; sum = (uint8_t)(sum + params[i]); }
    out[5 + n] = (uint8_t)~sum;
    return (uint16_t)(6 + n);
}

static void sts_write(uint8_t id, uint8_t reg, const uint8_t *data, uint8_t n)
{
    uint8_t params[16], pkt[24];
    params[0] = reg;
    memcpy(&params[1], data, n);
    sts_tx(pkt, sts_packet(pkt, id, STS_INST_WRITE, params, (uint8_t)(n + 1)));
    HAL_Delay(1);
}

static void sts_sync_write_goals(void)
{
    /* params: start reg, data len (6: pos L H, time L H, speed L H), then per servo id + 6 bytes */
    uint8_t params[2 + SP_N_MODULES * 7], pkt[8 + sizeof(params)];
    params[0] = STS_REG_GOAL_POS;
    params[1] = 6;
    for (uint8_t i = 0; i < SP_N_MODULES; i++) {
        int32_t c = goal_cdeg[i];
        if (c > STEER_MAX_CDEG) c = STEER_MAX_CDEG;
        if (c < -STEER_MAX_CDEG) c = -STEER_MAX_CDEG;
        uint16_t pos = (uint16_t)(2048 + (c * 4096) / 36000);
        uint8_t *d = &params[2 + i * 7];
        d[0] = (uint8_t)(i + 1);
        d[1] = (uint8_t)pos; d[2] = (uint8_t)(pos >> 8);
        d[3] = 0; d[4] = 0;
        d[5] = (uint8_t)steer_speed; d[6] = (uint8_t)(steer_speed >> 8);
    }
    sts_tx(pkt, sts_packet(pkt, STS_BROADCAST, STS_INST_SYNC_WRITE, params, sizeof(params)));
}

/* SYNC READ present position of servos 1..4; each answers FF FF id 4 err posL posH chk in order. */
static void sts_sync_read_positions(void)
{
    uint8_t params[2 + SP_N_MODULES] = { STS_REG_PRESENT_POS, 2, 1, 2, 3, 4 };
    uint8_t pkt[16], rx[SP_N_MODULES * 8];
    memset(rx, 0, sizeof(rx));
    __HAL_UART_CLEAR_OREFLAG(&huart6);
    __HAL_UART_SEND_REQ(&huart6, UART_RXDATA_FLUSH_REQUEST);
    sts_tx(pkt, sts_packet(pkt, STS_BROADCAST, STS_INST_SYNC_READ, params, sizeof(params)));
    /* Drain USART6 directly to keep up with consecutive 1 Mbaud servo replies. */
    size_t received = 0;
    uint32_t started = HAL_GetTick();
    while (received < sizeof(rx) && HAL_GetTick() - started <= SERVO_RX_TIMEOUT_MS) {
        if (USART6->ISR & USART_ISR_RXNE) {
            rx[received++] = (uint8_t)USART6->RDR;
        }
    }
    for (uint8_t i = 0; i < SP_N_MODULES; i++) {
        state.mod[i].steer_raw = 0xFFFF;
        state.mod[i].flags &= (uint8_t)~SP_MOD_SERVO_OK;
    }
    for (uint16_t k = 0; (size_t)k + 8u <= received; k++) {
        uint8_t *s = &rx[k];
        if (s[0] != 0xFF || s[1] != 0xFF || s[2] < 1 || s[2] > SP_N_MODULES || s[3] != 4) continue;
        uint8_t sum = (uint8_t)(s[2] + s[3] + s[4] + s[5] + s[6]);
        if ((uint8_t)~sum != s[7]) continue;
        sp_module_t *m = &state.mod[s[2] - 1];
        m->steer_raw = (uint16_t)(s[5] | ((uint16_t)s[6] << 8));
        m->flags |= SP_MOD_SERVO_OK;
        k += 7;
    }
}

/* ============================ PC commands ================================= */
static void on_frame(uint8_t type, const uint8_t *p, uint8_t len)
{
    switch (type) {
    case SP_DRIVE:
        if (len != 2 + 4 * SP_N_MODULES) return;
        last_seq = p[0];
        brake = (p[1] & SP_FLAG_BRAKE) ? 1 : 0;
        for (uint8_t i = 0; i < SP_N_MODULES; i++) {
            goal_cdeg[i] = rd_i16(&p[2 + 4 * i]);
            int32_t rpm = rd_i16(&p[4 + 4 * i]) / 10;                 /* 0.1 rpm -> rpm */
            if (rpm > DDSM_MAX_RPM) rpm = DDSM_MAX_RPM;
            if (rpm < -DDSM_MAX_RPM) rpm = -DDSM_MAX_RPM;
            goal_rpm[i] = (int16_t)rpm;
        }
        last_drive_ms = HAL_GetTick();
        break;
    case SP_STOP:
        for (uint8_t i = 0; i < SP_N_MODULES; i++) goal_rpm[i] = 0;
        brake = 1;
        break;
    case SP_CALIB_STEER: {
        if (len != 1) return;
        uint8_t v = 128;                                             /* STS: torque reg 128 = set centre */
        for (uint8_t i = 0; i < SP_N_MODULES; i++)
            if (p[0] & (1u << i)) { sts_write((uint8_t)(i + 1), STS_REG_TORQUE, &v, 1); goal_cdeg[i] = 0; }
        pc_text("steering centre stored");
        break;
    }
    case SP_CONFIG:
        if (len != 5) return;
        watchdog_ms = rd_u16(&p[0]);
        if (watchdog_ms < 50) watchdog_ms = 50;
        steer_speed = rd_u16(&p[2]);
        ddsm_accel = p[4];
        pc_text("config ok");
        break;
    case SP_PING: {
        uint8_t r[2] = { len ? p[0] : 0, SP_FW_VERSION };
        pc_send(SP_PONG, r, 2);
        break;
    }
    case SP_SET_DDSM_ID:
        if (len != 1 || p[0] < 1 || p[0] > 253) return;
        ddsm_set_id(p[0]);
        pc_text("ddsm id sent (power-cycle the motor)");
        break;
    case SP_SET_SERVO_ID:
        if (len != 2) return;
        {
            uint8_t unlock = 0, lock = 1, nid = p[1];
            sts_write(p[0], STS_REG_LOCK, &unlock, 1);
            sts_write(p[0], STS_REG_ID, &nid, 1);
            sts_write(nid, STS_REG_LOCK, &lock, 1);
        }
        pc_text("servo id written");
        break;
    default:
        break;
    }
}

static void parse_byte(uint8_t b)
{
    if (pc_pos == 0 && b != SP_SOF0) return;
    if (pc_pos == 1 && b != SP_SOF1) { pc_pos = (b == SP_SOF0) ? 1 : 0; return; }
    pc_buf[pc_pos++] = b;
    if (pc_pos == 4 && pc_buf[3] > SP_MAX_PAYLOAD) { pc_pos = 0; return; }
    if (pc_pos >= 5 && pc_pos == (uint16_t)(5 + pc_buf[3])) {
        uint8_t n = pc_buf[3];
        if (SP_CRC8(&pc_buf[2], (uint16_t)(n + 2)) == pc_buf[4 + n]) {
            good_frames++;
            on_frame(pc_buf[2], &pc_buf[4], n);
        } else {
            crc_errors++;
        }
        pc_pos = 0;
    }
}

/* ============================ control cycle =============================== */
static void control_cycle(void)
{
    uint32_t cycle_start = DWT->CYCCNT;
    uint32_t now = HAL_GetTick();
    uint8_t status = 0;
    if ((now - last_drive_ms) > watchdog_ms) {
        status |= SP_ST_WATCHDOG;
        for (uint8_t i = 0; i < SP_N_MODULES; i++) {
            if (goal_rpm[i] != 0) wd_trips++;
            goal_rpm[i] = 0;
        }
    }
    if (brake) status |= SP_ST_BRAKE;

    sts_sync_write_goals();

    /* Refresh all drive targets and feedback in the same control cycle. Allow at most one
       immediate retry per cycle while within the 20 ms budget; first-attempt misses still
       increment ddsm_rx_silent/short/invalid so bus faults remain visible in diagnostics. */
    uint8_t retries_used = 0;
    const uint32_t retry_limit = us_to_cycles(DDSM_RETRY_BUDGET_US);
    for (uint8_t i = 0; i < SP_N_MODULES; i++) {
        if (i > 0u) delay_us(DDSM_INTER_FRAME_US);
        sp_module_t *m = &state.mod[i];
        uint8_t brk = (uint8_t)(brake && goal_rpm[i] == 0);
        int ok = ddsm_drive(i + 1u, goal_rpm[i], ddsm_accel, brk, m);
        if (!ok && retries_used == 0u && (DWT->CYCCNT - cycle_start) < retry_limit) {
            retries_used = 1u;
            delay_us(DDSM_INTER_FRAME_US);
            ok = ddsm_drive(i + 1u, goal_rpm[i], ddsm_accel, brk, m);
            if (ok) ddsm_rx_retry_ok[i]++;
        }
        if (ok) {
            m->flags |= SP_MOD_DDSM_OK;
        } else {
            m->flags &= (uint8_t)~SP_MOD_DDSM_OK;
            status |= SP_ST_DDSM_TIMEOUT;
            ddsm_timeouts++;
        }
    }

    sts_sync_read_positions();
    for (uint8_t i = 0; i < SP_N_MODULES; i++)
        if (!(state.mod[i].flags & SP_MOD_SERVO_OK)) { status |= SP_ST_SERVO_TIMEOUT; servo_timeouts++; }

    state.seq = last_seq;
    state.t_ms = HAL_GetTick();
    state.status = status;
    pc_send(SP_STATE, (const uint8_t *)&state, (uint8_t)sizeof(state));
    if (status & SP_ST_WATCHDOG) brake = 0;   /* idle: free wheels, no brake current */
}

/* USER CODE END 0 */

/**
  * @brief  The application entry point.
  * @retval int
  */
int main(void)
{

  /* USER CODE BEGIN 1 */

  /* USER CODE END 1 */

  /* MCU Configuration--------------------------------------------------------*/

  /* Reset of all peripherals, Initializes the Flash interface and the Systick. */
  HAL_Init();

  /* USER CODE BEGIN Init */

  /* USER CODE END Init */

  /* Configure the system clock */
  SystemClock_Config();

  /* USER CODE BEGIN SysInit */

  /* USER CODE END SysInit */

  /* Initialize all configured peripherals */
  MX_GPIO_Init();
  MX_USART2_UART_Init();
  MX_USART3_UART_Init();
  MX_USART6_UART_Init();
  /* USER CODE BEGIN 2 */
  /* Enable cycle timing for the control loop live expression. */
  CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
  DWT->LAR = 0xC5ACCE55u;
  DWT->CYCCNT = 0;
  DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;

  memset(&state, 0, sizeof(state));
  HAL_Delay(300);                                  /* let the motors boot */
  for (uint8_t i = 0; i < SP_N_MODULES; i++) {
      uint8_t on = 1;
      ddsm_set_mode((uint8_t)(i + 1), DDSM_MODE_VELOCITY);
      HAL_Delay(5);
      sts_write((uint8_t)(i + 1), STS_REG_TORQUE, &on, 1);
  }
  last_drive_ms = HAL_GetTick() - 10u * DEFAULT_WATCHDOG_MS;   /* start stopped */
  HAL_UART_Receive_IT(&huart3, &rx_byte, 1);
  pc_text("swerve_base_f767 v2 ready");
  /* USER CODE END 2 */

  /* Infinite loop */
  /* USER CODE BEGIN WHILE */
  uint32_t next = HAL_GetTick();
  while (1)
  {
    uint8_t b;
    while (ring_get(&b)) parse_byte(b);
    if ((int32_t)(HAL_GetTick() - next) >= 0) {
        next += LOOP_PERIOD_MS;
        if ((int32_t)(HAL_GetTick() - next) > (int32_t)LOOP_PERIOD_MS) next = HAL_GetTick();  /* overran */
        uint32_t start_cycles = DWT->CYCCNT;
        control_cycle();
        uint32_t elapsed_cycles = DWT->CYCCNT - start_cycles;
        if (elapsed_cycles > control_cycle_max_cycles) {
            control_cycle_max_cycles = elapsed_cycles;
        }
        if (!(state.status & SP_ST_DDSM_TIMEOUT) &&
            elapsed_cycles > control_cycle_max_cycles_with_motor_feedback) {
            control_cycle_max_cycles_with_motor_feedback = elapsed_cycles;
        }
        HAL_GPIO_TogglePin(LD1_GPIO_Port, LD1_Pin);
    }
    /* USER CODE END WHILE */

    /* USER CODE BEGIN 3 */
  }
  /* USER CODE END 3 */
}

/**
  * @brief System Clock Configuration
  * @retval None
  */
void SystemClock_Config(void)
{
  RCC_OscInitTypeDef RCC_OscInitStruct = {0};
  RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};

  /** Configure the main internal regulator output voltage
  */
  __HAL_RCC_PWR_CLK_ENABLE();
  __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE1);

  /** Initializes the RCC Oscillators according to the specified parameters
  * in the RCC_OscInitTypeDef structure.
  */
  RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSI;
  RCC_OscInitStruct.HSIState = RCC_HSI_ON;
  RCC_OscInitStruct.HSICalibrationValue = RCC_HSICALIBRATION_DEFAULT;
  RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
  RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSI;
  RCC_OscInitStruct.PLL.PLLM = 8;
  RCC_OscInitStruct.PLL.PLLN = 216;
  RCC_OscInitStruct.PLL.PLLP = RCC_PLLP_DIV2;
  RCC_OscInitStruct.PLL.PLLQ = 9;
  RCC_OscInitStruct.PLL.PLLR = 2;
  if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
  {
    Error_Handler();
  }

  /** Activate the Over-Drive mode
  */
  if (HAL_PWREx_EnableOverDrive() != HAL_OK)
  {
    Error_Handler();
  }

  /** Initializes the CPU, AHB and APB buses clocks
  */
  RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK|RCC_CLOCKTYPE_SYSCLK
                              |RCC_CLOCKTYPE_PCLK1|RCC_CLOCKTYPE_PCLK2;
  RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
  RCC_ClkInitStruct.AHBCLKDivider = RCC_SYSCLK_DIV1;
  RCC_ClkInitStruct.APB1CLKDivider = RCC_HCLK_DIV4;
  RCC_ClkInitStruct.APB2CLKDivider = RCC_HCLK_DIV2;

  if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_7) != HAL_OK)
  {
    Error_Handler();
  }
}

/* USER CODE BEGIN 4 */

/* USER CODE END 4 */

/**
  * @brief  This function is executed in case of error occurrence.
  * @retval None
  */
void Error_Handler(void)
{
  /* USER CODE BEGIN Error_Handler_Debug */
  /* User can add his own implementation to report the HAL error return state */
  __disable_irq();
  while (1)
  {
  }
  /* USER CODE END Error_Handler_Debug */
}
#ifdef USE_FULL_ASSERT
/**
  * @brief  Reports the name of the source file and the source line number
  *         where the assert_param error has occurred.
  * @param  file: pointer to the source file name
  * @param  line: assert_param error line source number
  * @retval None
  */
void assert_failed(uint8_t *file, uint32_t line)
{
  /* USER CODE BEGIN 6 */
  /* User can add his own implementation to report the file name and line number,
     ex: printf("Wrong parameters value: file %s on line %d\r\n", file, line) */
  /* USER CODE END 6 */
}
#endif /* USE_FULL_ASSERT */

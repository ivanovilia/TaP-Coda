/* USER CODE BEGIN Header */
/**
  ******************************************************************************
  * @file           : main.c
  * @brief          : swerve_base_f401 - ONE STM32F401 (Nucleo) drives the whole
  *                   swerve base: 4 x DDSM115 on one RS485 bus (USART1 + DE on PA8)
  *                   and 4 x ST3215 on one half-duplex servo bus (USART6, PC6),
  *                   talks protocol v2 to the PC over the ST-Link VCP (USART2).
  *
  *  Loop at 50 Hz:
  *   1. parse PC frames (interrupt-fed ring buffer)
  *   2. watchdog: no DRIVE for watchdog_ms -> all wheels 0 rpm (status bit)
  *   3. SYNC WRITE goal positions to the 4 servos (one packet)
  *   4. per motor: velocity command + read its 10-byte feedback (pos/rpm/current)
  *   5. SYNC READ present positions of the 4 servos
  *   6. send one STATE frame to the PC
  *  Budget: ~9 ms DDSM @115200 + ~1 ms servos @1M + ~4.4 ms STATE @115200 < 20 ms.
  *
  *  Wiring (see README.md): DDSM115 IDs 1..4 and ST3215 IDs 1..4 = FL, FR, RL, RR.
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

/* Private define ------------------------------------------------------------*/
/* USER CODE BEGIN PD */
#define LOOP_PERIOD_MS        20u
#define DEFAULT_WATCHDOG_MS   250u
#define DDSM_RX_TIMEOUT_MS    3u
#define SERVO_RX_TIMEOUT_MS   3u
#define DDSM_MAX_RPM          330
#define STEER_MAX_CDEG        9000     /* +-90 deg mechanical range */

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

/* Private variables ---------------------------------------------------------*/
/* USER CODE BEGIN PV */
extern UART_HandleTypeDef huart1;   /* RS485 -> DDSM115 x4          */
extern UART_HandleTypeDef huart2;   /* ST-Link VCP -> PC            */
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
/* USER CODE END PV */

/* Private function prototypes -----------------------------------------------*/
void SystemClock_Config(void);
/* USER CODE BEGIN PFP */
static void pc_send(uint8_t type, const uint8_t *payload, uint8_t len);
static void pc_text(const char *s);
/* USER CODE END PFP */

/* Private user code ---------------------------------------------------------*/
/* USER CODE BEGIN 0 */

/* ============================ PC link (USART2) ============================ */
void HAL_UART_RxCpltCallback(UART_HandleTypeDef *huart)
{
    if (huart->Instance == USART2) {
        uint16_t next = (uint16_t)((rx_head + 1u) % RX_RING_SIZE);
        if (next != rx_tail) {
            rx_ring[rx_head] = rx_byte;
            rx_head = next;
        }
        HAL_UART_Receive_IT(&huart2, &rx_byte, 1);
    }
}

void HAL_UART_ErrorCallback(UART_HandleTypeDef *huart)
{
    if (huart->Instance == USART2) {          /* overrun etc.: restart reception */
        __HAL_UART_CLEAR_OREFLAG(huart);
        HAL_UART_Receive_IT(&huart2, &rx_byte, 1);
    }
}

static int ring_get(uint8_t *b)
{
    if (rx_head == rx_tail) return 0;
    *b = rx_ring[rx_tail];
    rx_tail = (uint16_t)((rx_tail + 1u) % RX_RING_SIZE);
    return 1;
}

static void pc_send(uint8_t type, const uint8_t *payload, uint8_t len)
{
    uint8_t out[5 + SP_MAX_PAYLOAD];
    uint16_t n = SP_Pack(out, type, payload, len);
    HAL_UART_Transmit(&huart2, out, n, 10);
}

static void pc_text(const char *s)
{
    size_t n = strlen(s);
    pc_send(SP_TEXT, (const uint8_t *)s, (uint8_t)(n > SP_MAX_PAYLOAD ? SP_MAX_PAYLOAD : n));
}

static int16_t rd_i16(const uint8_t *p) { return (int16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8)); }
static uint16_t rd_u16(const uint8_t *p) { return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8)); }

/* ============================ DDSM115 (USART1, RS485) ===================== */
static uint8_t ddsm_crc(const uint8_t *d, uint8_t n) { return SP_CRC8(d, n); } /* same CRC-8/MAXIM */

static void rs485_tx(const uint8_t *pkt, uint16_t n)
{
    HAL_GPIO_WritePin(DDSM_DE_GPIO_Port, DDSM_DE_Pin, GPIO_PIN_SET);
    HAL_UART_Transmit(&huart1, (uint8_t *)pkt, n, 5);
    while (__HAL_UART_GET_FLAG(&huart1, UART_FLAG_TC) == RESET) { }
    HAL_GPIO_WritePin(DDSM_DE_GPIO_Port, DDSM_DE_Pin, GPIO_PIN_RESET);
}

static void ddsm_set_mode(uint8_t id, uint8_t mode)
{
    uint8_t p[10] = { id, DDSM_CMD_MODE, 0, 0, 0, 0, 0, 0, 0, mode };   /* no CRC for mode switch */
    rs485_tx(p, 10);
}

/* Velocity command; returns 1 and fills m if the motor answered. */
static int ddsm_drive(uint8_t id, int16_t rpm, uint8_t accel, uint8_t brk, sp_module_t *m)
{
    uint8_t p[10] = { id, DDSM_CMD_DRIVE, (uint8_t)((uint16_t)rpm >> 8), (uint8_t)rpm, 0, 0,
                      accel, brk ? 0xFF : 0x00, 0, 0 };
    p[9] = ddsm_crc(p, 9);
    __HAL_UART_CLEAR_OREFLAG(&huart1);
    __HAL_UART_FLUSH_DRREGISTER(&huart1);
    rs485_tx(p, 10);
    uint8_t r[10];
    if (HAL_UART_Receive(&huart1, r, 10, DDSM_RX_TIMEOUT_MS) != HAL_OK || r[0] != id || ddsm_crc(r, 9) != r[9]) {
        return 0;
    }
    /* feedback: ID, mode, current H L, velocity H L, position H L, error, CRC (big-endian) */
    m->current_raw = (int16_t)(((uint16_t)r[2] << 8) | r[3]);
    m->wheel_rpm   = (int16_t)(((uint16_t)r[4] << 8) | r[5]);
    m->wheel_pos   = (uint16_t)(((uint16_t)r[6] << 8) | r[7]);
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
    __HAL_UART_FLUSH_DRREGISTER(&huart6);
    sts_tx(pkt, sts_packet(pkt, STS_BROADCAST, STS_INST_SYNC_READ, params, sizeof(params)));
    /* read as much as arrives; a missing servo just shortens the stream */
    HAL_UART_Receive(&huart6, rx, sizeof(rx), SERVO_RX_TIMEOUT_MS);
    for (uint8_t i = 0; i < SP_N_MODULES; i++) {
        state.mod[i].steer_raw = 0xFFFF;
        state.mod[i].flags &= (uint8_t)~SP_MOD_SERVO_OK;
    }
    for (uint16_t k = 0; (size_t)k + 8u <= sizeof(rx); k++) {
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
    uint8_t status = 0;
    if ((HAL_GetTick() - last_drive_ms) > watchdog_ms) {
        status |= SP_ST_WATCHDOG;
        for (uint8_t i = 0; i < SP_N_MODULES; i++) {
            if (goal_rpm[i] != 0) wd_trips++;
            goal_rpm[i] = 0;
        }
    }
    if (brake) status |= SP_ST_BRAKE;

    sts_sync_write_goals();

    for (uint8_t i = 0; i < SP_N_MODULES; i++) {
        sp_module_t *m = &state.mod[i];
        if (ddsm_drive((uint8_t)(i + 1), goal_rpm[i], ddsm_accel, brake && goal_rpm[i] == 0, m)) {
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
  MX_USART1_UART_Init();
  MX_USART6_UART_Init();
  /* USER CODE BEGIN 2 */
  memset(&state, 0, sizeof(state));
  HAL_Delay(300);                                  /* let the motors boot */
  for (uint8_t i = 0; i < SP_N_MODULES; i++) {
      uint8_t on = 1;
      ddsm_set_mode((uint8_t)(i + 1), DDSM_MODE_VELOCITY);
      HAL_Delay(5);
      sts_write((uint8_t)(i + 1), STS_REG_TORQUE, &on, 1);
  }
  last_drive_ms = HAL_GetTick() - 10u * DEFAULT_WATCHDOG_MS;   /* start stopped */
  HAL_UART_Receive_IT(&huart2, &rx_byte, 1);
  pc_text("swerve_base_f401 v2 ready");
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
        control_cycle();
        HAL_GPIO_TogglePin(LD2_GPIO_Port, LD2_Pin);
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
  __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE2);

  /** Initializes the RCC Oscillators according to the specified parameters
  * in the RCC_OscInitTypeDef structure.
  */
  RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSI;
  RCC_OscInitStruct.HSIState = RCC_HSI_ON;
  RCC_OscInitStruct.HSICalibrationValue = RCC_HSICALIBRATION_DEFAULT;
  RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
  RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSI;
  RCC_OscInitStruct.PLL.PLLM = 16;
  RCC_OscInitStruct.PLL.PLLN = 336;
  RCC_OscInitStruct.PLL.PLLP = RCC_PLLP_DIV4;
  RCC_OscInitStruct.PLL.PLLQ = 7;
  if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
  {
    Error_Handler();
  }

  /** Initializes the CPU, AHB and APB buses clocks
  */
  RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK|RCC_CLOCKTYPE_SYSCLK
                              |RCC_CLOCKTYPE_PCLK1|RCC_CLOCKTYPE_PCLK2;
  RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
  RCC_ClkInitStruct.AHBCLKDivider = RCC_SYSCLK_DIV1;
  RCC_ClkInitStruct.APB1CLKDivider = RCC_HCLK_DIV2;
  RCC_ClkInitStruct.APB2CLKDivider = RCC_HCLK_DIV1;

  if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_2) != HAL_OK)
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

#ifdef  USE_FULL_ASSERT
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

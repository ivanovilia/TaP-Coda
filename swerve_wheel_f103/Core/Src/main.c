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
#include "wheel_proto.h"      /* shared bus protocol (identical to F401) */
/* USER CODE END Includes */

/* Private typedef -----------------------------------------------------------*/
/* USER CODE BEGIN PTD */
extern UART_HandleTypeDef huart3;   // ST3215 steering servo (half-duplex)
/* USER CODE END PTD */

/* Private define ------------------------------------------------------------*/
/* USER CODE BEGIN PD */
/* ---- Servo instruction IDs ---- */
#define INST_PING        0x01
#define INST_READ        0x02
#define INST_WRITE       0x03

/* ---- ST3215 register addresses ---- */
#define REG_TORQUE_ENABLE  40   // 0x28
#define REG_GOAL_POSITION  42   // 0x2A
#define REG_GOAL_SPEED     46   // 0x2E
#define REG_PRESENT_POS    56   // 0x38

/* ID of THIS wheel module (1..4). Set a unique value per board
   and label each board accordingly. */
#define WHEEL_ID   4

/* Safety watchdog and steering speed (ROS swerve_driver: steer_rate_deg_s ~ 130).
   WHEEL_CMD_TIMEOUT_MS - no SET frame for this long -> motor speed 0 (the host
   driver sends to every module at 20 Hz even when idle, so 300 ms = 6 lost frames).
   STEER_SERVO_SPEED    - ST3215 goal speed in steps/s (4096 steps = 360 deg). */
#define WHEEL_CMD_TIMEOUT_MS  300u
#define STEER_SERVO_SPEED     1500u
/* USER CODE END PD */

/* Private macro -------------------------------------------------------------*/
/* USER CODE BEGIN PM */

/* USER CODE END PM */

/* Private variables ---------------------------------------------------------*/

/* USER CODE BEGIN PV */

/* USER CODE END PV */

/* Private function prototypes -----------------------------------------------*/
void SystemClock_Config(void);
/* USER CODE BEGIN PFP */
/* =====================================================
 *  Send a servo command packet
 * ===================================================== */
void ST3215_SendPacket(uint8_t id, uint8_t instr,
                        uint8_t *params, uint8_t param_len)
{
    uint8_t packet[16];
    uint8_t checksum;
    uint8_t length = param_len + 2;

    packet[0] = 0xFF;
    packet[1] = 0xFF;
    packet[2] = id;
    packet[3] = length;
    packet[4] = instr;

    for (uint8_t i = 0; i < param_len; i++)
        packet[5 + i] = params[i];

    checksum = id + length + instr;
    for (uint8_t i = 0; i < param_len; i++)
        checksum += params[i];
    packet[5 + param_len] = ~checksum;

    /* Switch half-duplex line direction on PB10 */
    HAL_HalfDuplex_EnableTransmitter(&huart3);
    HAL_UART_Transmit(&huart3, packet, 6 + param_len, 100);
    HAL_HalfDuplex_EnableReceiver(&huart3);
}

/* =====================================================
 *  Read a servo status packet (response)
 * ===================================================== */
HAL_StatusTypeDef ST3215_ReadStatus(uint8_t *buf, uint8_t expected_len)
{
    HAL_HalfDuplex_EnableReceiver(&huart3);
    return HAL_UART_Receive(&huart3, buf, expected_len, 50);
}

/* =====================================================
 *  Enable / disable holding torque
 * ===================================================== */
void ST3215_TorqueEnable(uint8_t id, uint8_t enable)
{
    uint8_t params[2] = { REG_TORQUE_ENABLE, enable };
    ST3215_SendPacket(id, INST_WRITE, params, 2);
}

/* =====================================================
 *  Set target position (0..4095) and speed (0..4095)
 *  0..4095 maps to 0..360 degrees
 * ===================================================== */
void ST3215_SetPosition(uint8_t id, uint16_t position, uint16_t speed)
{
    uint8_t params[7];
    params[0] = REG_GOAL_POSITION;
    params[1] = position & 0xFF;          // position low byte
    params[2] = (position >> 8) & 0xFF;   // position high byte
    params[3] = 0;                        // Time (unused)
    params[4] = 0;
    params[5] = speed & 0xFF;             // speed low byte
    params[6] = (speed >> 8) & 0xFF;      // speed high byte

    ST3215_SendPacket(id, INST_WRITE, params, 7);
}

/* =====================================================
 *  Read present position
 * ===================================================== */
uint16_t ST3215_ReadPosition(uint8_t id)
{
    uint8_t params[2] = { REG_PRESENT_POS, 2 };  // start register + byte count
    ST3215_SendPacket(id, INST_READ, params, 2);

    uint8_t resp[8];
    if (ST3215_ReadStatus(resp, 8) == HAL_OK) {
        /* resp: FF FF ID LEN ERR POS_L POS_H CHK */
        return (uint16_t)resp[5] | ((uint16_t)resp[6] << 8);
    }
    return 0xFFFF;  // read error
}

/* Calibration: set current position as center (2048) */
void ST3215_CalibrateMiddle(uint8_t id)
{
    uint8_t params[2] = { REG_TORQUE_ENABLE, 128 };  // 0x80 = center calibration command
    ST3215_SendPacket(id, INST_WRITE, params, 2);
}

/* USER CODE END PFP */

/* Private user code ---------------------------------------------------------*/
/* USER CODE BEGIN 0 */
/* ========== DDSM115 on USART2 ========== */

extern UART_HandleTypeDef huart2;

/* RS485 direction control GPIO */
#define DDSM_DE_GPIO_Port   GPIOA
#define DDSM_DE_Pin         GPIO_PIN_1

/* DDSM115 commands */
#define DDSM_CMD_DRIVE      0x64   // drive command (current/velocity/position)
#define DDSM_CMD_MODE_SET   0xA0   // mode switch
#define DDSM_CMD_FEEDBACK   0x74   // request extended feedback

/* Operating modes */
#define DDSM_MODE_CURRENT   0x01
#define DDSM_MODE_VELOCITY  0x02
#define DDSM_MODE_POSITION  0x03

/* =====================================================
 *  CRC-8/MAXIM (polynomial 0x31, initial value 0x00)
 *  Used by DDSM115 over the first 9 payload bytes
 * ===================================================== */
uint8_t DDSM_CRC8(uint8_t *data, uint8_t len)
{
    uint8_t crc = 0x00;
    for (uint8_t i = 0; i < len; i++) {
        crc ^= data[i];
        for (uint8_t b = 0; b < 8; b++) {
            if (crc & 0x01)              // <-- check LSB
                crc = (crc >> 1) ^ 0x8C; // <-- 0x8C = reflected 0x31
            else
                crc >>= 1;
        }
    }
    return crc;
}

/* =====================================================
 *  Transmit a 10-byte packet over RS485
 * ===================================================== */
void DDSM_SendPacket(uint8_t *packet)
{
    /* CRC8 over the first 9 bytes */
    packet[9] = DDSM_CRC8(packet, 9);

    /* Switch RS485 transceiver to TX */
    HAL_GPIO_WritePin(DDSM_DE_GPIO_Port, DDSM_DE_Pin, GPIO_PIN_SET);

    HAL_UART_Transmit(&huart2, packet, 10, 50);

    /* Wait until the final byte is fully shifted out on the wire.
       At 115200 baud, 1 byte is ~87 us. */
    while (__HAL_UART_GET_FLAG(&huart2, UART_FLAG_TC) == RESET) { }

    /* Switch RS485 transceiver back to RX */
    HAL_GPIO_WritePin(DDSM_DE_GPIO_Port, DDSM_DE_Pin, GPIO_PIN_RESET);
}

/* =====================================================
 *  Set motor operating mode (current / velocity / position)
 * ===================================================== */
void DDSM_SetMode(uint8_t id, uint8_t mode)
{
    uint8_t packet[10] = { id, DDSM_CMD_MODE_SET, 0,0,0,0,0,0,0, mode };
    /* NOTE: for mode_set, the last byte (DATA[9]) is the mode value, not CRC,
       per the DDSM115 protocol specification. */
    HAL_GPIO_WritePin(DDSM_DE_GPIO_Port, DDSM_DE_Pin, GPIO_PIN_SET);
    HAL_UART_Transmit(&huart2, packet, 10, 50);
    while (__HAL_UART_GET_FLAG(&huart2, UART_FLAG_TC) == RESET) { }
    HAL_GPIO_WritePin(DDSM_DE_GPIO_Port, DDSM_DE_Pin, GPIO_PIN_RESET);
}

/* =====================================================
 *  Set velocity (for velocity loop mode)
 *  speed: -330..+330 rpm (signed 16-bit)
 *  accel: ramp time per 1 rpm in 0.1 ms units (0 = default)
 *  brake: 0xFF = brake, 0 = coast/run
 * ===================================================== */
void DDSM_SetVelocity(uint8_t id, int16_t speed_rpm, uint8_t accel, uint8_t brake)
{
    uint8_t packet[10];
    packet[0] = id;
    packet[1] = DDSM_CMD_DRIVE;
    packet[2] = (uint8_t)((speed_rpm >> 8) & 0xFF);  // high byte
    packet[3] = (uint8_t)( speed_rpm       & 0xFF);  // low byte
    packet[4] = 0;
    packet[5] = 0;
    packet[6] = accel;
    packet[7] = brake;
    packet[8] = 0;
    /* packet[9] is populated with CRC inside DDSM_SendPacket */
    DDSM_SendPacket(packet);
}

/* =====================================================
 *  Set position (for position loop mode)
 *  position: 0..32767 -> 0..360 deg
 * ===================================================== */
void DDSM_SetPosition_DDSM(uint8_t id, uint16_t position)
{
    uint8_t packet[10];
    packet[0] = id;
    packet[1] = DDSM_CMD_DRIVE;
    packet[2] = (uint8_t)((position >> 8) & 0xFF);
    packet[3] = (uint8_t)( position       & 0xFF);
    packet[4] = 0;
    packet[5] = 0;
    packet[6] = 0;
    packet[7] = 0;
    packet[8] = 0;
    DDSM_SendPacket(packet);
}

/* Global debug variables (inspectable in Live Expressions) */
volatile uint8_t  ddsm_last_response[10] = {0};
volatile uint8_t  ddsm_received_id = 0;
volatile HAL_StatusTypeDef ddsm_last_rx_status = HAL_ERROR;

/* Returns motor ID, or 0 if no response */
uint8_t DDSM_QueryID(void)
{
    uint8_t packet[10] = { 0xC8, 0x64, 0,0,0,0,0,0,0, 0 };
    packet[9] = DDSM_CRC8(packet, 9);

    /* Transmit */
    HAL_GPIO_WritePin(DDSM_DE_GPIO_Port, DDSM_DE_Pin, GPIO_PIN_SET);
    HAL_UART_Transmit(&huart2, packet, 10, 50);
    while (__HAL_UART_GET_FLAG(&huart2, UART_FLAG_TC) == RESET) { }

    /* Switch to RX */
    HAL_GPIO_WritePin(DDSM_DE_GPIO_Port, DDSM_DE_Pin, GPIO_PIN_RESET);

    /* Receive response */
    uint8_t response[10] = {0};
    HAL_StatusTypeDef st = HAL_UART_Receive(&huart2, response, 10, 500);

    /* Save to globals for debugger inspection */
    ddsm_last_rx_status = st;
    for (int i = 0; i < 10; i++) {
        ddsm_last_response[i] = response[i];
    }

    if (st == HAL_OK) {
        ddsm_received_id = response[0];
        return response[0];   // detected motor ID
    }
    return 0;  // no response
}

/* ============================================================================
 *  COMMAND BUS (USART1, PA10 = RX) — receive frames from F401
 * ==========================================================================*/

extern UART_HandleTypeDef huart1;   /* command bus, declared in usart.c */

/* DDSM115 motor and servo IDs, initialized at startup */
static uint8_t g_servo_id = 1;
static uint8_t g_motor_id = 1;

/* --- Command bus RX ring buffer --- */
#define BUS_RING_SIZE 64u
static volatile uint8_t  bus_ring[BUS_RING_SIZE];
static volatile uint16_t bus_head = 0;
static volatile uint16_t bus_tail = 0;
static uint8_t bus_byte;             /* single-byte interrupt RX buffer */

/* --- Frame assembler --- */
static uint8_t bframe[WP_FRAME_LEN];
static uint8_t bpos = 0;

/* --- Debug variables (Live Expressions) --- */
volatile int16_t  cmd_angle  = 0;    /* last angle command for this wheel    */
volatile int16_t  cmd_speed  = 0;    /* last speed command for this wheel    */
volatile uint32_t rx_good    = 0;    /* valid frames (CRC ok)                */
volatile uint32_t rx_crc_err = 0;    /* bad CRC count                        */
volatile uint32_t rx_for_me  = 0;    /* frames addressed to us / broadcast   */
volatile uint32_t rx_ignored = 0;    /* frames for other wheels              */
volatile uint32_t calib_count = 0;   /* center calibration counter           */
volatile uint16_t servo_pos = 0;     /* present servo position (0..4095),
                                        0xFFFF = no response                 */
volatile uint32_t last_cmd_tick = 0; /* HAL_GetTick() of last SET frame      */
volatile uint32_t wd_trips    = 0;   /* watchdog trip counter                */

/* Push a byte into the ring buffer (from ISR) */
static void Bus_Put(uint8_t b)
{
    uint16_t next = (bus_head + 1) % BUS_RING_SIZE;
    if (next != bus_tail) {
        bus_ring[bus_head] = b;
        bus_head = next;
    }
}

/* Pop a byte from the ring buffer (from main). 1 = byte read, 0 = empty */
static int Bus_Get(uint8_t *b)
{
    if (bus_head == bus_tail) return 0;
    *b = bus_ring[bus_tail];
    bus_tail = (bus_tail + 1) % BUS_RING_SIZE;
    return 1;
}

/* Execute command for THIS wheel: steering servo angle + drive motor speed. */
static void OnCommand(int16_t angle, int16_t speed)
{
    cmd_angle = angle;
    cmd_speed = speed;

    /* Convert +/-90 deg -> ST3215 ticks (center 2048, 4096 ticks / 360 deg):
       +/-90 deg = +/-1024 ticks. */
    uint16_t pos = (uint16_t)(2048 + ((int32_t)angle * 4096) / 360);
    ST3215_SetPosition(g_servo_id, pos, STEER_SERVO_SPEED);
    last_cmd_tick = HAL_GetTick();

    /* Send velocity directly to motor (rpm). Brake 0 = run. */
    DDSM_SetVelocity(g_motor_id, speed, 5, 0);
}

/* Same parser as on F401: wait for SOF, collect 8 bytes, verify CRC,
   and filter by WHEEL_ID. */
static void Bus_Parse(uint8_t b)
{
    if (bpos == 0) {
        if (b == WP_SOF) bframe[bpos++] = b;
        return;
    }
    bframe[bpos++] = b;
    if (bpos >= WP_FRAME_LEN) {
        bpos = 0;
        if (!WP_CheckCRC(bframe)) {
            rx_crc_err++;
            return;
        }
        rx_good++;

        uint8_t id  = bframe[WP_OFF_ID];
        uint8_t cmd = bframe[WP_OFF_CMD];
        if (id == WHEEL_ID || id == WP_ID_BROADCAST) {
            rx_for_me++;

            if (cmd == WP_CMD_SET) {
                int16_t angle = WP_GetAngle(bframe);
                int16_t speed = WP_GetSpeed(bframe);
                if (angle > WP_ANGLE_MAX) angle = WP_ANGLE_MAX;
                if (angle < WP_ANGLE_MIN) angle = WP_ANGLE_MIN;
                OnCommand(angle, speed);
            }
            else if (cmd == WP_CMD_CALIB) {
                /* Servo center calibration. Wheel must be aligned with the zero mark!
                   The servo stores its current angle as 2048 in EEPROM. */
                ST3215_CalibrateMiddle(g_servo_id);
                calib_count++;
            }
            /* ignore unknown commands */
        } else {
            rx_ignored++;
        }
    }
}

/* USART1 RX callback: enqueue byte and re-arm interrupt RX. */
void HAL_UART_RxCpltCallback(UART_HandleTypeDef *huart)
{
    if (huart->Instance == USART1) {
        Bus_Put(bus_byte);
        HAL_UART_Receive_IT(&huart1, &bus_byte, 1);
    }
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
  MX_USART1_UART_Init();
  MX_USART2_UART_Init();
  MX_USART3_UART_Init();
  /* USER CODE BEGIN 2 */
  HAL_Delay(500);

  g_servo_id = 1;                       // default servo ID

  /* Query motor ID. Returns 0 if hardware is disconnected (fine for RX-only tests). */
  uint8_t real_id = DDSM_QueryID();
  if (real_id != 0) {
      g_motor_id = real_id;
  }

  ST3215_TorqueEnable(g_servo_id, 1);   // enable torque

  /* === Configure DDSM115 === */
  HAL_GPIO_WritePin(DDSM_DE_GPIO_Port, DDSM_DE_Pin, GPIO_PIN_RESET); // RX mode
  HAL_Delay(50);

  DDSM_SetMode(g_motor_id, DDSM_MODE_VELOCITY);   // velocity loop mode

  HAL_Delay(100);

  /* Servo center calibration is NOT performed automatically at boot.
     It is triggered explicitly by a host command (WP_CMD_CALIB) once the
     wheel is aligned to the zero mark. The servo persists zero in EEPROM. */

  /* Startup alignment: move servo to 0 deg (center 2048) at moderate speed
     (500). Drive motor remains stopped. */
  ST3215_SetPosition(g_servo_id, 2048, 500);

  /* Start interrupt-driven RX on the command bus (USART1) */
  HAL_UART_Receive_IT(&huart1, &bus_byte, 1);
  /* USER CODE END 2 */

  /* Infinite loop */
  /* USER CODE BEGIN WHILE */
  uint32_t last_pos_read = 0;
  while (1)
  {
    /* Drain and parse bytes received from the command bus. No blocking delays
       or demo motion — the wheel moves ONLY on incoming commands. */
    uint8_t b;
    while (Bus_Get(&b)) {
        Bus_Parse(b);
    }

    /* Watchdog: if commands stop arriving (host hung, USB unplugged, or node
       crashed) -> stop the drive motor while keeping steering angle unchanged. */
    if (cmd_speed != 0 && (HAL_GetTick() - last_cmd_tick) > WHEEL_CMD_TIMEOUT_MS) {
        DDSM_SetVelocity(g_motor_id, 0, 5, 0);
        cmd_speed = 0;
        wd_trips++;
    }

    /* Periodically (~200 ms) poll current servo position for debugging
       (visible in Live Expressions as servo_pos; 0xFFFF = no response). */
    if (HAL_GetTick() - last_pos_read >= 200) {
        last_pos_read = HAL_GetTick();
        servo_pos = ST3215_ReadPosition(g_servo_id);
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

  /** Initializes the RCC Oscillators according to the specified parameters
  * in the RCC_OscInitTypeDef structure.
  */
  RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSE;
  RCC_OscInitStruct.HSEState = RCC_HSE_ON;
  RCC_OscInitStruct.HSEPredivValue = RCC_HSE_PREDIV_DIV1;
  RCC_OscInitStruct.HSIState = RCC_HSI_ON;
  RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
  RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSE;
  RCC_OscInitStruct.PLL.PLLMUL = RCC_PLL_MUL9;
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

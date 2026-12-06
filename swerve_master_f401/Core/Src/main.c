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
#include "wheel_proto.h"      /* shared bus protocol (place in Core/Inc/)     */
#include <string.h>
/* USER CODE END Includes */

/* Private typedef -----------------------------------------------------------*/
/* USER CODE BEGIN PTD */

/* USER CODE END PTD */

/* Private define ------------------------------------------------------------*/
/* USER CODE BEGIN PD */

/* USER CODE END PD */

/* Private macro -------------------------------------------------------------*/
/* USER CODE BEGIN PM */

/* USER CODE END PM */

/* Private variables ---------------------------------------------------------*/

/* USER CODE BEGIN PV */
/* huart2: host link (USB-VCP), huart1: wheel bus. Declared in usart.c */
extern UART_HandleTypeDef huart2;
extern UART_HandleTypeDef huart1;

/* --- Host RX ring buffer (USART2) --- */
#define RX_RING_SIZE 64u
static volatile uint8_t  rx_ring[RX_RING_SIZE];
static volatile uint16_t rx_head = 0;   /* written by ISR  */
static volatile uint16_t rx_tail = 0;   /* read by main    */

/* Single-byte HAL interrupt receive buffer */
static uint8_t rx_byte;

/* --- Frame assembler --- */
static uint8_t frame_buf[WP_FRAME_LEN];
static uint8_t frame_pos = 0;

/* Last valid received command (inspect in Live Expressions) */
volatile uint8_t  last_id     = 0;
volatile int16_t  last_angle  = 0;
volatile int16_t  last_speed  = 0;
volatile uint32_t good_frames = 0;
volatile uint32_t crc_errors  = 0;
volatile uint32_t tx_frames   = 0;   /* frames forwarded to USART1 bus */
/* USER CODE END PV */

/* Private function prototypes -----------------------------------------------*/
void SystemClock_Config(void);
/* USER CODE BEGIN PFP */
static void Ring_Put(uint8_t b);
static int  Ring_Get(uint8_t *b);
static void Parser_Feed(uint8_t b);
static void OnValidFrame(const uint8_t *frame);
/* USER CODE END PFP */

/* Private user code ---------------------------------------------------------*/
/* USER CODE BEGIN 0 */

/* Push a byte into the ring buffer (called from ISR) */
static void Ring_Put(uint8_t b)
{
    uint16_t next = (rx_head + 1) % RX_RING_SIZE;
    if (next != rx_tail) {          /* space available */
        rx_ring[rx_head] = b;
        rx_head = next;
    }
    /* drop byte if buffer is full (expected on overflow) */
}

/* Pop a byte from the ring buffer (called from main). 1 = byte read, 0 = empty */
static int Ring_Get(uint8_t *b)
{
    if (rx_head == rx_tail) return 0;   /* empty */
    *b = rx_ring[rx_tail];
    rx_tail = (rx_tail + 1) % RX_RING_SIZE;
    return 1;
}

/* Byte-by-byte frame parser.
 * Wait for SOF (0xAA), collect 8 bytes, then validate CRC.
 * Non-SOF bytes while idle are discarded for resynchronization. */
static void Parser_Feed(uint8_t b)
{
    if (frame_pos == 0) {
        if (b == WP_SOF) {
            frame_buf[frame_pos++] = b;   /* start of frame */
        }
        /* skip noise before SOF */
        return;
    }

    frame_buf[frame_pos++] = b;

    if (frame_pos >= WP_FRAME_LEN) {
        frame_pos = 0;                    /* frame complete, reset index */
        if (WP_CheckCRC(frame_buf)) {
            good_frames++;
            OnValidFrame(frame_buf);
        } else {
            crc_errors++;                 /* bad CRC — drop frame */
        }
    }
}

/* Handle a valid frame: record state, toggle LD2 (PA5), and forward to USART1. */
static void OnValidFrame(const uint8_t *frame)
{
    last_id    = frame[WP_OFF_ID];
    last_angle = WP_GetAngle(frame);
    last_speed = WP_GetSpeed(frame);

    /* Activity indicator: toggle onboard LED LD2 (PA5).
       Requires PA5 configured as GPIO_Output in CubeMX.
       Comment out if PA5 is not configured as an output. */
    HAL_GPIO_TogglePin(GPIOA, GPIO_PIN_5);

    /* --- Transparent bridge ---
       Forward the raw 8-byte frame to the wheel bus on USART1 (PA9 TX).
       The master does not inspect wheel_id; each wheel node filters its
       own address. Blocking TX: 8 bytes @ 115200 baud ~ 0.7 ms. */
    HAL_UART_Transmit(&huart1, (uint8_t *)frame, WP_FRAME_LEN, 10);
    tx_frames++;
}

/* HAL callback: one byte received on USART2.
 * Enqueue the byte and immediately re-arm interrupt reception. */
void HAL_UART_RxCpltCallback(UART_HandleTypeDef *huart)
{
    if (huart->Instance == USART2) {
        Ring_Put(rx_byte);
        HAL_UART_Receive_IT(&huart2, &rx_byte, 1);  /* re-arm 1-byte RX */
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
  MX_USART2_UART_Init();
  MX_USART1_UART_Init();
  /* USER CODE BEGIN 2 */
  /* Start interrupt-driven RX for the first byte (USART2 = host link) */
  HAL_UART_Receive_IT(&huart2, &rx_byte, 1);
  /* USER CODE END 2 */

  /* Infinite loop */
  /* USER CODE BEGIN WHILE */
  while (1)
  {
    /* USER CODE END WHILE */

    /* USER CODE BEGIN 3 */
    /* Drain bytes queued by the ISR and feed the frame parser */
    uint8_t b;
    while (Ring_Get(&b)) {
        Parser_Feed(b);
    }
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

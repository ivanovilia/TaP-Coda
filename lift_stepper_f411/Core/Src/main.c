/* USER CODE BEGIN Header */
/**
  ******************************************************************************
  * @file           : main.c
  * @brief          : Main program body
  ******************************************************************************
  * Степпер на TIM2 PWM + прерывание. Команды с RPi5 по USART2.
  * Формат: <revs> <dir> <maxspeed>\n   напр.  5 + 3000
  *   dir = + / - / cw / ccw / 1 / -1   ("+" = вверх)
  * При старте - блокирующий хоминг: отъезд -> поиск нуля внизу ->
  * калибровка хода вверх -> парковка. Затем рабочий режим с мягкими пределами.
  * Концевики (PB0 верх / PB1 низ) - аппаратная страховка через EXTI.
  ******************************************************************************
  */
/* USER CODE END Header */
/* Includes ------------------------------------------------------------------*/
#include "main.h"
#include "tim.h"
#include "usart.h"
#include "gpio.h"

/* USER CODE BEGIN Includes */
#include "stepper.h"
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
/* USER CODE END Includes */

/* USER CODE BEGIN PV */
static uint8_t  rx_byte;
static char     cmd_buf[48];
static uint8_t  cmd_len = 0;
static volatile bool line_ready = false;
static char     line_copy[48];
/* USER CODE END PV */

/* Private function prototypes -----------------------------------------------*/
void SystemClock_Config(void);
/* USER CODE BEGIN PFP */
static void uart_print(const char *s);
static void handle_line(char *line);
static void when_done_announce(void);
static void handle_limit_flag(void);
/* USER CODE END PFP */

/* USER CODE BEGIN 0 */

static void uart_print(const char *s)
{
    HAL_UART_Transmit(&huart2, (uint8_t *)s, strlen(s), 200);
}

void HAL_TIM_PWM_PulseFinishedCallback(TIM_HandleTypeDef *htim)
{
    if (htim->Instance == STEPPER_TIM_INSTANCE) {
        Stepper_OnPulse();
    }
}

/* Аварийный стоп срабатывает МГНОВЕННО на первый фронт концевика - это
   защита, осторожничать нельзя. Антидребезг раздельный для каждого концевика
   и короткий (2 мс): глушит только повторный дребезг того же контакта,
   но не блокирует реальное срабатывание второго концевика. */
void HAL_GPIO_EXTI_Callback(uint16_t GPIO_Pin)
{
    static uint32_t top_ms = 0, bot_ms = 0;
    uint32_t now = HAL_GetTick();

    if (GPIO_Pin == LIMIT_TOP_Pin) {
        if (now - top_ms < 2U) return;
        top_ms = now;
        Stepper_EmergencyStop(+1);
    } else if (GPIO_Pin == LIMIT_BOT_Pin) {
        if (now - bot_ms < 2U) return;
        bot_ms = now;
        Stepper_EmergencyStop(-1);
    }
}

void HAL_UART_RxCpltCallback(UART_HandleTypeDef *huart)
{
    if (huart->Instance == USART2) {
        char ch = (char)rx_byte;
        if (ch == '\n' || ch == '\r') {
            if (cmd_len > 0 && !line_ready) {
                cmd_buf[cmd_len] = '\0';
                memcpy(line_copy, cmd_buf, cmd_len + 1);
                line_ready = true;
            }
            cmd_len = 0;
        } else if (cmd_len < sizeof(cmd_buf) - 1) {
            cmd_buf[cmd_len++] = ch;
        } else {
            cmd_len = 0;
        }
        HAL_UART_Receive_IT(&huart2, &rx_byte, 1);
    }
}

static void handle_line(char *line)
{
    if (!strcmp(line, "?") || !strcmp(line, "help")) {
        uart_print("Send: <revs> <dir> <maxspeed>  (+ = up)\r\n");
        return;
    }
    if (!strcmp(line, "stop")) {
        /* claude_test: плавная остановка по команде (ROS lift_driver: отмена цели / e-stop) */
        Stepper_Stop();
        uart_print("OK: stop\r\n");
        return;
    }
    if (!strcmp(line, "pos")) {
        char m[48];
        snprintf(m, sizeof(m), "POS: %ld / travel %ld\r\n",
                 (long)Stepper_GetPosition(), (long)Stepper_GetTravel());
        uart_print(m);
        return;
    }
    if (!strcmp(line, "lim")) {
        /* Текущее состояние пинов концевиков. 1 = активен (нажат/наводка). */
        int top = (HAL_GPIO_ReadPin(LIMIT_TOP_GPIO_Port, LIMIT_TOP_Pin) == LIMIT_ACTIVE_LEVEL);
        int bot = (HAL_GPIO_ReadPin(LIMIT_BOT_GPIO_Port, LIMIT_BOT_Pin) == LIMIT_ACTIVE_LEVEL);
        char m[48];
        snprintf(m, sizeof(m), "LIM: top=%d  bot=%d\r\n", top, bot);
        uart_print(m);
        return;
    }

    char *tokRevs  = strtok(line, " \t");
    char *tokDir   = strtok(NULL, " \t");
    char *tokSpeed = strtok(NULL, " \t");
    char *tokExtra = strtok(NULL, " \t");

    if (!tokRevs || !tokDir || !tokSpeed) {
        uart_print("ERR: need <revs> <dir> <maxspeed>\r\n");
        return;
    }
    if (tokExtra) { uart_print("ERR: too many fields\r\n"); return; }

    char *endp;
    float revs = strtod(tokRevs, &endp);
    if (*endp != '\0') { uart_print("ERR: revs not a number\r\n"); return; }
    if (revs < STEP_REVS_MIN || revs > STEP_REVS_MAX) {
        uart_print("ERR: revs out of range\r\n"); return;
    }

    int8_t sign = 0;
    if      (!strcmp(tokDir,"+") || !strcmp(tokDir,"1")  || !strcmp(tokDir,"cw"))  sign = 1;
    else if (!strcmp(tokDir,"-") || !strcmp(tokDir,"-1") || !strcmp(tokDir,"ccw")) sign = -1;
    else { uart_print("ERR: bad dir (+/-/cw/ccw/1/-1)\r\n"); return; }

    float maxsps = strtod(tokSpeed, &endp);
    if (*endp != '\0') { uart_print("ERR: speed not a number\r\n"); return; }
    if (maxsps < STEP_SPEED_MIN || maxsps > STEP_SPEED_MAX) {
        uart_print("ERR: speed out of range\r\n"); return;
    }

    int32_t steps = (int32_t)(revs * STEPS_PER_REV + 0.5f);
    if (steps <= 0) { uart_print("ERR: 0 steps\r\n"); return; }
    steps *= sign;

    if (Stepper_IsBusy()) { uart_print("BUSY\r\n"); return; }

    if (!Stepper_MoveSteps(steps, maxsps)) {
        /* отказ: упёрлись бы в концевик или мягкий предел */
        uart_print("ERR: rejected (limit/soft-limit)\r\n");
        return;
    }

    char msg[64];
    snprintf(msg, sizeof(msg), "OK: %ld steps @ %ld sps\r\n",
             (long)(steps > 0 ? steps : -steps), (long)maxsps);
    uart_print(msg);
}
/* USER CODE END 0 */

int main(void)
{
  /* USER CODE BEGIN 1 */
  /* USER CODE END 1 */

  HAL_Init();

  /* USER CODE BEGIN Init */
  /* USER CODE END Init */

  SystemClock_Config();

  /* USER CODE BEGIN SysInit */
  /* USER CODE END SysInit */

  MX_GPIO_Init();
  MX_TIM2_Init();
  MX_USART2_UART_Init();
  /* USER CODE BEGIN 2 */
  Stepper_Init();
  HAL_Delay(200);

  uart_print("STM32 stepper. Homing...\r\n");
  HAL_UART_Receive_IT(&huart2, &rx_byte, 1);

  Stepper_SetLogger(uart_print);   /* включить трассировку хоминга */

  if (Stepper_RunHoming()) {
      char m[64];
      snprintf(m, sizeof(m), "HOMED. travel %ld steps. Ready.\r\n",
               (long)Stepper_GetTravel());
      uart_print(m);
  } else {
      uart_print("HOMING FAILED. Check limits/wiring.\r\n");
      uart_print("Type 'lim' to check switch pins by hand.\r\n");
      /* Привести таймер в чистое состояние, чтобы ручные команды работали. */
      HAL_TIM_PWM_Stop_IT(&htim2, STEPPER_TIM_CHANNEL);
      TIM2->CCER |= TIM_CCER_CC1E;
      g_limit_hit = false;
  }
  /* USER CODE END 2 */

  /* USER CODE BEGIN WHILE */
  while (1)
  {
    handle_limit_flag();
    if (line_ready) {
        handle_line(line_copy);
        line_ready = false;
    }
    when_done_announce();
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

  __HAL_RCC_PWR_CLK_ENABLE();
  __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE1);

  RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSI;
  RCC_OscInitStruct.HSIState = RCC_HSI_ON;
  RCC_OscInitStruct.HSICalibrationValue = RCC_HSICALIBRATION_DEFAULT;
  RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
  RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSI;
  RCC_OscInitStruct.PLL.PLLM = 8;
  RCC_OscInitStruct.PLL.PLLN = 100;
  RCC_OscInitStruct.PLL.PLLP = RCC_PLLP_DIV2;
  RCC_OscInitStruct.PLL.PLLQ = 4;
  if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
  {
    Error_Handler();
  }

  RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK|RCC_CLOCKTYPE_SYSCLK
                              |RCC_CLOCKTYPE_PCLK1|RCC_CLOCKTYPE_PCLK2;
  RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
  RCC_ClkInitStruct.AHBCLKDivider = RCC_SYSCLK_DIV1;
  RCC_ClkInitStruct.APB1CLKDivider = RCC_HCLK_DIV2;
  RCC_ClkInitStruct.APB2CLKDivider = RCC_HCLK_DIV1;

  if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_3) != HAL_OK)
  {
    Error_Handler();
  }
}

/* USER CODE BEGIN 4 */
static void when_done_announce(void)
{
    static bool was_busy = false;
    bool busy = Stepper_IsBusy();
    if (was_busy && !busy) {
        uart_print("DONE\r\n");
    }
    was_busy = busy;
}

static void handle_limit_flag(void)
{
    if (!g_limit_hit) return;
    g_limit_hit = false;

    HAL_TIM_PWM_Stop_IT(&htim2, STEPPER_TIM_CHANNEL);
    TIM2->CCER |= TIM_CCER_CC1E;

    if (g_limit_which > 0) uart_print("LIMIT: top, stopped\r\n");
    else                   uart_print("LIMIT: bottom, stopped\r\n");

    /* ENA при стопе по концевику больше не снимается (вал держит позицию).
       Этот вызов - просто страховка, что драйвер включён. */
    Stepper_Enable(true);
}
/* USER CODE END 4 */

void Error_Handler(void)
{
  /* USER CODE BEGIN Error_Handler_Debug */
  __disable_irq();
  while (1)
  {
  }
  /* USER CODE END Error_Handler_Debug */
}

#ifdef  USE_FULL_ASSERT
void assert_failed(uint8_t *file, uint32_t line)
{
  /* USER CODE BEGIN 6 */
  /* USER CODE END 6 */
}
#endif /* USE_FULL_ASSERT */

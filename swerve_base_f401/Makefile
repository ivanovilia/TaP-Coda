# Command-line build (the STM32CubeIDE project is the reference; this is for CI / quick checks).
#   make            -> build/swerve_base_f401.elf/.bin
#   make flash      -> st-flash (stlink-tools) to a Nucleo-F401RE
TARGET  = swerve_base_f401
BUILD   = build
PREFIX ?= arm-none-eabi-
CC      = $(PREFIX)gcc
OBJCOPY = $(PREFIX)objcopy
SIZE    = $(PREFIX)size

C_SOURCES = $(wildcard Core/Src/*.c) \
  $(addprefix Drivers/STM32F4xx_HAL_Driver/Src/, stm32f4xx_hal.c stm32f4xx_hal_cortex.c stm32f4xx_hal_dma.c \
    stm32f4xx_hal_dma_ex.c stm32f4xx_hal_exti.c stm32f4xx_hal_flash.c stm32f4xx_hal_flash_ex.c \
    stm32f4xx_hal_flash_ramfunc.c stm32f4xx_hal_gpio.c stm32f4xx_hal_pwr.c stm32f4xx_hal_pwr_ex.c \
    stm32f4xx_hal_rcc.c stm32f4xx_hal_rcc_ex.c stm32f4xx_hal_uart.c)
ASM_SOURCES = Core/Startup/startup_stm32f401retx.s
LDSCRIPT = STM32F401RETX_FLASH.ld

MCU    = -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard
DEFS   = -DUSE_HAL_DRIVER -DSTM32F401xE
INCS   = -ICore/Inc -IDrivers/STM32F4xx_HAL_Driver/Inc -IDrivers/STM32F4xx_HAL_Driver/Inc/Legacy \
         -IDrivers/CMSIS/Device/ST/STM32F4xx/Include -IDrivers/CMSIS/Include
CFLAGS = $(MCU) $(DEFS) $(INCS) -Os -g -Wall -Wextra -Wno-unused-parameter -ffunction-sections -fdata-sections -std=gnu11
LDFLAGS = $(MCU) -T$(LDSCRIPT) --specs=nano.specs --specs=nosys.specs -Wl,--gc-sections -Wl,-Map=$(BUILD)/$(TARGET).map

OBJS = $(addprefix $(BUILD)/,$(notdir $(C_SOURCES:.c=.o))) $(addprefix $(BUILD)/,$(notdir $(ASM_SOURCES:.s=.o)))
vpath %.c $(sort $(dir $(C_SOURCES)))
vpath %.s $(sort $(dir $(ASM_SOURCES)))

all: $(BUILD)/$(TARGET).bin

$(BUILD)/%.o: %.c | $(BUILD)
	$(CC) -c $(CFLAGS) $< -o $@
$(BUILD)/%.o: %.s | $(BUILD)
	$(CC) -c $(MCU) -x assembler-with-cpp $< -o $@
$(BUILD)/$(TARGET).elf: $(OBJS)
	$(CC) $(OBJS) $(LDFLAGS) -o $@
	$(SIZE) $@
$(BUILD)/$(TARGET).bin: $(BUILD)/$(TARGET).elf
	$(OBJCOPY) -O binary $< $@
$(BUILD):
	mkdir -p $@
flash: $(BUILD)/$(TARGET).bin
	st-flash --reset write $< 0x08000000
clean:
	rm -rf $(BUILD)
.PHONY: all clean flash

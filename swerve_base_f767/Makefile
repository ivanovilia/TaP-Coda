# Command-line build (the STM32CubeIDE project is the reference; this is for CI / quick checks).
#   make            -> build/swerve_base_f767.elf/.bin
#   make flash      -> st-flash (stlink-tools) to an NUCLEO-F767ZI
TARGET  = swerve_base_f767
BUILD   = build
PREFIX ?= arm-none-eabi-
CC      = $(PREFIX)gcc
OBJCOPY = $(PREFIX)objcopy
SIZE    = $(PREFIX)size

C_SOURCES = $(wildcard Core/Src/*.c Drivers/STM32F7xx_HAL_Driver/Src/*.c)
ASM_SOURCES = Core/Startup/startup_stm32f767zitx.s
LDSCRIPT = STM32F767ZITX_FLASH.ld

MCU    = -mcpu=cortex-m7 -mthumb -mfpu=fpv5-d16 -mfloat-abi=hard
DEFS   = -DUSE_HAL_DRIVER -DSTM32F767xx
INCS   = -ICore/Inc -IDrivers/STM32F7xx_HAL_Driver/Inc -IDrivers/STM32F7xx_HAL_Driver/Inc/Legacy \
         -IDrivers/CMSIS/Device/ST/STM32F7xx/Include -IDrivers/CMSIS/Include
CFLAGS = $(MCU) $(DEFS) $(INCS) -Os -g -Wall -Wextra -Wno-unused-parameter -ffunction-sections -fdata-sections -std=gnu11
LDFLAGS = $(MCU) -T$(LDSCRIPT) --specs=nano.specs --specs=nosys.specs -Wl,--gc-sections -Wl,-Map=$(BUILD)/$(TARGET).map

OBJS = $(addprefix $(BUILD)/,$(notdir $(C_SOURCES:.c=.o))) $(addprefix $(BUILD)/,$(notdir $(ASM_SOURCES:.s=.o)))
vpath %.c $(sort $(dir $(C_SOURCES)))
vpath %.s $(sort $(dir $(ASM_SOURCES)))

all: $(BUILD)/$(TARGET).bin

$(BUILD)/%.o: %.c | $(BUILD)
	$(CC) -MMD -MP -c $(CFLAGS) $< -o $@
$(BUILD)/%.o: %.s | $(BUILD)
	$(CC) -c $(MCU) -x assembler-with-cpp $< -o $@
$(BUILD)/$(TARGET).elf: $(OBJS)
	$(CC) $(OBJS) $(LDFLAGS) -o $@
	$(SIZE) $@
$(BUILD)/$(TARGET).bin: $(BUILD)/$(TARGET).elf
	$(OBJCOPY) -O binary $< $@
$(BUILD):
	mkdir -p $@
-include $(OBJS:.o=.d)

flash: $(BUILD)/$(TARGET).bin
	st-flash --reset write $< 0x08000000
clean:
	rm -rf $(BUILD)
.PHONY: all clean flash

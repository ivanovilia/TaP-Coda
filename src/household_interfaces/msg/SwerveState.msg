# Raw feedback of the swerve base (protocol v2, single STM32 controlling all wheels).
# Arrays are ordered by module: [front_left, front_right, rear_left, rear_right].
std_msgs/Header header

uint8 last_cmd_seq          # seq of the last DRIVE frame the MCU applied
uint32 mcu_time_ms
bool watchdog_stopped       # MCU stopped the wheels because commands timed out
bool brake

float32[4] steer_angle      # rad, measured by ST3215 (NaN if the servo did not answer)
float32[4] wheel_velocity   # rad/s at the wheel, measured by DDSM115 (sign already corrected)
float32[4] wheel_position   # rad, unwrapped, accumulated since driver start
float32[4] wheel_current    # A (approximate, from the DDSM115 torque current field)
uint8[4] ddsm_error         # DDSM115 error byte
bool[4] ddsm_ok
bool[4] servo_ok

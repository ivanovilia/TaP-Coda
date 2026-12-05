"""Support the serial and Feetech-specific LeRobot motor APIs."""

import time

from lerobot import motors as motor_api

if hasattr(motor_api, "SerialMotorsBus"):
    from lerobot.motors import DriveMode, SerialMotorsBus
else:
    from lerobot.motors import MotorCalibration
    from lerobot.motors.feetech import DriveMode, FeetechMotorsBus, OperatingMode

    from lerobot.utils.utils import enter_pressed, move_cursor_up

    class SerialMotorsBus(FeetechMotorsBus):
        def _measure_limited_ranges(self, motors):
            previous = self.sync_read("Present_Position", motors, normalize=False, num_retry=5)
            mins, maxes = previous.copy(), previous.copy()
            wrapped = set()
            while True:
                positions = self.sync_read("Present_Position", motors, normalize=False, num_retry=5)
                print(f"{'NAME':<16} {'MIN':>6} {'POS':>6} {'MAX':>6}")
                for motor in motors:
                    value = positions[motor]
                    resolution = self.model_resolution_table[self.motors[motor].model]
                    if abs(value - previous[motor]) >= resolution / 2:
                        wrapped.add(motor)
                    mins[motor] = min(mins[motor], value)
                    maxes[motor] = max(maxes[motor], value)
                    if mins[motor] == 0 and maxes[motor] == resolution - 1:
                        wrapped.add(motor)
                    status = "  recenter required" if motor in wrapped else ""
                    print(f"{motor:<16} {mins[motor]:6} {value:6} {maxes[motor]:6}{status}")
                if enter_pressed():
                    break
                previous = positions
                move_cursor_up(len(motors) + 1)
                time.sleep(0.02)

            retry = [m for m in motors if m in wrapped or mins[m] == maxes[m]]
            return mins, maxes, retry

        def _has_register(self, motor, register):
            return register in self.model_ctrl_table[self.motors[motor].model]

        def set_operating_mode(self, mode, motor):
            self.write("Operating_Mode", motor, OperatingMode[mode.upper()].value)

        def record_calibration(self, mode, *, full_turn_motors, inverted_motors, motors):
            self.disable_torque()
            for motor in motors:
                self.set_operating_mode(mode, motor)
            input("Center the selected joints and press ENTER to set homing offsets.")
            offsets = self.set_half_turn_homings(motors)
            limited = [motor for motor in motors if motor not in full_turn_motors]
            mins, maxes = {}, {}
            while limited:
                print(f"Move {', '.join(limited)} through their ranges, then press ENTER.")
                low, high, retry = self._measure_limited_ranges(limited)
                mins.update(low)
                maxes.update(high)
                if retry:
                    input(f"Encoder crossed zero or no motion measured. Center {', '.join(retry)} "
                          "halfway between the physical travel limits and press ENTER to retry.")
                    offsets.update(self.set_half_turn_homings(retry))
                limited = retry
            for motor in full_turn_motors:
                mins[motor] = 0
                maxes[motor] = self.model_resolution_table[self.motors[motor].model] - 1
            return {
                motor: MotorCalibration(
                    id=self.motors[motor].id,
                    drive_mode=int(motor in inverted_motors),
                    homing_offset=offsets[motor],
                    range_min=mins[motor],
                    range_max=maxes[motor],
                )
                for motor in motors
            }

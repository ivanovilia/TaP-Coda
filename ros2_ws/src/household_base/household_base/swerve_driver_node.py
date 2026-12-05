"""ROS 2 driver for the 4-module swerve base.

  /cmd_vel (geometry_msgs/Twist)  ->  wheel bus (protocol v1 or v2)
  /base/estop (std_msgs/Bool)     ->  latched stop until a False is received

Publishes
  /wheel_odom (nav_msgs/Odometry)      v2: from measured wheels; v1: from the
                                        commanded twist (dead reckoning, only
                                        for diagnostics - use LIO odometry)
  /swerve/joint_states (JointState)    steering angles + wheel velocities
  /swerve/state (SwerveState)          v2 raw feedback

Safety: zero velocity if /cmd_vel is older than cmd_timeout; frames are sent
at a fixed rate even when idle so a firmware watchdog (v2, patched v1) sees a
live link; zero frames are sent on shutdown. Wheel speeds are scaled down
while the steering servos are still turning towards their targets.
"""

from __future__ import annotations

import math
import threading
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from std_srvs.srv import Trigger

from household_base import wheel_proto as wp
from household_base.kinematics import (
    MODULE_NAMES,
    SteeringEstimator,
    SwerveKinematics,
    rectangle,
    steering_slowdown,
)
from household_base.safety import AccelLimiter, CommandGate, Odometry2D, Twist2D

try:
    from household_interfaces.msg import SwerveState
except ImportError:  # interfaces not built: v1 still works
    SwerveState = None


def yaw_to_quat(yaw: float):
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


class SerialLink:
    """pyserial wrapper that reconnects; `dry_run` keeps the bytes in memory."""

    def __init__(self, port: str, baud: int, dry_run: bool, logger):
        self.port, self.baud, self.dry_run, self.log = port, baud, dry_run, logger
        self._ser = None
        self._next_try = 0.0
        self.sent: list[bytes] = []

    def _ensure(self) -> bool:
        if self.dry_run:
            return True
        if self._ser is not None:
            return True
        if time.monotonic() < self._next_try:
            return False
        self._next_try = time.monotonic() + 1.0
        try:
            import serial  # pyserial

            self._ser = serial.Serial(self.port, self.baud, timeout=0.0, write_timeout=0.05, exclusive=True)
            self.log.info(f"opened {self.port} @ {self.baud}")
            return True
        except Exception as e:  # noqa: BLE001
            self.log.warn(f"cannot open {self.port}: {e}", throttle_duration_sec=5.0)
            self._ser = None
            return False

    def write(self, data: bytes) -> bool:
        if not self._ensure():
            return False
        if self.dry_run:
            self.sent.append(data)
            del self.sent[:-64]
            return True
        try:
            self._ser.write(data)
            return True
        except Exception as e:  # noqa: BLE001
            self.log.error(f"serial write failed: {e}")
            self._close()
            return False

    def read(self) -> bytes:
        if self.dry_run or not self._ensure():
            return b""
        try:
            n = self._ser.in_waiting
            return self._ser.read(n) if n else b""
        except Exception as e:  # noqa: BLE001
            self.log.error(f"serial read failed: {e}")
            self._close()
            return b""

    def _close(self) -> None:
        try:
            if self._ser is not None:
                self._ser.close()
        finally:
            self._ser = None

    def close(self) -> None:
        self._close()


class SwerveDriver(Node):
    def __init__(self) -> None:
        super().__init__("swerve_driver")
        p = self.declare_parameter
        p("port", "/dev/swerve_base")
        p("baud", 115200)
        p("protocol", "v1")  # v1: master and per-wheel MCUs, v2: single MCU
        p("dry_run", False)
        p("rate_hz", 20.0)
        p("cmd_timeout", 0.5)
        p("wheel_radius", 0.05)  # m  TODO measure (DDSM115 hub motor)
        p("wheelbase", 0.40)  # m, front-rear module distance  TODO measure
        p("track", 0.36)  # m, left-right module distance     TODO measure
        p("x_offset", 0.0)  # m, chassis centre relative to base_footprint
        p("max_wheel_rpm", 300.0)
        p("max_vel_lin", 0.5)
        p("max_vel_ang", 1.0)
        p("max_accel_lin", 0.6)
        p("max_decel_lin", 1.0)
        p("max_accel_ang", 1.5)
        # Per module, order FL, FR, RL, RR
        p("wheel_ids", [1, 2, 3, 4])  # WHEEL_ID of each swerve_wheel_f103 (v1)
        p("v2_module_ids", [1, 2, 3, 4])  # wire ID for each ROS module (FL, FR, RL, RR)
        p("drive_sign", [1, -1, 1, -1])  # +1 if positive rpm drives the module forward
        p("steer_sign", [1, 1, 1, 1])  # +1 if positive servo angle turns the module CCW
        p("steer_offset_deg", [0.0, 0.0, 0.0, 0.0])
        p("steer_limit_deg", 90.0)  # >90 adds hysteresis around +-90 deg (must match firmware STEER_MAX_CDEG)
        p("steer_rate_deg_s", 17.0)  # v1 estimate: firmware servo speed 200 ~ 17.6 deg/s
        p("steer_slowdown", True)
        p("v2_watchdog_ms", 250)
        p("v2_steer_speed", 0)  # ST3215 goal speed, 0 = maximum
        p("v2_ddsm_accel", 5)
        p("front_pair_odom", False)
        p("servo_feedback_tolerance_s", 0.0)
        # How long a drive motor may miss replies (ddsm_ok false) before the base is held.
        # Its last good RPM is used meanwhile. A reported DDSM error still stops at once.
        p("ddsm_feedback_tolerance_s", 0.0)
        p("odom_frame", "odom")
        p("base_frame", "base_footprint")
        p("publish_odom_tf", False)  # LIO bridge owns odom->base_footprint by default
        p("publish_nav_odom", False)
        # Twist variance of measured (v2) wheel odometry. Raise it when the firmware refreshes
        # each wheel's RPM slowly (F767 round-robin), so the EKF does not over-trust stale speeds.
        p("odom_twist_variance", 0.01)

        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.protocol = g("protocol")
        if self.protocol not in ("v1", "v2"):
            raise ValueError("protocol must be v1 or v2")
        self.rate = float(g("rate_hz"))
        self.steer_limit_deg = float(g("steer_limit_deg"))
        if not math.isfinite(self.steer_limit_deg) or not (90.0 <= self.steer_limit_deg <= 180.0):
            raise ValueError("steer_limit_deg must be in [90, 180]")
        self.kin = SwerveKinematics(
            rectangle(g("wheelbase"), g("track"), g("x_offset")),
            wheel_radius=g("wheel_radius"),
            steer_limit=math.radians(self.steer_limit_deg),
        )
        odom_modules = self.kin.modules[:2] if g("front_pair_odom") else self.kin.modules
        self.odom_kin = SwerveKinematics(odom_modules, wheel_radius=self.kin.wheel_radius)
        self.odom_feedback_valid = False
        self.kin.max_wheel_speed = self.kin.rpm_to_speed(g("max_wheel_rpm"))
        self.gate = CommandGate(g("cmd_timeout"), g("max_vel_lin"), g("max_vel_ang"))
        self.limiter = AccelLimiter(g("max_accel_lin"), g("max_accel_ang"), g("max_decel_lin"))
        self.wheel_ids = list(g("wheel_ids"))
        module_ids = list(g("v2_module_ids"))
        if sorted(module_ids) != [1, 2, 3, 4]:
            raise ValueError("v2_module_ids must be a permutation of [1, 2, 3, 4]")
        self.v2_wire_to_ros = [module_ids.index(wire_id) for wire_id in range(1, 5)]
        self.v2_ros_to_wire = [wire_id - 1 for wire_id in module_ids]
        self.drive_sign = [float(s) for s in g("drive_sign")]
        self.steer_sign = [float(s) for s in g("steer_sign")]
        self.steer_offset = [math.radians(float(o)) for o in g("steer_offset_deg")]
        self.estimator = SteeringEstimator(4, math.radians(g("steer_rate_deg_s")))
        self.use_slowdown = bool(g("steer_slowdown"))
        self.odom_frame, self.base_frame = g("odom_frame"), g("base_frame")
        self.publish_tf = bool(g("publish_odom_tf"))
        self.odom_twist_var = float(g("odom_twist_variance"))
        if not math.isfinite(self.odom_twist_var) or self.odom_twist_var <= 0:
            raise ValueError("odom_twist_variance must be finite and positive")

        self.link = SerialLink(g("port"), int(g("baud")), bool(g("dry_run")), self.get_logger())
        self.parser = wp.V2Parser()
        self.seq = 0
        self.odom = Odometry2D()
        self.last_feedback: wp.StateFrame | None = None
        self.last_feedback_t = 0.0
        self.servo_tolerance = float(g("servo_feedback_tolerance_s"))
        if not math.isfinite(self.servo_tolerance) or self.servo_tolerance < 0:
            raise ValueError("servo_feedback_tolerance_s must be finite and nonnegative")
        self.servo_samples = [None] * 4  # (measured angle, MCU milliseconds, host monotonic seconds)
        self.ddsm_tolerance = float(g("ddsm_feedback_tolerance_s"))
        if not math.isfinite(self.ddsm_tolerance) or self.ddsm_tolerance < 0:
            raise ValueError("ddsm_feedback_tolerance_s must be finite and nonnegative")
        self.ddsm_samples = [None] * 4  # (wheel rpm, host monotonic seconds) of the last good reply
        self.steering_deadline = 0.0
        self.measured_angles: list[float] | None = None
        self.wheel_unwrap = [None] * 4  # last raw DDSM positions
        self.wheel_pos = [0.0] * 4
        self._lock = threading.Lock()

        self.create_subscription(Twist, "cmd_vel", self._on_cmd, 10)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Bool, "base/estop", self._on_estop, latched)
        self.pub_odom = self.create_publisher(Odometry, "wheel_odom", 10)
        self.pub_nav_odom = self.create_publisher(Odometry, "odom", 10) if g("publish_nav_odom") else None
        self.pub_js = self.create_publisher(JointState, "swerve/joint_states", 10)
        self.pub_state = self.create_publisher(SwerveState, "swerve/state", 10) if SwerveState else None
        self.create_service(Trigger, "swerve/calibrate_steer", self._on_calib)
        if self.publish_tf:
            from tf2_ros import TransformBroadcaster

            self.tf = TransformBroadcaster(self)
        self._last_tick = time.monotonic()
        if self.protocol == "v2":
            self.v2_config = wp.v2_config(g("v2_watchdog_ms"), g("v2_steer_speed"), g("v2_ddsm_accel"))
            self.v2_configured = False
        self.timer = self.create_timer(1.0 / self.rate, self._tick)
        self.get_logger().info(
            f"swerve driver up: protocol {self.protocol}, {self.rate:g} Hz, timeout {self.gate.timeout:g} s"
        )

    # ------------------------------------------------------------- callbacks
    def _on_cmd(self, msg: Twist) -> None:
        with self._lock:
            self.gate.on_cmd(Twist2D(msg.linear.x, msg.linear.y, msg.angular.z), time.monotonic())

    def _on_estop(self, msg: Bool) -> None:
        with self._lock:
            if msg.data and not self.gate.estop:
                self.get_logger().warn("E-STOP latched")
            if not msg.data and self.gate.estop:
                self.get_logger().info("E-STOP released")
            self.gate.set_estop(bool(msg.data))

    def _on_calib(self, _req, res):
        if not self.gate.timed_out:
            res.success, res.message = False, "base is being commanded; stop it first"
            return res
        if self.protocol == "v1":
            for wid in self.wheel_ids:
                self.link.write(wp.v1_calib(wid))
        else:
            self.link.write(wp.v2_calib_steer(0x0F))
        self.kin.reset_angles()
        self.estimator.angles = [0.0] * 4
        res.success, res.message = True, "steering centre stored; wheels must have been aligned straight"
        return res

    # ------------------------------------------------------------- main loop
    def _tick(self) -> None:
        now = time.monotonic()
        dt = min(0.2, max(1e-3, now - self._last_tick))
        self._last_tick = now
        if self.protocol == "v2":
            self._read_feedback()
        with self._lock:
            target = self.gate.target(now)
            estop = self.gate.estop
        feedback_missing = self.protocol == "v2" and not self.link.dry_run and (
            self.measured_angles is None or time.monotonic() > self.steering_deadline
        )
        twist = self.limiter.hard_stop() if estop or feedback_missing else self.limiter.step(target, dt)
        cmds = self.kin.inverse(twist.vx, twist.vy, twist.wz)
        angles = [c.angle for c in cmds]
        current = self.measured_angles if self.measured_angles is not None else self.estimator.angles
        k = steering_slowdown(angles, current) if self.use_slowdown else 1.0
        speeds = [c.speed * k for c in cmds]
        self.estimator.update(angles, dt)

        servo_deg = [math.degrees(self.steer_sign[i] * angles[i] + self.steer_offset[i]) for i in range(4)]
        rpm = [self.drive_sign[i] * self.kin.speed_to_rpm(speeds[i]) for i in range(4)]
        self._send(servo_deg, rpm, brake=estop)

        if self.protocol == "v1":
            # No feedback: dead-reckon what we asked for, with estimated steering.
            est = self.kin.forward(self.estimator.angles, speeds)
            self._publish_odom(Twist2D(*est), dt, measured=False)
            self._publish_joints(self.estimator.angles, speeds)

    def _send(self, servo_deg, rpm, brake: bool) -> None:
        if self.protocol == "v1":
            for i, wid in enumerate(self.wheel_ids):
                self.link.write(wp.v1_set(wid, servo_deg[i], rpm[i]))
        else:
            if not self.v2_configured:
                self.v2_configured = self.link.write(self.v2_config)
                if not self.v2_configured:
                    return
            self.seq = (self.seq + 1) & 0xFF
            wire_angles = [servo_deg[i] for i in self.v2_wire_to_ros]
            wire_rpm = [rpm[i] for i in self.v2_wire_to_ros]
            self.v2_configured = self.link.write(
                wp.v2_drive(self.seq, wire_angles, wire_rpm, brake, steer_limit_deg=self.steer_limit_deg)
            )
            if not self.v2_configured:
                self.measured_angles = None

    # ------------------------------------------------------------- feedback (v2)
    def _read_feedback(self) -> None:
        for ftype, payload in self.parser.feed(self.link.read()):
            if ftype == wp.V2_STATE:
                try:
                    self._on_state(wp.v2_parse_state(payload))
                except ValueError as e:
                    self.get_logger().warn(str(e), throttle_duration_sec=5.0)
            elif ftype == wp.V2_TEXT:
                self.get_logger().info(f"[mcu] {payload.decode(errors='replace')}")
        if self.last_feedback_t and time.monotonic() - self.last_feedback_t > 0.5:
            self.get_logger().warn("no v2 feedback from swerve base", throttle_duration_sec=2.0)
            if self.last_feedback is not None:
                self.measured_angles = None
                self.last_feedback = None
                self.v2_configured = False
                self.odom_feedback_valid = False
                self.wheel_unwrap = [None] * 4
            # Publish zero twist with dt=0 so downstream EKF stops integrating stale velocity.
            self._publish_odom(Twist2D(), 0.0, measured=True)

    def _on_state(self, st: wp.StateFrame) -> None:
        now = time.monotonic()
        prev = self.last_feedback
        dt = ((st.t_ms - prev.t_ms) & 0xFFFFFFFF) / 1000.0 if prev else 0.0
        continuous = 0.0 < dt <= 0.5 and now - self.last_feedback_t <= 0.5
        if not continuous:
            self.servo_samples = [None] * 4
            self.ddsm_samples = [None] * 4
            self.wheel_unwrap = [None] * 4
        self.last_feedback, self.last_feedback_t = st, now
        modules = [st.modules[i] for i in self.v2_ros_to_wire]
        module_valid = []
        self.steering_deadline = now + 0.5  # existing whole-link timeout
        angles, speeds, wvel = [], [], []
        for i, m in enumerate(modules):
            if m.servo_ok:
                servo = (m.steer_raw - 2048) * 2.0 * math.pi / wp.SERVO_COUNTS
                angle = (servo - self.steer_offset[i]) / self.steer_sign[i]
                self.servo_samples[i] = (angle, st.t_ms, now)
            sample = self.servo_samples[i]
            usable = m.servo_ok
            angle = self.estimator.angles[i]
            if sample is not None:
                measured, tick, received = sample
                if self.servo_tolerance > 0:
                    mcu_age = ((st.t_ms - tick) & 0xFFFFFFFF) / 1000.0
                    deadline = min(received, now - mcu_age) + self.servo_tolerance
                    self.steering_deadline = min(self.steering_deadline, deadline)
                    usable = now <= deadline
                if usable:
                    angle = measured
            angles.append(angle)
            fresh = m.ddsm_ok and not m.ddsm_err
            if fresh:
                self.ddsm_samples[i] = (m.wheel_rpm, now)
            elif m.ddsm_ok:  # the motor answered with an error: never coast on an older sample
                self.ddsm_samples[i] = None
            last = self.ddsm_samples[i]
            held = (not fresh and not m.ddsm_ok and last is not None and self.ddsm_tolerance > 0
                    and now - last[1] <= self.ddsm_tolerance)
            module_valid.append(usable and (fresh or held))
            w = 0.0
            if held:
                w = self.drive_sign[i] * last[0] * 2.0 * math.pi / 60.0  # position unwrap resumes on the next reply
            elif fresh:
                w = self.drive_sign[i] * m.wheel_rpm * 2.0 * math.pi / 60.0
                prev_pos = self.wheel_unwrap[i]
                if prev_pos is not None:
                    d = (m.wheel_pos - prev_pos + wp.DDSM_POS_COUNTS // 2) % wp.DDSM_POS_COUNTS - wp.DDSM_POS_COUNTS // 2
                    self.wheel_pos[i] += self.drive_sign[i] * d * 2.0 * math.pi / wp.DDSM_POS_COUNTS
                self.wheel_unwrap[i] = m.wheel_pos
            else:
                self.wheel_unwrap[i] = None
            wvel.append(w)
            speeds.append(w * self.kin.wheel_radius)
        valid = all(module_valid)
        odom_count = len(self.odom_kin.modules)
        odom_mask = module_valid[:odom_count]
        odom_valid = all(odom_mask)
        self.measured_angles = angles if valid else None
        if odom_valid:
            twist = self.odom_kin.forward(angles[:odom_count], speeds[:odom_count])
            self._publish_odom(Twist2D(*twist), dt if continuous and self.odom_feedback_valid else 0.0,
                               measured=True)
            self.odom_feedback_valid = True
        elif sum(odom_mask) >= 3:
            # Base is held stopped on a single-module fault; keep publishing measured twist from
            # the 3 healthy corners so base_ekf tracks deceleration instead of coasting on stale velocity.
            twist = self.odom_kin.forward_subset(angles[:odom_count], speeds[:odom_count], odom_mask)
            self._publish_odom(Twist2D(*twist), dt if continuous and self.odom_feedback_valid else 0.0,
                               measured=True)
            self.odom_feedback_valid = True
        else:
            # Multiple modules offline (e.g. e-stop): publish zero twist with dt=0 so base_ekf
            # immediately zeroes its velocity instead of spinning/drifting /odom.
            self._publish_odom(Twist2D(), 0.0, measured=True)
            self.odom_feedback_valid = False
        if not valid:
            faults = [
                f"{name}(ID {slot + 1}, motor_ok={m.ddsm_ok}, servo_ok={m.servo_ok}, "
                f"error=0x{m.ddsm_err:02x}{'' if m.ddsm_ok else ' (stale)'})"
                for name, slot, m, ok in zip(MODULE_NAMES, self.v2_ros_to_wire, modules, module_valid)
                if not ok
            ]
            self.get_logger().warn("Holding base stopped: " + ", ".join(faults), throttle_duration_sec=2.0)
        self._publish_joints(angles, speeds)
        if self.pub_state is not None:
            msg = SwerveState()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.last_cmd_seq, msg.mcu_time_ms = st.seq, st.t_ms
            msg.watchdog_stopped = bool(st.status & wp.V2_STATUS_WATCHDOG)
            msg.brake = bool(st.status & wp.V2_STATUS_BRAKE)
            msg.steer_angle = [a if m.servo_ok else float("nan") for a, m in zip(angles, modules)]
            msg.wheel_velocity = wvel
            msg.wheel_position = list(self.wheel_pos)
            msg.wheel_current = [m.current_raw * 8.0 / 32767.0 for m in modules]
            msg.ddsm_error = [m.ddsm_err for m in modules]
            msg.ddsm_ok = [m.ddsm_ok for m in modules]
            msg.servo_ok = [m.servo_ok for m in modules]
            self.pub_state.publish(msg)

    # ------------------------------------------------------------- publishing
    def _publish_odom(self, tw: Twist2D, dt: float, measured: bool) -> None:
        self.odom.step(tw, dt)
        msg = Odometry()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.odom_frame
        msg.child_frame_id = self.base_frame
        msg.pose.pose.position.x, msg.pose.pose.position.y = self.odom.x, self.odom.y
        q = yaw_to_quat(self.odom.yaw)
        o = msg.pose.pose.orientation
        o.x, o.y, o.z, o.w = q
        msg.twist.twist.linear.x, msg.twist.twist.linear.y = tw.vx, tw.vy
        msg.twist.twist.angular.z = tw.wz
        var = 0.01 if measured else 1.0  # v1 odometry is a guess
        twist_var = self.odom_twist_var if measured else 1.0
        for i in (0, 7, 35):
            msg.pose.covariance[i] = var
            msg.twist.covariance[i] = twist_var
        for i in (14, 21, 28):
            msg.pose.covariance[i] = 1e6
            msg.twist.covariance[i] = 1e6
        self.pub_odom.publish(msg)
        if self.pub_nav_odom is not None:
            self.pub_nav_odom.publish(msg)
        if self.publish_tf:
            from geometry_msgs.msg import TransformStamped

            t = TransformStamped()
            t.header = msg.header
            t.child_frame_id = self.base_frame
            t.transform.translation.x, t.transform.translation.y = self.odom.x, self.odom.y
            t.transform.rotation = msg.pose.pose.orientation
            self.tf.sendTransform(t)

    def _publish_joints(self, angles, speeds) -> None:
        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = [f"{n}_steer" for n in MODULE_NAMES] + [f"{n}_wheel" for n in MODULE_NAMES]
        js.position = list(angles) + list(self.wheel_pos)
        js.velocity = [0.0] * 4 + [s / self.kin.wheel_radius for s in speeds]
        self.pub_js.publish(js)

    def stop(self) -> None:
        """Send zero speeds (keep angles) a few times; called on shutdown."""
        angles = self.kin.last_angles
        servo_deg = [math.degrees(self.steer_sign[i] * angles[i] + self.steer_offset[i]) for i in range(4)]
        for _ in range(3):
            if self.protocol == "v2":
                self.link.write(wp.v2_stop())
            else:
                self._send(servo_deg, [0.0] * 4, brake=True)
            time.sleep(0.02)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SwerveDriver()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.stop()
        node.link.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

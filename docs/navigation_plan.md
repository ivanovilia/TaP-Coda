# Navigation, base and behavior tree: plan and how-to

For NUCLEO-F767ZI with measured wheel odometry, see [F767 navigation](navigation_f767.md).

Branch `claude_test`. Packages added: `household_interfaces`, `household_base`,
`household_navigation`, `household_bringup`, `household_bt`. Firmware counterpart:
`robocup-firmware@claude_test` (`swerve_base_f401`, watchdog in `swerve_wheel_f103`,
`stop` in `lift_stepper_f411`).

## 1. Architecture

```
 Unitree L2 ──► unitree_lidar_ros2 ──► Point-LIO ──► /aft_mapped_to_init ──► lio_odom_bridge ──► /odom + TF odom→base_footprint
     │                                     └──────► /cloud_registered (map recorder)
     └── /unilidar/cloud ──► pointcloud_to_laserscan ──► /scan ──► AMCL / slam_toolbox
                         └──────────────────────────────────────► local costmap (voxel layer)

 /koda/voice_intent, /mission/command ──► mission_node (py_trees BT + skill FSMs)
        ──► Nav2 actions (navigate_to_pose, drive_on_heading, spin) ──► /cmd_vel
        ──► lift/move, run_policy, arm/move_to_named_pose
 /cmd_vel ──► swerve_driver (IK, watchdog, accel limit, e-stop) ──► serial ──► STM32
```

TF tree: `map → odom → base_footprint → base_link → unilidar_lidar / unilidar_imu`.
Mount offsets live in `household_bringup/config/robot.yaml`.

**Lidar mount.** The L2 sits low at the front with the dome pointing forward, i.e. pitch +90°
(lidar z → robot x). Its hemispherical FOV sees the front and sides only, the rear is blind.
Consequences: the custom BT `navigate_to_pose_no_backup.xml` never reverses, RPP has reversing
disabled, MPPI uses `PreferForwardCritic`, and the footprint is padded.

## 2. Phases

| Phase | What | Low-level change | State |
|---|---|---|---|
| 0. Crude demo | Point-LIO odometry (no wheel odom), AMCL on saved map, RPP forward-only, v1 protocol | F103 300 ms watchdog + faster steering servo (optional) | Implemented, runtime-untested with Nav2 |
| 1. Single STM | `swerve_base_f401` drives 4×DDSM115 on RS485 + 4×ST3215 directly, protocol v2 with STATE feedback | New firmware, rewiring: one RS485 bus for DDSM, one half-duplex TTL bus for servos | Firmware builds; not flashed |
| 2. Wheel odometry fusion | `/wheel_odom` (v2 feedback) + LIO in `robot_localization` EKF | none | Driver publishes `/wheel_odom`; EKF config TODO |
| 3. Omni control | MPPI Omni model, lateral moves for docking at tables | v2 (needs real steering feedback) | Config `nav2_controller_omni.yaml` |
| 4. Rear safety / people | Rear ToF/ultrasonic or 2nd cheap lidar, RealSense person tracking for "come here" | sensor add | Plan |
| 5. 3D localisation | Localise against `map3d.pcd` (Point-LIO relocalisation or NDT) instead of 2D AMCL | none | Plan |

Step-by-step migration to two STM32 boards (lift + swerve base), marked as after-demo work:
**[low_level_migration.md](low_level_migration.md)**.

Why one STM is feasible: DDSM115 motors have IDs on a shared RS485 bus (115200 baud),
ST3215 servos have IDs on a shared 1 Mbaud half-duplex bus with SYNC WRITE / SYNC READ. One F401 can command
all 8 actuators at 50 Hz with room to spare and can report real steering angle, wheel position,
rpm and current. That removes the F401→4×F103 relay and makes feedback possible.

## 3. Protocol v2 (PC ↔ swerve_base_f401)

Frame `A5 5A type len payload… crc8` (CRC-8/MAXIM over type+len+payload), little-endian.

| Type | Dir | Payload |
|---|---|---|
| 0x01 DRIVE | → | seq u8, flags u8, 4×{steer i16 0.01°, speed i16 0.1 rpm} (FL, FR, RL, RR) |
| 0x02 STOP | → | — |
| 0x03 CALIB | → | mask u8 (servo centre = current position) |
| 0x04 CONFIG | → | watchdog_ms u16, steer_speed u16, ddsm_accel u8 |
| 0x05 PING | → | — |
| 0x06 SET_DDSM_ID / 0x07 SET_SERVO_ID | → | new id (only one device on the bus) |
| 0x81 STATE | ← | seq u8, t_ms u32, status u8, 4×{steer_raw u16, wheel_pos u16, wheel_rpm i16, current i16, err u8, flags u8} (46 B) |
| 0x82 PONG / 0x83 TEXT | ← | version / log text |

Firmware stops all wheels if no DRIVE arrives within `watchdog_ms` (default 250 ms, set by the driver).
v1 (`0xAA id cmd angle rpm crc`, 8 bytes) is still supported by `swerve_driver protocol:=v1`.

## 4. How-to

All scripts are in `src/household_bringup/scripts/`. Workspace assumed at `~/robocup_ws`
(override with `WS=`).

### 4.1 Install (laptop or Jetson)
```
./install_nav_deps.sh           # apt deps + arch check for the Unitree SDK lib
# put unilidar_sdk2/unitree_lidar_ros2 and a ROS 2 Point-LIO port into ~/robocup_ws/src
cd ~/robocup_ws && colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
./setup_l2_network.sh           # host 192.168.1.2 for lidar 192.168.1.62 (ethernet)
./setup_base_devices.sh         # probes STM boards, writes udev: /dev/swerve_base, /dev/lift
./test_swerve_directions.sh     # robot on blocks: guided steer/drive direction check per module,
                                # prints wheel_ids / drive_sign / steer_sign for base.yaml
```
If your Point-LIO launch file is named differently, pass
`lio_pkg:=<pkg>/<file>.launch.py` (and `lidar_pkg:=` for the driver).

### 4.2 Record rooms with only the laptop + L2 (no robot)
```
./record_rooms.sh flat
CAMERA=/camera/camera/color/image_raw/compressed ./record_rooms.sh flat   # also keyframe pictures
```
Start where the robot will start (that spot becomes the map origin, `home`). Hold still 2 s,
then walk slowly holding the lidar dome-forward at roughly robot height; close loops. Ctrl+C
saves `~/household_maps/session_flat/` (map3d.pcd, trajectory, keyframes, session.yaml), converts it
to `flat.yaml/.pgm` for Nav2 and opens the POI editor.

### 4.3 Tag points of interest (GUI)
```
./edit_pois.sh flat     # = ros2 run household_navigation poi_editor ~/household_maps/flat.yaml
```
Click-drag on free space to create a POI and set its heading (the direction the robot should
face, e.g. towards the sorting table). Drag to move, right-drag to rotate. Fill name, type
(table, sorting_table, shelf, room, home, person_spot…), aliases ("sorting table, the table"),
description. "Add image…" attaches photos, "Nearest keyframe" attaches the camera keyframe recorded
closest to the POI. Ctrl+S writes `locations.yaml` next to the map. The mission node reloads it
automatically, so "bring the cup to the sorting table" resolves by name or alias.

On the robot you can also save the current pose: `ros2 run household_navigation save_location kitchen`.

### 4.3b Test localisation and POIs by hand (no robot)
`./handheld_test.sh flat`: carry the L2, watch AMCL on the saved map, get "at sorting_table" events and
planned paths to POIs. Full steps: [handheld_test.md](handheld_test.md).

### 4.4 Alternative: map with the robot (slam_toolbox)
`./run_mapping.sh` (teleop opens), then `map_saver_cli -f ~/household_maps/flat`.

### 4.5 Navigation demo
```
./run_nav_demo.sh                                   # v1 firmware, RPP, AMCL on flat.yaml
./run_nav_demo.sh protocol:=v2 controller:=omni bt:=true
./stop_base.sh                                      # e-stop latch + zero cmd_vel
```
Set the initial pose in RViz if the robot is not at `home`, then "2D Goal Pose".

### 4.6 Behavior tree
```
ros2 launch household_bt mission.launch.py sim:=true        # fake action servers, no robot
ros2 topic pub -1 /mission/command std_msgs/String "data: 'go to the kitchen'"
ros2 topic echo /mission/status                             # active node + ASCII tree
```
Tree: `Koda` selector → E-stop › Stop › Task (Dispatch → Finish) › Idle. Dispatch covers
go home / go to place / come here / fetch (navigate → Pick FSM → navigate → Handover FSM) /
step / turn / lift / gripper / wave / free-form language task (VLA policy). Pick and Handover are the
so101-cell CellFSM states ported as tick-driven skill FSMs with retry and escalation. A new
command preempts the current one; "stop" halts everything.

The BT talks to the arm only via `run_policy` and `arm/move_to_named_pose` actions and
`arm/grip_state`; those servers belong to the arm/VLA stack.

## 5. Values to measure before trusting the demo

All are marked TODO in `household_base/config/base.yaml` and `household_bringup/config/robot.yaml`:
- wheel radius, wheelbase, track; drive sign per wheel and steering sign/offsets
  (`ros2 run household_base wheel_test identify` walks you through it)
- lidar mount x/z/pitch relative to `base_link`, `base_link` height
- footprint (currently ±0.28 × ±0.24 m) and lift `metres_per_rev`

## 6. Moving to Jetson Orin

Nothing in these packages is architecture-specific (pure Python + apt packages on JetPack 6 /
Ubuntu 22.04). Check: the Unitree SDK picks its `aarch64` static lib (the install script reports
it); build Point-LIO in Release; MPPI costs more CPU than RPP, so lower `batch_size` if the
controller misses its rate; re-run `setup_base_devices.sh` (udev rules are per machine); PyTorch
for the VLA needs the NVIDIA Jetson wheels, not pip's default.

## 7. Testing status

Unit tests (`colcon test` for household_base / household_navigation / household_bt / household_bringup)
pass, and the drivers, LIO bridge, map recorder → map conversion, POI editor and BT (with fake
servers) were run end-to-end in a Humble container. The Nav2 and slam_toolbox configurations could
not be run here, so expect parameter tuning on the first real run.

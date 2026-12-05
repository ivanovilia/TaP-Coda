# Handheld navigation test (laptop + Unitree L2, no robot)

What it tests, with nothing but the laptop and the lidar in your hand:

| Works without the robot | Needs the robot |
|---|---|
| Point-LIO odometry instead of wheels | Driving: controller, `/cmd_vel`, swerve base |
| 3D cloud → level 2D scan, even when the lidar is tilted | Footprint / collision checking while moving |
| Localisation on the saved map (AMCL), or live SLAM | Real mounting height and the blind rear |
| POIs drawn on the map and "you are at the sorting table" events | Behavior tree missions |
| Planned path from where you stand to any POI (drawn, not driven) | |

## 0. Once

```
cd ~/robocup_ws/src/robocup-ros2/src/household_bringup/scripts   # wherever the repo is
./install_nav_deps.sh            # Nav2, slam_toolbox, pointcloud_to_laserscan, RViz plugins
./setup_l2_network.sh            # laptop 192.168.1.2 for the L2 on ethernet
cd ~/robocup_ws && colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
```
The workspace must also contain the L2 driver (`unitree_lidar_ros2`) and your Point-LIO port. If their
package or launch names differ, pass `lidar_pkg:= lidar_launch:= lio_pkg:= lio_launch:=` (see 5).

## 1. Map and POIs

```
./record_rooms.sh flat           # walk the rooms; Ctrl+C -> ~/household_maps/flat.yaml, opens the POI editor
./edit_pois.sh flat              # later: add / move POIs (sorting table, kitchen, home...), Ctrl+S
```
Remember the spot and heading where the recording started: that is the map origin (0, 0, facing +x).

If you made the 2D map another way, it works too, but its origin is wherever that tool put it:
use RViz "2D Pose Estimate" at the start (step 3).

## 2. Run

```
./handheld_test.sh flat          # AMCL on the saved map (what the robot will do)
HOLD=0.8 ./handheld_test.sh flat # if you carry the lidar 0.8 m above the floor instead of 0.2 m
```
1. Stand at the recording start spot, dome pointing the same way, lidar at the height you set with `HOLD`.
2. Hold it **still for 2 s**: the bridge reads gravity from the L2's IMU (log: `gravity up (body) = ...`).
   If it says "lidar moved during the gravity estimate", hold stiller.
3. If you are not at the map origin, click **2D Pose Estimate** in RViz where you are and drag the heading.
4. Walk slowly. Keep the dome roughly forward; tilting it by hand is fine.

RViz (`config/handheld.rviz`) shows:
- **Map** in grey, **Scan (2D slice)** in red: the red points should sit on the map's walls.
- **AMCL particles** should shrink to a tight cluster after a few metres.
- **Trail (localised)** in green: where the localisation thinks you walked.
- **POIs**: orange discs with an arrow (the heading tagged in the editor) and the name; they turn
  green while you stand inside one.

The terminal prints the pose every 3 s and:
```
>>> AT 'sorting_table'  (0.42 m, turn +85 deg to face it like the tagged pose)
<<< left 'sorting_table'
```
The same as JSON on `/poi/event` and `/poi/nearest` (for scripts / the behavior tree).

## 3. Ask for a path (nothing moves)

```
ros2 topic pub -1 /poi/goto std_msgs/String "{data: 'sorting table'}"     # name or any alias
```
or click **2D Goal Pose** in RViz. The planner's path from where you stand is drawn in blue (`/poi/plan`)
and its length is printed. It uses the robot footprint and inflation from `nav2_common.yaml`, so a POI tagged
too close to a wall shows up here as "no path".

## 4. Other modes

```
./handheld_test.sh flat none     # saved map + raw Point-LIO, no AMCL: how far LIO alone drifts
./handheld_test.sh flat slam     # slam_toolbox builds a new 2D map live (no saved map needed)
```
- `none`: walk a loop through the flat and come back to the start; the green trail's end vs the start is the
  LIO drift. Compare with `amcl`, which should pull it back onto the walls.
- `slam`: the new map's origin is again where you start, so POIs from the old map line up if you start at
  the same spot. Save it with `ros2 run nav2_map_server map_saver_cli -f ~/household_maps/flat_slam`.

## 5. Options

`./handheld_test.sh <map> <mode> [launch args]`, launch file `household_navigation/handheld_test.launch.py`:

| Argument | Default | |
|---|---|---|
| `hold_height` (`HOLD=`) | 0.20 | lidar height above the floor (m); the 2D slice is 0.08–1.6 m above the floor |
| `poi_radius` | 0.6 | "at the POI" radius (leave at +0.3 m) |
| `plan` | true | run planner_server for `/poi/goto` |
| `lidar_frame` | unilidar_lidar | frame_id of `/unilidar/cloud` |
| `cloud_topic` / `imu_topic` | /unilidar/cloud, /unilidar/imu | |
| `start_lidar` / `start_lio` | true | false if you start the driver / Point-LIO yourself |
| `lidar_pkg`, `lidar_launch`, `lio_pkg`, `lio_launch` | unitree_lidar_ros2/launch.py, point_lio/mapping_unilidar_l2.launch.py | |

## 6. Things to try

- Walk past windows, mirrors and glass doors: watch the red scan and the particles.
- Block the lidar with your body for a second: AMCL should hold, Point-LIO should not jump
  (a jump > 0.5 m is logged by the bridge).
- "Kidnap": cover the lidar, walk to another room, uncover. AMCL won't recover by itself: use 2D Pose Estimate.
  (That is the case the robot will handle by starting at its dock.)
- Tag a POI, walk to it from different sides: the `AT` message should fire at the same place.

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| RViz: "no transform from unilidar_lidar" / scan empty | wait for the 2 s gravity step; check `lidar_frame` matches `ros2 topic echo /unilidar/cloud --field header` |
| TF warning "unilidar_lidar has two parents" | your driver already publishes a TF for that frame: set `lidar_frame:=` to the cloud frame not published by anything else, or turn the driver's TF off |
| Red scan rotated / mirrored vs the map | the map origin is not where you stand: 2D Pose Estimate. Mirrored means the dome was pointing backwards at start |
| Red scan shows the floor / nothing | `HOLD` doesn't match how high you carry it |
| Map opens but AMCL never localises | `set_initial_pose` is the map origin: start there or use 2D Pose Estimate |
| `poi_monitor: no TF map -> base_footprint` | Point-LIO not running (no `/aft_mapped_to_init`) or AMCL not initialised yet |

## How it works

```
L2 driver ─ /unilidar/imu ───────────────┐ (first second: gravity)
          ─ /unilidar/cloud ─────────────│────────────► pointcloud_to_laserscan (in base_footprint) ─► /scan
Point-LIO ─ /aft_mapped_to_init ─► lio_odom_bridge ─► /odom, TF odom→base_footprint (level, under the lidar)
                                                    └► TF base_footprint→unilidar_lidar (hand tilt + height)
map_server + AMCL (/scan) ─► TF map→odom          poi_monitor ─► /poi/markers, /poi/event, /poi/trail
planner_server ◄─ /poi/goto, /goal_pose ─ poi_monitor ─► /poi/plan
```
On the robot the same bridge runs with the fixed mount from `household_bringup/config/robot.yaml`
instead of the gravity step, and the base driver takes `/cmd_vel`.

Tested so far with recorded-style fake Point-LIO/IMU data (bridge, levelling, POI events, path request);
the Nav2 nodes and the real L2 have not been run together yet.

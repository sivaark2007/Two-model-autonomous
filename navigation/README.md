# Navigation: SLAM localization + perception + Nav2 + safety

## Decision dashboard (watch only, nothing moves)

```bash
cd ~/Autonomous/navigation
./start_dashboard.sh                          # live ZED camera -> http://localhost:8080
DASHBOARD_BIND=0.0.0.0 ./start_dashboard.sh   # from a laptop: http://<jetson-ip>:8080 (no password)
./start_dashboard.sh svo ~/svo/loop1.svo2     # on a recording
```
The page shows the camera picture, GO / SLOW / STOP / EMERGENCY STOP with speed and reason, the steering angle,
bends ahead and every object (in our path or beside it).

**Map mode decides with Nav2 since 20 Dec 2026** (see "Map mode with Nav2" below); the paragraph here describes the
rule planner, still there as `MAP=true PLANNER=rules ./start_dashboard.sh`.

**Map mode** (`MAP=true PLANNER=rules ./start_dashboard.sh`): RTAB-Map recognises places of `~/maps/loop1.db` in the camera picture
(position status LOCALIZED / WEAK = no match for 10 s, odometry only / JUMP / NOT LOCALIZED). Choose a destination
(A-D in the list, or click any point of a road on the map), press GO, and the page shows "In 38 m turn RIGHT at B,
destination C: 140 m" while the live behaviour (GO / SLOW / STOP) works as before. `navigator.py` plans the way with
`route_graph.py`: the roads are `~/maps/roads.yaml` if it exists, else the waypoint loop A-B-C-D-A; the route goes the
way the vehicle faces (no U-turns) and is planned again when we are more than 5 m off it. A road that is not in the
map (e.g. a short cut) must first be driven while recording into `loop1.db`, or RTAB-Map cannot localize there. The decisions are those of `behaviour_planner.py` and
`safety_gate.py`; `decision_explain.py` only words them. Junction turns are not announced: live mode has no map.

Connects `~/buggy_slam` + `~/maps` (RTAB-Map localization) with the perception in `~/Autonomous`
(YOLO + TwinLiteNet). The original files in those folders are not changed.

```
ZED wrapper ──images/depth──► perception_node (Docker) ──obstacles, nearest person/object──┐
     │ odom                                                                                  │
     ▼                                                                                       ▼
RTAB-Map (loop1.db) ──map→odom──► Nav2 (map: loop1_2d_nav) ──/cmd_vel──► safety_gate ──/cmd_vel_safe──► vehicle driver
                                     ▲                                       │        └─/vehicle/steering_angle_cmd
                              mission.py (waypoints)                    /safety/state
```
With `LANE=assist` or `LANE=follow` the lane detection sits between Nav2 and the safety gate:
```
perception_node ──/lane/guidance──► lane_follower ──/cmd_vel_lane──► safety_gate ──► ...
Nav2 ──/cmd_vel──────────────────────────┘ (assist mode)
```

## Files
| File | Purpose |
|---|---|
| `start_autonomy.sh` | live (or SVO) full stack: host launch + perception container |
| `autonomy.launch.py` | ZED, base_link TF, RTAB-Map localization, map_server, Nav2, safety gate, RViz |
| `sim.launch.py` + `fake_vehicle.py` | same Nav2 + safety gate with a simulated buggy, no camera/vehicle |
| `mission.py` | drives the waypoints; checks every leg with the planner first |
| `safety_gate.py` | stop/slow for people and objects, e-stop, Ackermann steering angle |
| `lane_follower.py` | uses the lane detection for driving: `assist` (Nav2 + lane centring) or `follow` (lane only) |
| `vehicle_bridge.py`, `bridge_core.py` | send `/cmd_vel_safe` and the steering angle to the three STM32 boards, watch them, stop on any fault |
| `board_protocol.py` | the messages of `docs/interface.md` as code |
| `joystick.launch.py`, `joy_drive.py`, `joy_core.py` | drive by hand with a PlayStation controller (hold X to move) |
| `joy_demo.py` | the same joystick code with a pretend vehicle, on a laptop, no ROS |
| `nav2_supervisor.py`, `nav2_core.py` | the dashboard's link to Nav2: destination in, global path and command out, only while localized |
| `behaviour_core.py` | the driving rules for the route: keep left, turns, wait for people, follow or pass vehicles, stop at the end |
| `behaviour_sim.py` | a pretend world to try those rules: the loop round block 49 with people and vehicles, no ROS |
| `behaviour_planner.py` | the ROS node for those rules: position from the map (or `live:=true`: no map), objects from the camera, commands to the safety gate |
| `live_sim.py` | a pretend world for the live road: random roads, a pretend lane detector (paint or kerbs only), same vehicle and people |
| `loc_check.py` | one command on the Jetson: measures lateness, TF age, Z drift, position steps and load, writes `~/loc_report.txt` (section 6c) |
| `route_block49.json` | the first test route as a list of points (the lengths in it are guesses) |
| `fake_boards.py` | three pretend boards and a pretend vehicle, for testing the bridge with no hardware |
| `driver_hud.py` | live test without a vehicle: shows the speed/steering a person should push the cart with |
| `make_nav_map.py` | makes `loop1_2d_nav` + `waypoints_nav.yaml` from the RTAB-Map export (see below) |
| `nav2_params.yaml` | copy of `~/buggy_slam/nav2_params.yaml` with fixes (see below) |

## Map mode with Nav2 (20 Dec 2026)

`MAP=true ./start_dashboard.sh` now starts RTAB-Map localization, the map server, **Nav2** and `nav2_supervisor.py`
in place of the rule planner. Nothing moves: the vehicle bridge is never started.

```
dashboard (destination, GO/STOP) ──► nav2_supervisor ──NavigateToPose──► Nav2: planner_server (Smac Hybrid-A*, global path /plan)
                                          ▲    │                              controller_server (Regulated Pure Pursuit, /cmd_vel)
            RTAB-Map /info (LOCALIZED?) ──┘    └─/cmd_vel_nav2 (only while localized)──► safety_gate ──► /cmd_vel_safe
```

* The **decision** (GO / SLOW / STOP, speed, steering) is Nav2's command after the safety gate. The page has a card
  "Nav2 decides": state, global planner with the path length and age, controller with speed, steering angle, yaw rate
  and look-ahead distance. On the map: blue = Nav2's global path, yellow dot = the controller's look-ahead point.
* None of the driving rules of `behaviour_core.py` are in this loop. What stays between Nav2 and the vehicle:
  the safety gate (people / objects / e-stop / stale camera, unchanged) and one interlock in the supervisor: Nav2's
  command passes only while the map position is trusted (LOCALIZED; WEAK at most 0.5 m/s for 30 s; else zero).
  A path planned on a wrong position is worse than no path.
* Obstacles: Nav2 sees them in its local costmap (ZED point cloud + `/perception/obstacles`) and its controller stops
  before a collision; the global costmap is the static map only, so Nav2 **waits** for an obstacle, it does not plan
  round it. The voxel heights in `nav2_params.yaml` assume the lens 1.10 m above the ground: change them with the mount.
* A far destination is sent as one goal per leg of the road network (corner by corner, `route_graph.py` gives the
  corners, not the path). A goal heading the planner refuses is tried again turned (`nav2_core.via_poses`).
* Nav2's "goal reached" is checked against the real position (`arrive_radius`, 2 m): its tree keeps the last good path
  when a new plan fails, and then reports success at the end of the OLD path (seen in simulation, corner B for goal C).
* Try it with no camera: `ros2 launch sim.launch.py nav2:=true rviz:=false`, then `python3 dashboard.py`
  (the banner says "no result from the camera" there; the Nav2 card and the map are live).
  Tested that way on the Jetson 20 Dec: B -> C -> D driven and arrived, STOP / GO in between. Not yet tested with the
  camera, RTAB-Map and perception running together (load on the Jetson, and LOCALIZED has not been seen on the road).
* Tests: `python3 -m pytest -q tests/test_nav2_core.py tests/test_launch.py tests/test_decision_explain.py`.

### Map mode speed (measured 21 Dec 2026, replay of loop1.svo2, goal set and GO, Nav2 driving)

| Step (each on top of the one before) | perception fps | objects age (ms) | CPU of 6 cores | position |
|---|---|---|---|---|
| Nav2 mode as first released: ZED at its defaults (15 Hz, own loop-closure resets) | 14.3 | 88 | 529 % | LOCALIZED |
| ZED tuned like the behaviour planner (30 Hz, flat, no ZED resets): `start_autonomy.sh` now does this for NAV2=true | 17.8 | 80 | 464 % | LOCALIZED |
| point cloud 2 Hz (`depth.point_cloud_freq`) | 17.8 | 78 | 464 % | LOCALIZED |
| 24-bit colour (`ZED_EXTRA="video.enable_24bit_output:=true"`) | 18.1 | 76 | 472 % | LOCALIZED |
| RTAB-Map images best-effort (`RTAB_QOS=2`) | 18.4 | 73 | 471 % | LOCALIZED |
| lean Nav2 (`nav2_lean.launch.py`: no waypoint follower / behaviour / smoother server) + `DASHBOARD_FPS=5` | 18.8 | 76 | 456 % | LOCALIZED |
| *half-size pictures* (`ZED_HALF=true`) instead of the last four | 20.9 | 56 | 436 % | **2 of 10 samples**, 24 rejected loop closures |

* **Half-size pictures do not work with the current `loop1.db`**: it was built from 1280x720, and the match at half size fails. Record the
  next map with `ZED_HALF=true` (same setting for mapping and localizing) and the half-size numbers apply.
* Without half size the ZED sends about 19 of 30 picture pairs per second to perception while the CPU is not full: the limit is moving the
  3.7 MB pictures, not the networks (YOLO 22 ms, lane network 12 ms, about 36 / 31 ms per stage: they allow about 27 fps).
* One run of about 60 s per row, so differences of 0.5 fps are noise. Replay throughput, not live camera latency.
* Not tried yet: `RTAB_3DOF`, `Rtabmap/DetectionRate`, fewer features, `lane_every=3`, a smaller YOLO input, ZED depth mode below NEURAL.

## Map mode with the rule planner: localized or by hand (18 Dec 2026)

`MAP=true ./start_dashboard.sh`, then open the page. The page always shows one advice line with a speed
("Slow down: person 4.0 m ahead. Steer slight left. | 0.6 m/s"), and where it comes from:

| Position | What drives the advice | Page says |
|---|---|---|
| **LOCALIZED** (a place of `loop1.db` recognised in the last 10 s) | planner + safety gate on the map route; "in 38 m turn RIGHT at B" is added | source `planner` |
| **WEAK** (no match for 10 s, odometry only) | the same, at most 0.5 m/s, for at most 30 s since the last match, then stop | source `planner` |
| **NOT LOCALIZED / JUMP / no navigator** (you are not on the recorded road) | the planner stands still (`STOP_NOT_LOCALIZED`, route state untouched); the advice comes from perception alone: lane steering, distance rules of the gate | source `perception only`, with the reason |

The speed in the advice is what the gate would let the vehicle drive: with the planner its output, without it
`1.0 m/s` scaled by the same distance rules (`stopping.py`). Driving by hand, push at that speed.
`/info` (RTAB-Map's match message) is what the status listens to; before 18 Dec it listened to `/rtabmap/info`, which nobody
publishes here, so it could never say LOCALIZED. **Not yet seen LOCALIZED on the road: check that on the first drive.**

**Stop distance grows with speed** (`navigation/stopping.py`, used by the gate and by the advice):
`stop distance = v * delay + v^2 / (2 * decel) + margin` with delay 0.8 s, decel 1.2 m/s^2, margin 1.0 m (`stop_delay`,
`stop_decel`, `stop_margin`, `stop_vru_extra` 3 m more for people, `dynamic_stop:=false` for the old fixed distances).
The old 3 m (objects) and 6 m (people) stay as the minimum, so nothing is less careful at 1 m/s; at 2 m/s the object stop
is 4.3 m and the person stop 7.3 m. **Delay and decel are guesses until the brake is measured on the vehicle.**

## 1. Simulation (no camera, no vehicle)
```bash
source /opt/ros/humble/setup.bash
ros2 launch ~/Autonomous/navigation/sim.launch.py            # RViz opens, buggy at A
python3 ~/Autonomous/navigation/mission.py                    # second terminal: A->B->C->D->A
ros2 topic pub -r 5 /perception/nearest_vru std_msgs/Float32 "data: 4.0"   # fake person: buggy stops
```
Tested on the Jetson: full loop completes (A->B 87 m in 92 s), stops for a fake person at 4 m and
resumes 2 s after the person is gone.

## 2. Live test without a vehicle ("human as the motor")
Mount the ZED on a trolley/cart/cycle about 1.1 m high, facing forward. Then:
```bash
~/Autonomous/navigation/start_autonomy.sh                    # terminal 1 (camera + everything)
python3 ~/Autonomous/navigation/driver_hud.py                 # terminal 2: what to do
python3 ~/Autonomous/navigation/mission.py --route B          # terminal 3
```
Push the cart at the speed and steering the HUD shows. What you are checking:
* **Localization**: `ros2 run tf2_ros tf2_echo map base_link` prints, and in RViz the footprint
  follows the road on the map where you really are.
* **Perception**: HUD shows `perception OK`; walking in front gives `person 4.2 m` and `STOP_VRU`.
* **Planning**: green path on the road in RViz; the HUD steering matches the turns of the road.
* **Safety**: `ros2 topic pub --once /safety/estop std_msgs/Bool "data: true"` -> HUD shows `STOP`.

Nav2 aborts if the buggy does not move 0.5 m in 15 s, so keep pushing while it says GO.
A dry run on a recording also works: `./start_autonomy.sh svo ~/svo/loop1.svo2` (the camera path
is fixed by the recording, so only localization/perception/planning are checked).

## 3. Driving by the lane detection
`scripts/perception_node.py` turns the TwinLiteNet masks into a lane centre line and a steering angle
(`scripts/lane_utils.py`) and publishes them on `/lane/guidance` and `/lane/center_path` (yellow line in
`/perception/image`). `lane_follower.py` uses them:

| | `LANE=assist ./start_autonomy.sh` | `LANE=follow ./start_autonomy.sh` |
|---|---|---|
| Route and speed | Nav2 + `mission.py`, as before | none: follows the road at `speed` (0.8 m/s) |
| Steering | Nav2, nudged towards the lane centre by at most 5° | lane only (pure pursuit, 5 m lookahead) |
| Junctions / sharp turns | Nav2 alone (`NAV_TURN`) | not handled: it follows whatever road it sees |
| Lane not seen | Nav2 alone (`NAV_ONLY`) | stops (`LANE_LOST`) |
| Something in the lane within 6 m | Nav2 alone (`NAV_ONLY`), safety gate stops | stops (`LANE_BLOCKED`) |
| Starts moving | with the mission | only after `ros2 topic pub --once /lane/go std_msgs/Bool "data: true"` |

State: `ros2 topic echo /lane/follower_state`. The safety gate is still the last stage in both modes.

Settings (parameters of `perception_node.py`; the first two are the only ones that depend on the mounting):
* `cam_height` (1.10 m) and `cam_pitch_deg` (0, + = looking down): `CAM_HEIGHT=1.05 CAM_PITCH_DEG=4 ./start_autonomy.sh`.
  Check: on a road you know, the 6th number of `ros2 topic echo /lane/guidance` is the measured lane / road width in metres.
* `lane_target_position` (0.5 = middle of the lane) and `lane_keep_left` (1.75 m): the vehicle stays at most
  1.75 m from the left road edge, so on a two-way road it keeps to the left half even when the centre line is
  not detected. `lane_keep_left:=0.0` turns this off (middle of the drivable area).
* `lane_lookahead` (5.0 m): shorter follows curves more exactly, longer steers more calmly.

Object tracking (`scripts/tracker3d.py`, used by `perception_node.py`): a detection only counts after it was seen in
3 pictures in a row (2 for person/animal; at once if closer than 3 m from the camera with confidence >= 0.45).
The class name is a vote over the pictures (no car/truck/car flicker), distance and sides are smoothed, a missed
picture is bridged for 0.5 s, and each confirmed object gets an `id` and a speed `vx`, `vy` (m/s, RELATIVE to the
vehicle, vx < 0 = coming closer; shown only after 1 s of pictures, so no start-up spikes). When the camera odometry
(`odom_topic`, default `/zed/zed_node/odom`) is running, each object also gets `gvx` (speed over the ground) and
`moving` (true/false: faster than 0.6 m/s over the ground), and the picture shows `MOVING` / `still`. A box whose bottom edge is above the horizon (sky, lamp flare) is ignored.
`/perception/objects` lists confirmed objects only (extra fields `id, vx, vy, seen`, and `gvx, moving` when the own speed is known). Picture colours: cyan =
confirmed `cls#id | dist | v`, grey `cls?` = not yet confirmed, red `sky: ignored`. With `track:=false` every box is cyan `cls | dist` (no `#id`).
Size rule (`size_rule`, true): the real size of each box (pixels x distance / focal length) is checked. A class that cannot
be on a campus road (train, airplane, boat, ...) becomes `object` (unknown obstacle), and anything bigger than its class
allows (a car wider than 6.5 m, ...) becomes `structure` (building, wall): orange label, counts as an obstacle in the
corridor but gets no speed. People, animals, bicycles, motorcycles, traffic lights and signs are never relabelled.
Lane debug recorder: `mkdir -p ~/Autonomous/lane_dump`, then `PERC_EXTRA="-p lane_dump_dir:=/data/lane_dump" ./start_autonomy.sh ...`
saves up to 80 frames (`lane_dump_max`, one per second at most) where the lane is not found, below 0.3 confidence or BLOCKED:
picture, road and lane masks, half-size depth, camera numbers, in `~/Autonomous/lane_dump`. The picture text shows
`LOW CONFIDENCE ... not used` and no yellow line below 0.25 (the planner's limit).
Parameters: `track` (true), `sky_rule` (true), `track_close_m` (3.0), `track_confirm_hits` (3),
`track_confirm_hits_living` (2), `track_max_coast` (0.5). `track:=false` gives the old behaviour for comparison: `PERC_EXTRA="-p track:=false -p sky_rule:=false" ./start_autonomy.sh ...`.

People and objects on the road: the lane is measured from the road edges (kerbs), not from whatever stands
on the road. An edge that jumps inwards from one row to the next is treated as an obstacle and the road edge
is carried on behind it. If an obstacle is closer than 0.4 m to where the vehicle's side would pass, the lane
is reported blocked from there (8th number of `/lane/guidance`, red bar in `/perception/image`). The lane code
never swerves round an obstacle: once it is beside the vehicle the camera cannot see it any more. Going
round things is Nav2's job.

What it does on different roads: two painted lines -> middle between them; a dashed line with gaps or a line
on one side only -> one lane width from the line next to the vehicle; no paint -> 1.75 m from the left edge
(middle of the road if it is narrower than 3.5 m). The ground is assumed flat.

Test it with no camera and no vehicle (laptop is enough):
```bash
python3 ~/Autonomous/tests/test_lane.py --plot          # simulated road, closed loop, ~1 min
python3 ~/Autonomous/scripts/lane_offline.py my_road_video.mp4 --hfov 68 --height 1.2    # any phone video
```

## 4. Vehicle bridge (commands to the STM32 boards)
`vehicle_bridge.py` is the last software stage: safety gate -> bridge -> steering, throttle and brake boards over
USB serial. The messages are in `docs/interface.md`.

```bash
BRIDGE=true ./start_autonomy.sh                   # with the rest of the stack
python3 vehicle_bridge.py                         # alone (boards on /dev/ttyACM*; needs: sudo apt install python3-serial)
ros2 topic echo /vehicle/state                    # READY / DRIVING / STOPPING / LOCKED / MANUAL / WAITING and why
ros2 topic pub --once /vehicle/rearm std_msgs/Bool "data: true"      # after LOCKED, when a person has looked
```

What it does, in order of importance:
* no command for 0.5 s, or a stop from the safety gate: speed 0 and full brake;
* a board silent for 0.3 s, not active or reporting a fault: stop with the boards that still answer
  (throttle off, full brake, steering held);
* the throttle only starts when the brake is measured released; throttle and brake are never on together;
* after a timeout, a restart or a lost cable it re-arms the boards by itself, only at standstill, at most 3
  times. After any other fault (sensor, steering or brake not following, limit switch, motor driver, relays,
  emergency stop) it goes to `LOCKED` and waits for `/vehicle/rearm` or the switch going to Manual and back;
* with the Manual / Off / Auto switch not on Auto it only watches (`MANUAL`).

Try it with no boards (Linux):
```bash
python3 fake_boards.py                            # terminal 1: prints three /dev/pts/N names
python3 vehicle_bridge.py --ros-args -p ports:="[/dev/pts/3, /dev/pts/4, /dev/pts/5]"      # terminal 2
ros2 topic pub -r 20 /cmd_vel_safe geometry_msgs/Twist "{linear: {x: 0.5}}"                # terminal 3
```
Tests, on any computer: `python3 ~/Autonomous/tests/test_bridge.py`.

## 5. Driving by hand with a PlayStation controller
```
joy_node ──/joy──► joy_drive ──/cmd_vel_joy──► safety_gate ──/cmd_vel_safe──► vehicle_bridge ──► boards
                       └──/safety/estop──────────┘
```
| Control | What it does |
|---|---|
| hold **X** | the vehicle may move only while X is held |
| left stick up / down | speed, up to `max_speed` (1.0 m/s). Down = reverse, only with `allow_reverse:=true`, max 0.5 m/s |
| left stick left / right | steering, up to 33° |
| **O** | stop with full brake and stay stopped |
| Square or Triangle | ready again after O (with X released) |

```bash
sudo apt install ros-humble-joy python3-serial
ros2 launch joystick.launch.py                    # joystick -> safety gate -> vehicle bridge -> boards
ros2 launch joystick.launch.py direct:=true       # bench: joystick -> vehicle bridge, no safety gate
ros2 launch joystick.launch.py bridge:=false      # no boards (for example with sim.launch.py's fake vehicle)
ros2 topic echo /joy_drive/state                  # what the joystick code sees and why it is not moving
```
* X must be released once before it counts, and driving starts only with the stick in the middle.
* Letting go of X gives speed 0 at once. No joystick message for 0.5 s does the same.
* Through the safety gate the wheel only turns while the vehicle moves. To turn it at standstill use `direct:=true`.
* The safety gate still stops for people and objects **if the perception node is running**. Without it
  (the default here, `require_perception:=false`) only the person with the controller is watching.
  In reverse nothing watches behind the vehicle.
* Do not run it together with `start_autonomy.sh`: both start a safety gate and a vehicle bridge.

Before the first drive, with the drive wheels off the ground, check on `/joy_drive/state` that X shows as
button 0, O as button 1, stick up as "forward" and stick left as "left". If a direction is the wrong way
round set `speed_sign:=-1.0` or `steer_sign:=-1.0`; other button numbers: `enable_button`, `stop_button`.
To steer with the right stick use `ros2 launch joystick.launch.py axis_steer:=3` (joy_node; 2 with
game_controller_node or pygame). A stick that does not read "middle" when let go cannot start the drive.
Use the USB cable for the first tests: over Bluetooth, a controller that goes out of range can keep sending
its last stick position until Linux notices the lost connection.

On a laptop with no ROS: `pip install pygame`, then `python navigation/joy_demo.py` (pretend vehicle) or
`python navigation/joy_demo.py --show` (only the button and axis numbers). Tests: `python3 tests/test_joy.py`.

## 6. Driving rules for the route (behaviour planner)
`behaviour_core.py` decides how to drive the first test route, the loop round block 49 (start on the west
road, three right turns, end on the south road). `behaviour_planner.py` runs it under ROS, in place of
Nav2 + `mission.py`:
```
RTAB-Map + ZED (TF map -> base_link) ─┐
perception_node ──/perception/objects─┼─► behaviour_planner ──/cmd_vel_behaviour──► safety_gate ──► vehicle_bridge
                    /behaviour/go ────┘            └──/behaviour/state, /behaviour/path
```
```bash
BEHAVIOUR=true ROUTE_WAYPOINTS=~/maps/waypoints_nav.yaml ROUTE=A,B,C,D ./start_autonomy.sh
ros2 topic pub --once /behaviour/go std_msgs/Bool "data: true"       # start;  "data: false" = stop
ros2 topic echo /behaviour/state                                     # also shown by driver_hud.py
ros2 launch sim.launch.py behaviour:=true route:=A,B,C,D             # no camera, no vehicle: watch it in RViz
```
* `ROUTE_LINE=left_lane` (the default for a waypoint file): the vehicle drives exactly on the line through
  the waypoints. `ROUTE_LINE=road_middle`: the waypoints are the middle of the road and the vehicle keeps
  1.75 m from the left kerb. **Say which one is true for your map before the first drive.**
* Without `ROUTE_WAYPOINTS` it uses `route_block49.json`, whose lengths are guesses: for the laptop only.
* Passing a standing vehicle is off unless `PASSING=true` is given (see the limit below).
* Other numbers, for example `cruise_speed`, are parameters of `behaviour_planner.py`.

| Situation | What it does |
|---|---|
| Normal | left lane, 1.75 m from the left road edge, 1.0 m/s |
| Turn | slows to 0.6 m/s before it and stays in the left lane of the new road |
| Person or animal in the way, or walking towards it | stops 7 m before, waits until the way has been clear for 2 s. Never drives round a person |
| Person beside the path | passes at 0.6 m/s |
| Vehicle ahead, moving | follows with a gap (6 m + 2 s of our speed), never passes |
| Vehicle ahead, standing for 8 s | passes on the right only if the road is straight for 20 m beyond it, there are 2.0 m free between it and the right kerb, and the right side has been seen empty for 3 s. Otherwise waits |
| While passing | 0.6 m/s; stops for anything in the way; comes back to the left 2 m after the vehicle |
| End of the route | stops and stays |
| No position, no camera result, or 1.2 m off the planned line | stops; after "off the route" it needs a new start |

```bash
python3 behaviour_sim.py                          # list of scenarios
python3 behaviour_sim.py parked_car               # run one and print what happened
python3 behaviour_sim.py all --plot               # all, with a picture in tests/out/behaviour.png
python3 ../tests/test_behaviour.py                # one test per rule, about a minute
```
The road lengths in `route_block49.json` are guesses from a photo of the campus model.

Passing has a limit that software cannot remove with the present camera: it measures distance only to
15 m, and a pass takes 30 m of road, so a vehicle coming the other way can appear after the pass has
started. The planner then stops and waits (it cannot reverse). Set `allow_passing` to false to make it
always wait behind a standing vehicle.

## 6b. Live road: no map, no route (behaviour planner, `live:=true`)
The same driving rules, but the road comes from the camera instead of a route file. Every 0.1 s `perception_node.py`
publishes the lane it sees on `/lane/estimate` (confidence, a parabola for the lane middle, how far it is trusted,
the learned road width). `LiveRoad` (in `behaviour_core.py`) turns it into a short road ahead (about 12 m), in the frame
of the camera odometry (`odom`), so there is no map position and no route length. The line it drives on is whatever the
lane model chooses: 1.75 m from the left kerb, or the middle of a narrow road; painted lines are used where there are
some, the kerb edge where there are none.

    LIVE=true BEHAVIOUR=true ./navigation/start_autonomy.sh            # ROUTE_* are ignored
    ros2 topic pub --once /behaviour/go std_msgs/Bool "data: true"

What it does: keeps the lane, slows for bends, waits for people, follows vehicles, waits for a standing vehicle
(passing needs 20 m of straight road beyond it, more than the camera shows, so it is not done), and stops when
no lane has been seen for 1 s (`STOP_NO_ROAD`), when it is more than 2 m from the lane middle (`STOP_OFF_LANE`) or
where the visible road ends. Both stops end by themselves when the lane is back; they are not latched faults.
What it does NOT do yet: choose a way at a junction, and corners tighter than about 15 m radius (the parabola
cannot follow them). Test it without hardware: `python3 navigation/live_sim.py --plot`, `python3 tests/test_live_road.py`.

## 6c. Position check and load (localization)

Run while the stack is up (vehicle standing still for the first minute), then send `~/loc_report.txt` back:

    source /opt/ros/humble/setup.bash; source ~/zed_ws/install/setup.bash
    python3 ~/Autonomous/navigation/loc_check.py --seconds 120

It measures how late the ZED data and the TF arrive, the rates, Z drift of base_link, steps of map->odom and the
Jetson load (tegrastats), and says what to change. Options of `start_autonomy.sh` that act on it:

| setting | what it does |
|---|---|
| `BEHAVIOUR=true` | Nav2 and the map server are not started any more (the planner does not use them) |
| `HOST_DDS=udp` (default) | host nodes use UDP only (`fastdds_udp.xml`). The Fast DDS default (shared memory, `HOST_DDS=default`) delivered the ZED pictures in bursts: 8 Hz / 4 Hz, TF up to 3.7 s late. With UDP: 15 Hz, TF <= 0.16 s |
| `ZED_TUNE=light` | ZED at 15 Hz, point cloud 5 Hz (less load) |
| `ZED_TUNE=flat` | light + ZED position kept on a plane (stops Z drift); default when `BEHAVIOUR=true` |
| `RTAB_QOS=2` | RTAB-Map receives pictures best effort (not needed once UDP is used; measured only together with it) |
| `ZED_EXTRA`, `RTAB_EXTRA` | extra ZED / RTAB-Map settings for experiments |
| `RTAB_SYNC=0.05` | RTAB-Map pairs pictures only if they are at most this many seconds apart |
| `RTAB_3DOF=true` | RTAB-Map registers in 2D only |
| `CAM_X`, `CAM_HEIGHT` | camera position, one place for base_link, planner and perception |

Camera results carry the picture time (`stamp` in `/perception/objects`). The planner moves each object closer by
speed x age, and treats results older than `max_picture_age` (0.6 s) as "no camera".

## 7. Real vehicle (later)
The motor/steering driver subscribes to `/cmd_vel_safe` (`linear.x` m/s) and
`/vehicle/steering_angle_cmd` (rad, + = left, max ±33°). On no message for 0.5 s it must brake.
Start at `desired_linear_vel: 0.5` in `nav2_params.yaml`, with a hardware kill switch.

## Problems found and fixed while testing
* `loop1_2d.yaml` has `free_thresh: 0.25`, so map_server turned every **unknown** cell into **free**
  (the planner could drive across unmapped ground). `loop1_2d_nav.yaml` uses 0.1.
* The 2D export has ~1250 small occupied specks inside the road; the road was impassable for the
  buggy. `make_nav_map.py` removes blobs < 0.5 m² (real obstacles are still seen live by the camera),
  fills small unknown holes and uses a 0.1 m grid. Re-run it after making a new map:
  `python3 make_nav_map.py ~/maps/<new>_2d.yaml`
* Waypoints were on unknown cells; `waypoints_nav.yaml` moves them (max 1.8 m) onto free road.
* `nav2_params.yaml`: `z_voxels` 20 > Nav2 max 16; bt_navigator needed a `spin` recovery that a car
  cannot do (custom trees `navigate_*_no_recovery.xml`, a failed replan keeps the last path);
  controller odom topic; `analytic_expansion_max_length` 3 -> 10 m.
* ZED wrapper and RTAB-Map both published `map -> odom`; the wrapper's is now off.

## Passing and crossing the middle line (local path planner)

`BehaviourPlanner` passes only a standing vehicle (not a person or animal), and shifts sideways only as far as needed:
the right side of the vehicle + `pass_clearance` + half our width.

- **Inside our own lane** (our right side stays on our side of the middle line, `cross_tolerance` 0.1 m): the other lane is
  not looked at; we slow to `pass_speed` and go.
- **Crossing the middle line**: the other lane must be empty for `pass_room_after` beyond the vehicle, nothing may be coming
  (`v_s < -moving_speed`), no person near. While still moving out (our front is behind the vehicle) a new vehicle or person
  seen in the strip within `abort_range` (15 m) makes the planner go back to our lane (`pass aborted ...` in the events),
  wait, and try again. Once we are beside the vehicle it cannot go back and stops (`PASS_WAIT`) as before.
- **Rear**: `update(..., rear_clear=None)`. None = nobody checks behind (today, no rear sensor): crossing is still done when the
  front is clear. False = something is coming from behind: no crossing. `require_rear_clear=True` refuses unless it is True.
  A future rear sensor only has to pass True/False into `plan.update`.
- The camera sees ~15 m, so many crossing passes will be refused and the vehicle waits; this is intended.

Simulation: `python navigation/behaviour_sim.py narrow_stands_inside_lane | rear_vehicle_coming | rear_unknown_crosses | oncoming_appears_early`.

## Lane network: fine-tuned TwinLiteNet+ Small (15 Dec)

`perception_node` loads ONE lane network: `lane_model:=kct` (default, `twinlitenetplus_kct_fp16.engine`, built from
`models/onnx/twinlitenetplus_small_kct_640x384.onnx` by `docker/prepare_engines.py` on the first container start, then cached
in the `engines` volume) or `lane_model:=old` (the original `twinlitenet_fp16.engine`). Input 640x384: picture resized to
640x360, 12 rows of 114 top and bottom, RGB / 255; the 12 padding rows are cut off again, so the rest of the code sees the same
360x640 probabilities as before. Mask thresholds: `road_thresh` 0.50, `lane_thresh` 0.50 (0.45 for `old`). Details and the
test numbers of the model: `models/onnx/TWINLITENETPLUS_KCT_DEPLOYMENT.md`. Use `PERC_EXTRA="-p lane_model:=old"` to go back.
`scripts/lane_offline.py` uses the new model by default (`--model models/onnx/twinlitenet.onnx` for the old one).

## Depth guard: unknown obstacles (15 Dec, shadow mode)

`scripts/depth_guard.py` (no ROS, no network, numpy only, about 1 ms per picture on a laptop CPU, depth shrunk to about
160 x 90): fits the road plane from the depth (so a wrong camera tilt or a slope does not matter), then looks for solid
things 0.20 to 2.0 m above it in the strip the vehicle is about to drive (half width 0.9 m, bent along the lane curvature,
0.8 to 10 m ahead). An obstacle = at least 6 points covering about 0.04 m2 (20 x 20 cm) within a 0.3 m depth slab, seen in 2
of the last 3 pictures. It does not know WHAT it is; people and animals remain YOLO's job.

`perception_node` publishes (shadow mode, nothing reacts to them yet):
- `/safety/depth_obstacle` Float32: metres from the camera to the nearest obstacle, 99 = none seen
- `/safety/depth_quality` Float32: 0 = BLIND (lens covered, no depth, glare) .. 1 = full depth and road found. Low quality means
  "no obstacle" does NOT mean "free".
- picture: magenta dots = the obstacle points; `DEPTH 6.1m UNKNOWN` (YOLO has nothing at that distance) or `(known)`;
  `DEPTH BLIND` in orange when quality < 0.5. The FPS log line shows the guard's time in ms.
- parameters: `depth_guard` (true), `dg_min_h` 0.20, `dg_max_h` 2.0, `dg_max_range` 10, `dg_corridor` 0.9, `dg_min_area` 0.04.
  `-p depth_guard:=false` switches it off.

## Shadows, footpaths and false BLOCKED (15 Dec, second test on the campus video)

Seen on the Jetson with the replay: the yellow lane line went onto the footpath in shadows, and a red BLOCKED bar
(3 to 7 m) showed on an empty road, then the line was cut off (`LOW CONFIDENCE`, `NOT FOUND`).

**Causes**
1. The lane network works on colours. A shadow or a paved footpath in similar colours is painted "drivable". The
   left road edge then sits on the footpath and the keep-left rule (1.75 m from that edge) puts the line there.
2. BLOCKED was decided from the mask alone: a road edge that jumps inwards = "something stands there". A shadow edge
   does that too. And the old code ended the lane at that row, so a false claim left 2 or 3 rows: no lane.

**Fixes** (all on by default, all can be switched off with a ROS parameter)
- `scripts/road_filter.py` (`road_filter:=true`): a road plane is fitted to the depth under the road mask; mask pixels
  that stand more than 9 cm above it (footpath, kerb, shadowed verge; `road_raised_h`) are cut out before the lane is
  measured. White in the picture = cut out. No plane found, no depth, or more than 40 % of the road would be cut =
  the mask is left alone.
- One painted line (the dashed centre line): the far road edge counts at most 1.2 lane widths from it
  (`lane_line_anchor`); beyond that it is not used and the target is half a lane from the painted line.
- BLOCKED only counts when the depth guard or a confirmed object sees something at about that distance
  (`confirm_blocked:=true`, tolerance `blocked_tol_m` 2 m + 15 %). Otherwise the claim is dropped: thin grey bar
  and the text `(mask edge at N m ignored: no obstacle seen)`. Depth blind (quality < 0.5) = claim kept
  (`BLOCKED ... (depth blind)`), it cannot be checked. An obstacle nearer than the claim moves BLOCKED nearer.
- The lane is measured past a claimed block (`continue_past_blocked`), so a false claim cannot cut it short; when a
  block is real the line ends there.

**Tests**: `tests/test_lane_shadow.py` and `test_perception_node_blocked_needs_a_real_obstacle` in `tests/test_lane.py`.
Not tested: the 40 % safety limit of the road filter, and the real ZED depth noise at 7 to 9 m (a kerb is 10 to 15 cm).

## Prediction and collision risk (15 Dec, item 4 and 5)

Before: the planner and the safety gate looked at where an object IS (distance, in the corridor or not). A person
walking towards the road was only noticed when already within 1.5 m of the path, and the gate used distance only.

**Stable ids** (`scripts/tracker3d.py`): a confirmed object that is lost (hidden behind a pole, missed detections)
keeps its id for `reid_time` 2 s. A new detection that fits the place it should have reached (last speed, error
allowed grows with the time lost, at most 4 m, a person is never matched with a thing) gets the old id and history,
so the speed is not restarted.

**Prediction and risk** (`scripts/risk_core.py`, no ROS, used in two places):
1. every object moves on at its measured speed (below 0.3 m/s = standing); the unknown grows with time (walking
   person 0.5 m/s, standing 0.3, unknown speed 1.0, things 0.15), with a cap, so a person 2 m beside the path is not a threat;
2. we drive on at speed v along our path (strip 0.9 m each side, body 2.9 m long);
3. the first moment body and object boxes overlap = time to collision (`ttc`), over the next 6 s;
4. the speed limit = the highest speed (up to cruise) at which we either do not meet it, or meet it later than we need
   to stop (reaction 0.5 s + v / 0.8 m/s2 + 1 s margin). Level: clear / caution (path may cross, enough time) / slow
   (limit below cruise) / stop (limit < 0.2 m/s).

**Where it acts**
- `behaviour_core.py` (`use_risk`, default on): in road coordinates with the ground speeds of the planner's own tracks,
  as one more entry in the list of speed limits (kind `risk`, state SLOWING). Not used while passing.
- `perception_node.py` (`risk`, `risk_vmax` 2.0, `risk_decel` 0.8): in vehicle coordinates from the tracker (ground speed `gvx`,
  `vy`, the path bent by the lane curvature); publishes `/perception/risk` (JSON) and `/perception/risk_speed`
  (m/s, 99 = none; a lower limit is taken at once, a higher one is released at 0.5 m/s per s). The picture shows
  `RISK SLOW max 0.8 m/s  person #3 meets us in 2.1 s`.
- `safety_gate.py` (`use_risk`, `risk_timeout` 0.6 s): caps the speed at `risk_speed` (state RISK), below 0.2 m/s it stops
  (STOP_RISK, no hold time). Never raises the speed; the distance rules stay as they were; a stale message is ignored.

**Test results (simulation)**: person walks in from the footpath, cruise 2 m/s: clearance 5.6 m with prediction against
4.8 m without, the safety gate had to step in for 36 instead of 75 steps. No change for a person standing at the kerb.
At the usual 1 m/s the old rules already stop early, so the gain there is small; it grows with speed.
Tests: `tests/test_risk.py` (12), `test_tracker.py` (+2), `test_behaviour.py` (+2), `test_behaviour_ros.py` (+1 gate), `test_lane.py` (+1 node).

**Limits**: a speed needs about 1 s of tracking, so somebody who starts walking 5 m away is not predicted before that;
people can change direction (the unknown zone is only a guess); camera speeds at 10+ m are noisy; no rear sensor; the
numbers (spreads, 0.8 m/s2 braking, 1 s margin) are first guesses, not measured on the vehicle.

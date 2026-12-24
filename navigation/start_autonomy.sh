#!/usr/bin/env bash
# Full autonomous stack in one command:
#   host   : ZED wrapper + RTAB-Map localization + map_server + Nav2 + safety gate + RViz
#   docker : perception_node.py (YOLO + TwinLiteNet) on the ZED wrapper topics
#
#   ./start_autonomy.sh                          live camera
#   ./start_autonomy.sh svo ~/svo/loop1.svo2     replay a recording (dry run, nothing moves)
#
# Options (environment variables):
#   OFFROAD=true    non-drivable area from TwinLiteNet becomes obstacles for Nav2 (keeps the buggy on the road)
#   RVIZ=false      no RViz window
#   PERCEPTION=false  host stack only (safety gate then reports STOP_NO_PERCEPTION, see README)
#   LANE=assist     lane detection corrects the Nav2 steering towards the lane centre
#   LANE=follow     lane detection alone drives (no route); start with: ros2 topic pub --once /lane/go std_msgs/Bool "data: true"
#   CAM_PITCH_DEG=0 camera tilt for the lane geometry (+ = looking down), CAM_HEIGHT=1.10 lens height in m
#   BRIDGE=true     start vehicle_bridge.py: the commands go to the steering / throttle / brake boards (the vehicle moves!)
#   BEHAVIOUR=true  behaviour_planner.py drives the route by the driving rules (keep left, wait for people, ...), in place
#                   of Nav2 + mission.py. Start with: ros2 topic pub --once /behaviour/go std_msgs/Bool "data: true"
#                   ROUTE_WAYPOINTS=~/maps/waypoints_nav.yaml ROUTE=A,B,C,D   which waypoints, in which order
#                   ROUTE_LINE=left_lane|road_middle   what those points lie on (default left_lane = drive on them)
#                   PASSING=true   it may pass a standing vehicle on the right (default false)
#                   LIVE=true      no map route: the road comes live from the camera's lane estimate (ROUTE_* are ignored)
#   ZED_TUNE=light|flat  ZED at 30 Hz, slower point cloud, and no ZED-own loop closure resets of the odometry; flat = also keeps the ZED position on a
#                   plane (no Z drift). Default none = wrapper settings as before.
#   RTAB_QOS=2      RTAB-Map receives the pictures best-effort (1 = reliable): the ZED never waits for it
#   HOST_DDS=udp|default  host nodes on UDP only (default; fixes late TF and slow pictures) or the Fast DDS default (shared memory)
#   ZED_HALF=true|false  ZED pictures at 640x360 (default true when LOCALIZE=false, else false; see below)
#   ZED_EXTRA="a:=b;c:=d"   RTAB_EXTRA="--Rtabmap/DetectionRate 0.5"   extra settings for experiments (ZED wrapper / RTAB-Map)
#   RTAB_SYNC=0.05  RTAB-Map approx_sync_max_interval (s)      RTAB_3DOF=true  RTAB-Map registers in 2D only
#   CAM_X=1.85      camera distance in front of the rear axle (m); with CAM_HEIGHT it sets base_link for everything
#   MAP_NAME=loop2  use ~/maps/loop2.db, loop2_2d_nav.yaml, loop2_waypoints_nav.yaml (default loop1); the pictures must be the same size
#                   as when that map was made: a map made with ZED_HALF=true is used with ZED_HALF=true
#   DASHBOARD_FPS=5  at most this many pictures per second on the page (default 10; the video encoding is about 30 % of a core)
#   DASHBOARD=true  web page with the picture and the decisions, port 8080 (dashboard.py; DASHBOARD_BIND=0.0.0.0 for a laptop)
#   AUTOSTART=true  the behaviour planner decides at once, without /behaviour/go (never together with BRIDGE=true)
#   NAV=true        navigator.py: destination chosen on the dashboard, route on ~/maps (BEHAVIOUR=true, LIVE=false)
#   NAV2=true       nav2_supervisor.py: destination chosen on the dashboard, Nav2 plans (Smac Hybrid-A*) and steers
#                   (Regulated Pure Pursuit); its command passes only while localized (BEHAVIOUR=false, LANE=off)
#   LOCALIZE=false  no RTAB-Map (only with BEHAVIOUR=true LIVE=true)
#   With BEHAVIOUR=true neither Nav2 nor the map server is started any more (the planner does not use them).
#
# Then, in a second terminal:  python3 ~/Autonomous/navigation/mission.py
set -eo pipefail
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
AUT="$(dirname "$HERE")"

SVO=live
if [ "${1:-}" = "svo" ]; then
    [ -f "${2:-}" ] || { echo "usage: $0 svo /path/to/file.svo2"; exit 1; }
    SVO="$(readlink -f "$2")"
fi
RVIZ="${RVIZ:-true}"; OFFROAD="${OFFROAD:-false}"; PERCEPTION="${PERCEPTION:-true}"; LANE="${LANE:-off}"
CAM_PITCH_DEG="${CAM_PITCH_DEG:-0.0}"; CAM_HEIGHT="${CAM_HEIGHT:-1.10}"; BRIDGE="${BRIDGE:-false}"
BEHAVIOUR="${BEHAVIOUR:-false}"; PASSING="${PASSING:-false}"; LIVE="${LIVE:-false}"
# Nav2 mode tunes the ZED like the behaviour planner does: 30 Hz, no ZED loop-closure resets (RTAB-Map owns map->odom)
ZED_TUNE="${ZED_TUNE:-$([ "${BEHAVIOUR:-false}" = "true" ] || [ "${NAV2:-false}" = "true" ] && echo flat || echo none)}"; RTAB_SYNC="${RTAB_SYNC:-0.05}"; RTAB_3DOF="${RTAB_3DOF:-false}"; RTAB_QOS="${RTAB_QOS:-}"; CAM_X="${CAM_X:-1.85}"
ZED_EXTRA="${ZED_EXTRA:-}"; RTAB_EXTRA="${RTAB_EXTRA:-}"
# ZED_HALF: the ZED publishes 640x360 pictures instead of 1280x720 (0.7 MB instead of 3.7 MB each). Both networks work at
# 640 wide anyway. Measured 18 Dec 2026, live road: 11 -> 15.7 pictures/s, objects out 185 -> 127 ms after the picture was
# taken. On by default only without RTAB-Map (LOCALIZE=false): its map was built from 1280x720 and the match at half size is
# not tested yet (MAP=true ./start_dashboard.sh ZED_HALF=true to try it; check the LOCALIZED status on the page).
ZED_HALF="${ZED_HALF:-$([ "${LOCALIZE:-true}" = "false" ] && echo true || echo false)}"
if [ "$ZED_HALF" = "true" ]; then
    ZED_EXTRA="general.pub_resolution:=CUSTOM;general.pub_downscale_factor:=2.0;video.enable_24bit_output:=true${ZED_EXTRA:+;$ZED_EXTRA}"
fi
DASHBOARD="${DASHBOARD:-false}"; DASHBOARD_BIND="${DASHBOARD_BIND:-127.0.0.1}"
AUTOSTART="${AUTOSTART:-false}"; LOCALIZE="${LOCALIZE:-true}"; NAV="${NAV:-false}"; NAV2="${NAV2:-false}"
if [ "$AUTOSTART" = "true" ] && [ "$BRIDGE" = "true" ]; then
    echo "AUTOSTART=true with BRIDGE=true is refused: the vehicle would drive off by itself"; exit 1
fi
if [ "$PERCEPTION" != "true" ] && [ "$BRIDGE" = "true" ]; then
    echo "PERCEPTION=false with BRIDGE=true is refused: the safety gate would not wait for the camera and the vehicle would drive blind"; exit 1
fi
DEBUG_IMAGES="$RVIZ"
if [ "$DASHBOARD" = "true" ]; then DEBUG_IMAGES=true; fi

source /opt/ros/humble/setup.bash
source "$HOME/zed_ws/install/setup.bash"
# The host nodes (ZED, RTAB-Map, planner, ...) talk over UDP only. With the default Fast DDS mode (shared memory) the
# 3.7 MB pictures arrived in bursts: pictures 8 Hz, depth 4 Hz, TF up to 3.7 s late as soon as RTAB-Map ran. With UDP
# only: 15 Hz, TF at most 0.16 s late (measured 14 Dec 2026). HOST_DDS=default switches back.
if [ "${HOST_DDS:-udp}" = "udp" ]; then
    export FASTRTPS_DEFAULT_PROFILES_FILE="${FASTRTPS_DEFAULT_PROFILES_FILE:-$HERE/fastdds_udp.xml}"
fi
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"

cleanup() {
    echo ">> stopping"
    docker stop -t 3 autonomy_perception >/dev/null 2>&1 || true
    [ -n "${DASH_PID:-}" ] && kill "$DASH_PID" 2>/dev/null || true
    [ -n "${HOST_PID:-}" ] && kill -INT "$HOST_PID" 2>/dev/null && wait "$HOST_PID" 2>/dev/null
    exit 0
}
trap cleanup INT TERM

# MAP_NAME: which map of ~/maps is used (default loop1). NAME.db is the RTAB-Map database, NAME_2d_nav.yaml the Nav2 map and
# NAME_waypoints_nav.yaml the destinations (loop1 keeps its old name waypoints_nav.yaml). make_map.sh makes all three.
MAP_NAME="${MAP_NAME:-loop1}"
MAP_DB="$HOME/maps/$MAP_NAME.db"; MAP_YAML="$HOME/maps/${MAP_NAME}_2d_nav.yaml"
if [ "$MAP_NAME" = "loop1" ]; then MAP_WP="$HOME/maps/waypoints_nav.yaml"; else MAP_WP="$HOME/maps/${MAP_NAME}_waypoints_nav.yaml"; fi
if [ "$LOCALIZE" = "true" ]; then
    for f in "$MAP_DB" "$MAP_YAML" "$MAP_WP"; do
        [ -f "$f" ] || { echo "map '$MAP_NAME': $f is missing (make_map.sh builds a map: see navigation/README.md)"; exit 1; }
    done
fi

ROUTE_ARGS=()                       # only the route options that were given
if [ -n "${ROUTE_WAYPOINTS:-}" ]; then ROUTE_ARGS+=("route_waypoints:=$ROUTE_WAYPOINTS")
elif [ "$MAP_NAME" != "loop1" ]; then ROUTE_ARGS+=("route_waypoints:=$MAP_WP"); fi
if [ -n "${ROUTE:-}" ]; then ROUTE_ARGS+=("route:=$ROUTE"); fi
if [ -n "${ROUTE_LINE:-}" ]; then ROUTE_ARGS+=("route_line:=$ROUTE_LINE"); fi
if [ -n "${ROUTE_FILE:-}" ]; then ROUTE_ARGS+=("route_file:=$ROUTE_FILE"); fi

# empty values are refused by ros2 launch ("malformed launch argument"): pass these only when set
OPT_ARGS=()
[ -n "$RTAB_QOS" ] && OPT_ARGS+=("rtab_qos:=$RTAB_QOS")
[ -n "$ZED_EXTRA" ] && OPT_ARGS+=("zed_extra:=$ZED_EXTRA")
[ -n "$RTAB_EXTRA" ] && OPT_ARGS+=("rtab_extra:=$RTAB_EXTRA")

echo ">> host stack (svo=$SVO rviz=$RVIZ lane=$LANE behaviour=$BEHAVIOUR live=$LIVE nav2=$NAV2)"
ros2 launch "$HERE/autonomy.launch.py" svo_path:="$SVO" rviz:="$RVIZ" \
    require_perception:="$PERCEPTION" lane:="$LANE" bridge:="$BRIDGE" \
    behaviour:="$BEHAVIOUR" passing:="$PASSING" live:="$LIVE" \
    zed_tune:="$ZED_TUNE" rtab_sync:="$RTAB_SYNC" rtab_3dof:="$RTAB_3DOF" cam_x:="$CAM_X" cam_z:="$CAM_HEIGHT" \
    autostart:="$AUTOSTART" localize:="$LOCALIZE" nav:="$NAV" nav2:="$NAV2" db:="$MAP_DB" map:="$MAP_YAML" map_waypoints:="$MAP_WP" \
    "${OPT_ARGS[@]}" "${ROUTE_ARGS[@]}" &
HOST_PID=$!

if [ "$DASHBOARD" = "true" ]; then
    python3 -u "$HERE/dashboard.py" --bind "$DASHBOARD_BIND" --fps "${DASHBOARD_FPS:-10}" --map "$MAP_YAML" &
    DASH_PID=$!
fi

if [ "$PERCEPTION" = "true" ]; then
    case "$(uname -m)" in aarch64) export PLATFORM=jetson ;; *) export PLATFORM=x86 ;; esac
    docker rm -f autonomy_perception >/dev/null 2>&1 || true
    echo ">> waiting for ZED topics before starting perception ..."
    until ros2 topic list 2>/dev/null | grep -q "/zed/zed_node/depth/depth_registered"; do
        kill -0 "$HOST_PID" 2>/dev/null || { echo "host stack exited"; exit 1; }
        sleep 2
    done
    # PERC_EXTRA: extra perception_node settings, e.g. PERC_EXTRA="-p track:=false -p sky_rule:=false" (compare with/without tracking)
PERC_EXTRA="${PERC_EXTRA:-}"
echo ">> perception container (offroad=$OFFROAD)"
    # -T: no terminal for the container. It runs in the background here, and without -T docker stops with
    # "the input device is not a TTY".
    (cd "$AUT" && docker compose run -T --rm --name autonomy_perception -e RVIZ=false \
        -v "$HERE/fastdds_udp.xml:/app/fastdds_udp.xml:ro" \
        -e FASTRTPS_DEFAULT_PROFILES_FILE=/app/fastdds_udp.xml perception \
        python3 -u /app/scripts/perception_node.py --ros-args \
        -p publish_offroad:="$OFFROAD" -p publish_debug_images:="$DEBUG_IMAGES" \
        -p cam_pitch_deg:="$CAM_PITCH_DEG" -p cam_height:="$CAM_HEIGHT" -p cam_x:="$CAM_X" $PERC_EXTRA) &
fi

wait "$HOST_PID"
cleanup

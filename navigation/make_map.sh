#!/usr/bin/env bash
# make_map.sh - build a new map (RTAB-Map database) with the same ZED settings the dashboard localizes with.
#
#   ./make_map.sh loop2                          live camera: drive the road, then press Ctrl-C
#   ./make_map.sh loop2 svo ~/svo/loop2.svo2     from a recording (the recording is full size; ZED_HALF still applies on replay)
#
# Defaults: ZED_HALF=true (640x360 pictures, the size the dashboard will use) and ZED_TUNE=flat. Use the SAME values later:
# a map made at one picture size does not localize at another (measured 21 Dec 2026: half-size on a 1280x720 map: 2 of 10 LOCALIZED).
# Refuses to overwrite ~/maps/NAME.db. Nothing here starts the vehicle bridge, the safety gate or any actuator.
# After Ctrl-C: ./finish_map.sh NAME   (2D map, Nav2 map, waypoints)
set -eo pipefail
NAME="${1:?usage: ./make_map.sh NAME [svo FILE]}"; shift || true
case "$NAME" in *[!A-Za-z0-9_-]*|"") echo "NAME may only have letters, digits, _ and -"; exit 1 ;; esac
SVO="live"; if [ "${1:-}" = "svo" ]; then SVO="${2:?svo needs a file}"; fi
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DB="$HOME/maps/$NAME.db"
mkdir -p "$HOME/maps"
[ -e "$DB" ] && { echo "$DB exists: pick another NAME (an old map is never overwritten)"; exit 1; }
ZED_HALF="${ZED_HALF:-true}"; ZED_TUNE="${ZED_TUNE:-flat}"; ZED_EXTRA="${ZED_EXTRA:-}"; CAM_HEIGHT="${CAM_HEIGHT:-1.10}"; CAM_X="${CAM_X:-1.85}"
if [ "$ZED_HALF" = "true" ]; then
    ZED_EXTRA="general.pub_resolution:=CUSTOM;general.pub_downscale_factor:=2.0;video.enable_24bit_output:=true${ZED_EXTRA:+;$ZED_EXTRA}"
fi
source /opt/ros/humble/setup.bash
source "$HOME/zed_ws/install/setup.bash"
export FASTRTPS_DEFAULT_PROFILES_FILE="${FASTRTPS_DEFAULT_PROFILES_FILE:-$HERE/fastdds_udp.xml}"   # same UDP-only DDS as the dashboard
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
echo ">> mapping $NAME (svo=$SVO half=$ZED_HALF tune=$ZED_TUNE) -> $DB   Ctrl-C when the loop is finished"
echo ">> drive slowly (walking pace or less), keep the same direction, cover the loop 2-3 times, finish where you started"
OPT=(); [ -n "$ZED_EXTRA" ] && OPT+=("zed_extra:=$ZED_EXTRA")
exec ros2 launch "$HERE/autonomy.launch.py" mapping:=true svo_path:="$SVO" db:="$DB" rviz:=false \
    behaviour:=false nav2:=false localize:=true zed_tune:="$ZED_TUNE" cam_x:="$CAM_X" cam_z:="$CAM_HEIGHT" "${OPT[@]}"

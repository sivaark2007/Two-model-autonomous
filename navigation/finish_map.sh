#!/usr/bin/env bash
# finish_map.sh - after make_map.sh: export the 2D map from the database, clean it for Nav2, and pick the waypoints.
#
#   ./finish_map.sh loop2          needs ~/maps/loop2.db; writes loop2_2d.{yaml,pgm}, loop2_2d_nav.{yaml,pgm}
#                                  and, once the waypoints exist, loop2_waypoints_nav.yaml
#
# Step 2 of 3 clicks the destinations A, B, C, D in RViz ("Publish Point" tool) in driving order; run with WAYPOINTS=click.
# Without it the script uses an existing ~/maps/NAME_waypoints.yaml. Nothing is overwritten except the files of NAME.
set -eo pipefail
NAME="${1:?usage: ./finish_map.sh NAME}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
M="$HOME/maps"; DB="$M/$NAME.db"
[ -s "$DB" ] || { echo "$DB not found: run ./make_map.sh $NAME first"; exit 1; }
source /opt/ros/humble/setup.bash
source "$HOME/zed_ws/install/setup.bash"
export FASTRTPS_DEFAULT_PROFILES_FILE="${FASTRTPS_DEFAULT_PROFILES_FILE:-$HERE/fastdds_udp.xml}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"

if [ ! -s "$M/${NAME}_2d.yaml" ]; then
    echo ">> 1/3 exporting the 2D map from $DB"
    # the same way the first map was exported: RTAB-Map in localization mode on the db publishes the saved grid on /map (latched)
    ros2 launch rtabmap_launch rtabmap.launch.py localization:=true database_path:="$DB" rtabmap_viz:=false rviz:=false \
        rgb_topic:=/none depth_topic:=/none camera_info_topic:=/none odom_topic:=/none frame_id:=zed_camera_link \
        visual_odometry:=false approx_sync:=true >/dev/null 2>&1 &
    RT=$!
    sleep 15
    ros2 run nav2_map_server map_saver_cli -f "$M/${NAME}_2d" --ros-args -p map_subscribe_transient_local:=true -p save_map_timeout:=20.0
    kill -INT "$RT" 2>/dev/null || true; sleep 2
else
    echo ">> 1/3 $M/${NAME}_2d.yaml exists: kept"
fi

WP="$M/${NAME}_waypoints.yaml"
if [ "${WAYPOINTS:-}" = "click" ]; then
    echo ">> 2/3 open RViz with the map, use 'Publish Point' and click A, B, C, D in driving order; Ctrl-C when done"
    python3 "$HERE/record_waypoints.py" --out "$WP" || true
fi
[ -s "$WP" ] || { echo "no $WP yet: run again with WAYPOINTS=click, or write it by hand (A/B/C/D with x and y in the map frame)"; exit 1; }
echo ">> 3/3 cleaning the map for Nav2 and snapping the waypoints onto free road"
python3 "$HERE/make_nav_map.py" "$M/${NAME}_2d.yaml" --waypoints "$WP"
echo ">> done. Use it with:  MAP_NAME=$NAME MAP=true ./start_dashboard.sh   (same ZED_HALF as when it was made: default for a half-size map is ZED_HALF=true)"

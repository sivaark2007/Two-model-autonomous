#!/usr/bin/env bash
# Live decision dashboard, WATCH ONLY: camera + perception + driving rules + safety gate + web page.
# The vehicle bridge is never started, so nothing moves.
#
#   ./start_dashboard.sh                          live road: follow the lane the camera sees, page on http://localhost:8080
#   MAP=true ./start_dashboard.sh                 map: find our position on ~/maps, choose a destination on the page,
#                                                 press GO: Nav2 plans the path (Smac Hybrid-A*) and steers along it
#                                                 (Regulated Pure Pursuit); the page shows both and decides from them
#   MAP=true PLANNER=rules ./start_dashboard.sh   map, with the rule planner (behaviour_planner.py) as before 20 Dec
#   ./start_dashboard.sh svo ~/svo/loop1.svo2     the same on a recording
#   DASHBOARD_BIND=0.0.0.0 ./start_dashboard.sh   open the page from a laptop: http://<jetson-ip>:8080 (no password!)
set -eo pipefail
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
export DASHBOARD=true BRIDGE=false
if [ "${MAP:-false}" = "true" ] && [ "${PLANNER:-nav2}" = "rules" ]; then
    export BEHAVIOUR=true LIVE=false NAV=true NAV2=false LOCALIZE=true AUTOSTART=false   # RTAB-Map on loop1.db; GO on the page starts
elif [ "${MAP:-false}" = "true" ]; then
    export BEHAVIOUR=false LIVE=false NAV=false NAV2=true LOCALIZE=true AUTOSTART=false LANE=off   # Nav2 plans and steers
else
    export BEHAVIOUR=true LIVE=true NAV=false NAV2=false LOCALIZE=false AUTOSTART=true    # no map: the lane the camera sees
fi
export RVIZ="${RVIZ:-false}"
exec "$HERE/start_autonomy.sh" "$@"

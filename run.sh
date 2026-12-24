#!/usr/bin/env bash
# One command to run the whole perception stack (perception node + static TF + RViz) in Docker.
#
#   ./run.sh                        live ZED camera
#   ./run.sh svo ~/svo/loop1.svo2   play an SVO recording
#   ./run.sh build                  (re)build the image only
#   ./run.sh shell                  open a bash shell inside the container
#
# Options (environment variables):  RVIZ=false ./run.sh   -> run without RViz
#                                   WINDOW=false ./run.sh -> no picture window (it is also left out by itself
#                                                            when no screen is found)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

case "$(uname -m)" in
    aarch64) export PLATFORM=jetson ;;
    x86_64)  export PLATFORM=x86 ;;
    *) echo "Unsupported CPU architecture: $(uname -m)"; exit 1 ;;
esac

if ! docker info >/dev/null 2>&1; then
    echo "Cannot talk to Docker. Run:  sudo usermod -aG docker \$USER   then log out and back in."
    exit 1
fi

# Reuse the host's ZED calibration / optimized models when the ZED SDK is installed on the host
# (saves the multi-minute NEURAL depth optimisation on first run).
[ -d /usr/local/zed/settings ]  && export ZED_SETTINGS=/usr/local/zed/settings
[ -d /usr/local/zed/resources ] && export ZED_RESOURCES=/usr/local/zed/resources

# Let the container open windows (RViz) on this screen.
export DISPLAY="${DISPLAY:-:0}"
xhost +local: >/dev/null 2>&1 || echo "warning: xhost failed; RViz may not be able to open a window"

export MODE=live SVO_DIR="$PWD/svo" SVO_FILE=""
mkdir -p svo

cmd="${1:-live}"
case "$cmd" in
    live) ;;
    svo)
        [ -n "${2:-}" ] || { echo "usage: ./run.sh svo /path/to/file.svo2"; exit 1; }
        f="$(readlink -f "$2")"
        [ -f "$f" ] || { echo "SVO file not found: $2"; exit 1; }
        export MODE=svo SVO_DIR="$(dirname "$f")" SVO_FILE="$(basename "$f")"
        ;;
    build) exec docker compose build ;;
    node)  exec docker compose run --rm perception python3 -u /app/scripts/perception_node.py ;;
    shell) exec docker compose run --rm perception bash ;;
    *) echo "unknown command '$cmd' (use: live | svo <file> | build | shell)"; exit 1 ;;
esac

echo ">> platform=$PLATFORM mode=$MODE ${SVO_FILE:+file=$SVO_FILE}"
exec docker compose run --rm perception

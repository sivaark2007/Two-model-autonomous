#!/usr/bin/env bash
set -e
source /opt/ros/humble/setup.bash

# Build / pick TensorRT engines that match this GPU (cached in the "engines" volume).
ENGINE_DIR="$(python3 /app/docker/prepare_engines.py | tail -n 1)"
export ENGINE_DIR

# Any explicit command (e.g. `bash`) runs instead of the pipeline.
if [ "$#" -gt 0 ]; then
    exec "$@"
fi

if [ "${MODE:-live}" = "svo" ]; then
    exec ros2 launch /app/docker/perception.launch.py mode:=svo svo_file:="/data/svo/${SVO_FILE}" rviz:="${RVIZ:-true}"
else
    exec ros2 launch /app/docker/perception.launch.py mode:=live rviz:="${RVIZ:-true}"
fi

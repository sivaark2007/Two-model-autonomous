# Running this project on Windows

Not tested on a Windows machine by the author (it was developed on a Jetson Orin Nano). Two levels, from easy to hard.

## A. Tests and simulations only (any Windows PC, no GPU, no camera)

Runs the driving rules, tracker, lane maths, safety gate, bridge with pretend boards, Nav2 supervisor logic. Nothing moves.

```powershell
winget install -e --id Python.Python.3.11      # or python.org; tick "Add to PATH"
git clone https://github.com/sivaark2007/Two-model-autonomous.git
cd Two-model-autonomous
python -m venv .venv
.venv\Scripts\activate
pip install numpy opencv-python pyyaml scipy pytest
python -m pytest -q tests/test_lane.py tests/test_tracker.py tests/test_perception.py tests/test_behaviour.py tests/test_bridge.py tests/test_stopping.py tests/test_risk.py tests/test_depth_guard.py tests/test_route_graph.py tests/test_nav2_core.py tests/test_joy.py
```
If a test says a module is missing, `pip install <that module>`. Tests that need ROS 2 (`test_launch.py`, `test_behaviour_ros.py`) belong to level B.
Lane guidance on any picture or video (CPU): `python scripts/lane_offline.py --help`.

## B. The whole stack (perception + RTAB-Map + Nav2 + dashboard) on a recording

Needs an NVIDIA GPU (RTX 20-series or newer), because the ZED SDK and TensorRT need CUDA. A live ZED camera through Windows/WSL2 is not reliable: use an SVO recording (copy one to `svo/`).

1. Update the NVIDIA driver on **Windows** (570 or newer). Do not install a Linux driver inside WSL.
2. PowerShell as administrator: `wsl --install -d Ubuntu-22.04`, reboot, create the Linux user.
3. Docker: install Docker Desktop with "Use WSL 2 based engine" and turn on Settings > Resources > WSL integration > Ubuntu-22.04.
4. In the Ubuntu terminal check the GPU reaches Docker:
   ```bash
   nvidia-smi
   docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu22.04 nvidia-smi
   ```
5. Get the project **inside the Linux file system** (not /mnt/c, it is very slow):
   ```bash
   cd ~ && git clone https://github.com/sivaark2007/Two-model-autonomous.git Autonomous
   cd Autonomous && mkdir -p svo && cp /mnt/c/Users/<you>/Downloads/loop1.svo2 svo/
   RVIZ=false ./run.sh svo svo/loop1.svo2        # perception only; first run builds the image and the engines (15-40 min)
   ```
6. ROS 2 Humble in WSL (for Nav2, RTAB-Map and the dashboard): follow docs.ros.org Humble "Ubuntu deb packages", then
   `sudo apt install ros-humble-nav2-bringup ros-humble-rtabmap-ros ros-humble-rviz2` and the ZED ROS wrapper as described in README.md.
   Maps (`~/maps/loop1.db` etc.) are NOT in git (650 MB): copy them from the Jetson (`scp -r buggy@<jetson-ip>:~/maps ~/maps`).
7. Dashboard on a recording, then open http://localhost:8080 in the Windows browser:
   ```bash
   cd navigation && MAP=true RVIZ=false ./start_dashboard.sh svo ~/Autonomous/svo/loop1.svo2
   ```
   Without a map: `./start_dashboard.sh svo ...` (no `MAP=true`).

Safety: none of this starts the vehicle bridge. Never connect real boards or actuators from the laptop.

## Not in git (copy by hand if needed)
`*.svo2` recordings, `~/maps/*.db` RTAB-Map maps, TensorRT `*.engine` files (rebuilt per GPU on first run), `maps_zed/*.area`.

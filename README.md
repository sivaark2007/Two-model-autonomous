# Autonomous perception — Docker

One command starts everything that used to need three terminals:

| Before (3 terminals) | Now |
|---|---|
| `python3 scripts/live_integrated_ros_v2.py` | |
| `ros2 run tf2_ros static_transform_publisher ... zed_camera_link -> zed_left_camera_optical_frame` | `./run.sh` |
| `rviz2 -d rviz/perception.rviz` | |

```bash
./run.sh                          # live ZED 2i camera
./run.sh svo ~/svo/loop1.svo2     # play an SVO recording (stops when it ends)
RVIZ=false ./run.sh               # without the RViz window
./run.sh shell                    # bash inside the container (debugging)
./run.sh build                    # rebuild the image (after changing a Dockerfile)
```
Ctrl+C stops everything. The `scripts/` and `rviz/` folders are mounted into the container,
so edits to them apply on the next run without rebuilding.

`run.sh` detects the machine: on a **Jetson** (aarch64) it uses `docker/Dockerfile.jetson`, on a
**laptop/PC** (x86_64) it uses `docker/Dockerfile.x86`. The first run builds the image
(Jetson ≈ 30–40 min, laptop ≈ 15 min); later runs start in seconds.

## Layout
```
run.sh                      single entry point
navigation/                 localization + Nav2 + safety gate + lane follower (see navigation/README.md)
scripts/lane_utils.py       lane masks -> lane centre line -> steering angle (used by perception_node.py)
scripts/tracker3d.py        object tracker: steady ids, smoothed distance, speed, ghosts filtered (no ROS)
scripts/lane_offline.py     try the lane guidance on any picture / video on a laptop (CPU, no ROS)
tests/test_lane.py          simulated-road tests of the lane guidance (no camera, GPU or ROS needed)
tests/test_tracker.py       tests of the object tracker (flicker, ghosts, speed, coasting, corridor)
tests/test_perception.py    tests of the object distance code with pretend depth pictures
tests/test_behaviour.py     tests of the driving rules on a pretend loop round block 49 (no hardware or ROS needed)
tests/test_behaviour_ros.py the same rules as real node files: behaviour planner, safety gate, bridge, pretend boards (also the live road)
tests/test_live_road.py     the live road (no map, no route) on random roads with and without paint
tests/test_launch.py        launch file: no Nav2 in behaviour mode, ZED / RTAB-Map settings, camera position
tests/test_loc_check.py     the localization check script's analysis (lateness, Z drift, jumps, load)
tests/test_bridge.py        tests of the vehicle bridge against pretend STM32 boards (no hardware or ROS needed)
tests/test_joy.py           tests of the joystick drive: joystick node, safety gate and bridge together (no hardware or ROS)
docs/interface.md           the messages between the Jetson and the steering / throttle / brake boards
docker-compose.yml          GPU, camera (USB), display, host networking, volumes
docker/Dockerfile.jetson    JetPack 6.1 (L4T R36.4): CUDA 12.6, TensorRT 10.3, ROS 2 Humble, ZED SDK 5.6
docker/Dockerfile.x86       Ubuntu 22.04: CUDA 12.8, TensorRT 10.9, ROS 2 Humble, ZED SDK 5.6
docker/perception.launch.py perception node + static TF + RViz
docker/prepare_engines.py   picks/builds TensorRT engines for the GPU it runs on
models/*.engine             engines built on this Jetson (used as-is on Jetson)
models/onnx/                source models; engines are rebuilt from these on other GPUs
```

TensorRT `.engine` files only work on the GPU + TensorRT version that built them, so on a laptop
the container builds new FP16 engines from `models/onnx/` on the first run (a few minutes) and
keeps them in the `engines` Docker volume.

---

## Run on another laptop

### What the laptop needs
* **An NVIDIA GPU** (RTX 20-series or newer recommended). The ZED SDK and TensorRT only run on NVIDIA
  GPUs, so a laptop with only Intel/AMD graphics cannot run this.
* **Linux**, preferably Ubuntu 22.04 or 24.04 (any distro with Docker works).
* **NVIDIA driver 570 or newer** (the container uses CUDA 12.8). Check with `nvidia-smi`.
* Internet access for the first build and first camera run (ZED downloads the camera calibration).

### 1. One-time setup on the laptop
```bash
# NVIDIA driver (skip if `nvidia-smi` already shows driver >= 570)
sudo ubuntu-drivers install            # or: sudo apt install nvidia-driver-570
sudo reboot

# Docker
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker $USER

# NVIDIA Container Toolkit (lets Docker use the GPU)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt update && sudo apt install -y nvidia-container-toolkit x11-xserver-utils
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```
Log out and back in (so the `docker` group applies), then check the GPU is visible to Docker:
```bash
docker run --rm --runtime=nvidia --gpus all nvidia/cuda:12.8.1-base-ubuntu22.04 nvidia-smi
```

### 2. Copy this folder to the laptop
Any of these:
```bash
# from the laptop, over the network
scp -r buggy@<jetson-ip>:~/Autonomous ~/Autonomous
# or copy the folder with a USB drive, or push it to a git repository and clone it
```

### 3. Run — the same single command as on the Jetson
```bash
cd ~/Autonomous
./run.sh                               # ZED camera plugged into a USB 3 port
./run.sh svo ~/Downloads/loop1.svo2    # or an SVO recording
```
First run: the image builds, then the TensorRT engines and ZED NEURAL depth model are optimized
for the laptop GPU (several minutes, one time only). After that it starts quickly.

---

## Windows
See [docs/WINDOWS.md](docs/WINDOWS.md): tests and simulations natively, the full stack through WSL2 + Docker.

## Jetson notes
* One-time: `sudo usermod -aG docker $USER`, then log out/in (or reboot).
* The container reuses the host's `/usr/local/zed/settings` and `/usr/local/zed/resources`, so the
  camera calibration and the already-optimized NEURAL depth model are picked up directly.
* Uses `network_mode: host`, so the topics (`/perception/*`, `/localization/*`) are visible to ROS 2
  on the host and on other machines on the same network/`ROS_DOMAIN_ID`.

## Troubleshooting
* **`Cannot talk to Docker`**: add yourself to the `docker` group (see above) and log in again.
* **RViz window doesn't open**: run `xhost +local:` on the host, and check `echo $DISPLAY` is set.
  Running over SSH without a display: `RVIZ=false ./run.sh`.
* **`ZED 2i not detected`**: plug the camera into a USB 3 port, check it with `lsusb | grep 2b03`.
* **`CUDA GPU not visible`**: the NVIDIA container toolkit isn't set up (laptop step 1).
* **Rebuild engines from scratch**: `docker volume rm autonomous_engines`.

# Windows laptop: live mode only

Live mode = no map. The camera sees the lane and the objects, the driving rules decide GO / SLOW / STOP, and the web page shows it.
It needs no maps, no RTAB-Map and no Nav2. The vehicle bridge is never started, so nothing moves.

Not tested on Windows by the author (developed on a Jetson Orin Nano). Needs an NVIDIA GPU (RTX 20-series or newer): the ZED SDK and TensorRT need CUDA.
A live ZED camera through Windows/WSL2 is unreliable: start with an SVO recording, then try the camera.

## One-time setup
1. Windows: update the NVIDIA driver (570 or newer). Do not install a Linux driver inside WSL.
2. Administrator PowerShell: `wsl --install -d Ubuntu-22.04`, restart, create the Linux user.
3. Install Docker Desktop: Settings > General > "Use the WSL 2 based engine", Settings > Resources > WSL integration > Ubuntu-22.04 on.
4. Ubuntu terminal, check the GPU reaches Docker:
   ```bash
   nvidia-smi
   docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu22.04 nvidia-smi
   ```
5. ROS 2 Humble + ZED wrapper in Ubuntu (the dashboard, safety gate and ZED node run on the host side):
   follow docs.ros.org (Humble, Ubuntu deb packages), then the ZED SDK + ROS wrapper steps in README.md (they build `~/zed_ws`), then
   `sudo apt install python3-opencv python3-yaml`.
6. Get the project in the Linux file system (not /mnt/c: very slow) and an SVO recording:
   ```bash
   cd ~ && git clone https://github.com/sivaark2007/Two-model-autonomous.git Autonomous
   mkdir -p ~/svo && cp /mnt/c/Users/<you>/Downloads/loop1.svo2 ~/svo/
   ```

## Start live mode (every time)
```bash
cd ~/Autonomous/navigation
./start_dashboard.sh svo ~/svo/loop1.svo2        # on a recording (start here)
./start_dashboard.sh                             # live ZED camera on USB 3
```
Open **http://localhost:8080** in the Windows browser. The first run builds the Docker image and the TensorRT engines (15-40 min, once).
Stop with Ctrl+C.

Without `MAP=true` it is live mode. Do not use `MAP=true` on the laptop (it needs the maps).

## Live ZED camera in WSL2 (only after the recording works)
In Windows PowerShell (administrator): `winget install usbipd`, then `usbipd list`, find the ZED (VID 2b03) and
`usbipd bind --busid <id>` and `usbipd attach --wsl --busid <id>`. Check in Ubuntu: `lsusb | grep 2b03`. Use a USB 3 port.

## Not in git
`*.svo2` recordings, `~/maps` (not needed in live mode), TensorRT `*.engine` (rebuilt per GPU on first run).

Safety: never connect real boards or actuators from the laptop.

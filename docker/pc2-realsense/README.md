# PC2 RealSense D435i Container (ROS 2 Humble, `linux/arm64`)

Standalone, lightweight ROS 2 Humble container for running the Intel RealSense D435i on Unitree G1 PC2 (`192.168.123.164`) without modifying PC2's Ubuntu 20.04 host OS.

## What Is Included

- Base image: `ros:humble-ros-base` (`linux/arm64`)
- Middleware: `ros-humble-rmw-cyclonedds-cpp` (CycloneDDS 0.10.5, wire-compatible with G1's 0.10.2 and `g1-dev-linux`)
- Camera stack: `ros-humble-realsense2-camera`, `ros-humble-realsense2-description`, `ros-humble-image-transport-plugins`
- Default tabletop-friendly configuration:
  - Camera namespace/name: `/camera/d435` (frame `d435_link`, matching `g1_29dof_with_hand_rev_1_0.urdf`)
  - Color + aligned depth enabled (`848x480x15`)
  - Post-processing filters: `spatial_filter`, `temporal_filter`, and `hole_filling_filter` enabled
  - Depth visual preset: `high_density` (`depth_module.visual_preset: 4`)
  - IR projector laser power: `150` mW (`depth_module.laser_power: 150.0`)
  - Pointcloud, IMU (`gyro`/`accel`), and IR streams disabled

## 1. Build (`linux/arm64`) & Deploy to PC2

`build_and_export.sh` builds the `linux/arm64` image both on `x86_64` Linux (automatically registering QEMU `arm64` binfmt for cross-compilation) and natively on `arm64` hosts (ARM64 Linux or Apple Silicon macOS, skipping QEMU registration).

From the repository root:

```bash
# Direct build + stream over SSH to PC2 (unitree@192.168.123.164, requires network reachability to PC2):
./docker/pc2-realsense/build_and_export.sh --deploy unitree@192.168.123.164
```

Or build and export a `.tar.gz` archive on any Docker host (including macOS or offline Linux):

```bash
./docker/pc2-realsense/build_and_export.sh
```

If copying manually after exporting, transfer `docker-compose.yml`, `cyclonedds_pc2.xml`, `realsense_config.sh`, and `start_realsense.sh` to `~/g1_pc2_realsense/` on PC2 (the script prints the exact `scp` command).

## Quick Start (Single Command)

`start_realsense.sh` stops `video_hub_pc4`, removes any existing `g1_pc2_realsense` container, starts a fresh container, and attaches to `docker logs -f`. It auto-detects whether it is running on PC2 or on your Linux workstation:

```bash
# From your Linux workstation (runs on unitree@192.168.123.164 over ssh -t):
./docker/pc2-realsense/start_realsense.sh

# Or directly on PC2 (after deploying with build_and_export.sh --deploy):
~/g1_pc2_realsense/start_realsense.sh
```

Useful options and overrides:

```bash
# Start in detached mode without following logs:
./docker/pc2-realsense/start_realsense.sh --no-logs

# Target a different SSH user/host:
./docker/pc2-realsense/start_realsense.sh --remote unitree@192.168.123.164

# Override resolution/FPS:
REALSENSE_COLOR_PROFILE=640x480x15 REALSENSE_DEPTH_PROFILE=640x480x15 ./docker/pc2-realsense/start_realsense.sh

# Override depth preset, laser power, hole filling, or manual exposure via CLI flags:
./docker/pc2-realsense/start_realsense.sh \
  --visual-preset medium_density \
  --laser-power 90 \
  --depth-exposure 5000 \
  --color-exposure 120

# Disable hole-filling filter if you want raw unfiltered depth dropouts:
./docker/pc2-realsense/start_realsense.sh --no-hole-filling
```

You can also inspect the resolved `ros2 launch` command and generated parameter YAML without starting a camera using `--dry-run` on the entrypoint:

```bash
./docker/pc2-realsense/entrypoint.sh --dry-run --visual-preset medium_density --laser-power 90
```

The sections below document the depth quality controls and manual step-by-step commands for reference.

## Depth Quality, Presets & Exposure Controls

Both `start_realsense.sh` and the container entrypoint (`entrypoint.sh`) accept environment variables and CLI flags (CLI flags take precedence over environment variables).

### Parameter Reference

| Environment Variable | CLI Flag | Default | Valid Values | ROS 2 Parameter Mapping |
| --- | --- | --- | --- | --- |
| `REALSENSE_HOLE_FILLING_ENABLE` | `--hole-filling <bool>` / `--no-hole-filling` | `true` | `true`/`false` (`1`/`0`) | `hole_filling_filter.enable` (`rs_launch.py` arg) |
| `REALSENSE_HOLE_FILLING_MODE` | `--hole-filling-mode <mode>` | *(driver default)* | `0` (`fill_from_left`), `1` (`farest_from_around`), `2` (`nearest_from_around`) | `hole_filling_filter.holes_fill` (YAML `int`) |
| `REALSENSE_DEPTH_VISUAL_PRESET` | `--visual-preset <preset>` | `high_density` (`4`) | `0` (`custom`), `1` (`default`), `2` (`hand`), `3` (`high_accuracy`), `4` (`high_density`), `5` (`medium_density`), `6` (`remove_ir_pattern`) | `depth_module.visual_preset` (YAML `int`) |
| `REALSENSE_LASER_POWER` | `--laser-power <mW>` | `150` | `0`–`360` in steps of `30` (`0`, `30`, `60`, ..., `360`) | `depth_module.laser_power` (YAML `float`) |
| `REALSENSE_DEPTH_AUTO_EXPOSURE` | `--depth-auto-exposure <bool>` | `true` *(auto `false` if manual exposure/gain set)* | `true`/`false` (`1`/`0`) | `depth_module.enable_auto_exposure` (`rs_launch.py` arg) |
| `REALSENSE_DEPTH_EXPOSURE` | `--depth-exposure <us>` | *(unset)* | `1`–`166000` (microseconds) | `depth_module.exposure` (`rs_launch.py` arg) |
| `REALSENSE_DEPTH_GAIN` | `--depth-gain <val>` | *(unset)* | `16`–`248` | `depth_module.gain` (`rs_launch.py` arg) |
| `REALSENSE_COLOR_AUTO_EXPOSURE` | `--color-auto-exposure <bool>` | `true` *(auto `false` if manual exposure/gain set)* | `true`/`false` (`1`/`0`) | `rgb_camera.enable_auto_exposure` (`rs_launch.py` arg) |
| `REALSENSE_COLOR_EXPOSURE` | `--color-exposure <100us>` | *(unset)* | `1`–`10000` (100 µs units, e.g. `120` = 12 ms) | `rgb_camera.exposure` (YAML `int`) |
| `REALSENSE_COLOR_GAIN` | `--color-gain <val>` | *(unset)* | `0`–`128` | `rgb_camera.gain` (YAML `int`) |

> **Note on auto-exposure:** When `REALSENSE_DEPTH_EXPOSURE` or `REALSENSE_DEPTH_GAIN` is set without `REALSENSE_DEPTH_AUTO_EXPOSURE`, `entrypoint.sh` automatically sets `depth_module.enable_auto_exposure:=false` so firmware does not overwrite the manual value (and does the same for `rgb_camera.*`). Explicitly setting `*_AUTO_EXPOSURE=true` alongside manual exposure/gain fails fast with an error.

### Tabletop & Bright-Surface Tuning Guidance

The container defaults (`high_density` preset + `hole_filling_filter` enabled + `150` mW laser power) prioritize dense depth fill on matte and low-texture tabletop/conveyor items. When bright, white, or glossy items still clip or drop out under overhead lighting:

1. **Reduce IR projector laser power (`60`–`120` mW) to prevent IR saturation:**
   At close tabletop range (0.4–1.0 m), full IR projector power can saturate white or specular surfaces and cause stereo matching dropouts. Lowering `--laser-power 90` (or `60`) preserves dot contrast without clipping; `--laser-power 0` relies purely on ambient texture.
2. **Switch to `medium_density` if `high_density` smears silhouettes:**
   `high_density` (`4`) maximizes fill on flat low-texture surfaces, while `medium_density` (`5`) or `high_accuracy` (`3`) tightens confidence thresholds around object edges if foreground/background bleeding appears.
3. **Lock manual exposure and gain for consistent bright-object capture:**
   Auto-exposure can blow out white items against a dark conveyor belt (or crush the dark belt against white items). Lock manual values (e.g. `--depth-exposure 5000 --depth-gain 16 --color-exposure 120 --color-gain 32`) after inspecting the scene under fixed lab lighting.
4. **Keep `hole_filling_filter` enabled for sparse gaps (or tune `holes_fill`):**
   `hole_filling_filter` closes small stereo occlusion/glare holes before host reconstruction. Set `--hole-filling-mode 2` (`nearest_from_around`) or `1` (`farest_from_around`) depending on whether edge gaps sit on foreground objects or background belt, or `--no-hole-filling` to inspect raw depth dropouts.
5. **Tune live before locking startup overrides:**
   From `g1_dev_linux`, test parameter changes on the running node and then copy the chosen values into `start_realsense.sh`:
   ```bash
   ros2 param set /camera/d435 depth_module.visual_preset 5
   ros2 param set /camera/d435 depth_module.laser_power 90.0
   ros2 param set /camera/d435 hole_filling_filter.enable true
   ros2 param set /camera/d435 depth_module.enable_auto_exposure false
   ros2 param set /camera/d435 depth_module.exposure 5000
   ```

## 2. Stop `video_hub_pc4` on PC2 Before Starting

Unitree's `video_hub_pc4` service (managed by `master_service`) keeps `/dev/video4` (the D435i RGB stream) open and auto-respawns if killed with `pkill`. Stop it cleanly with `mscli` before starting the container (leaving `ota_pipe` and `video_hub_pc4_chest` running):

```bash
sudo /unitree/sbin/mscli stopservice video_hub_pc4
sudo /unitree/sbin/mscli listservice
ps aux | grep videohub_pc4
```

> **Note:** `mscli stopservice` also sets `enable:0` (persistent across reboots). To restore Unitree's stock video stream later:
> ```bash
> sudo /unitree/sbin/mscli startservice video_hub_pc4
> ```

## 3. Start & Verify on PC2

PC2's Ubuntu 20.04 host does not ship with the Docker Compose v2 plugin (`docker compose`), so start the container directly with `docker run`:

```bash
docker run -d \
  --name g1_pc2_realsense \
  --network host \
  --ipc host \
  --privileged \
  -e HOME=/tmp \
  -e ROS_LOG_DIR=/tmp \
  -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
  -e CYCLONEDDS_URI=file:///etc/cyclonedds/cyclonedds_pc2.xml \
  -e REALSENSE_CAMERA_NAME=d435 \
  -e REALSENSE_CAMERA_NAMESPACE=camera \
  -e REALSENSE_COLOR_PROFILE=848x480x15 \
  -e REALSENSE_DEPTH_PROFILE=848x480x15 \
  -e REALSENSE_HOLE_FILLING_ENABLE=true \
  -e REALSENSE_DEPTH_VISUAL_PRESET=high_density \
  -e REALSENSE_LASER_POWER=150 \
  -v /dev/bus/usb:/dev/bus/usb \
  -v "$HOME/g1_pc2_realsense/cyclonedds_pc2.xml:/etc/cyclonedds/cyclonedds_pc2.xml:ro" \
  g1-pc2-realsense:arm64

docker logs -f g1_pc2_realsense
```

To stop and remove the container:

```bash
docker rm -f g1_pc2_realsense
```

From your Linux dev container (`g1_dev_linux`):

```bash
ros2 topic list | grep /camera/d435
ros2 topic hz /camera/d435/color/image_raw
ros2 topic hz /camera/d435/aligned_depth_to_color/image_raw
```

## 4. Switching Resolution / FPS

To switch profiles (for example, `640x480x15` for lighter CPU/network load, or `848x480x15` for higher D435i depth accuracy), remove the running container and re-run with updated `REALSENSE_COLOR_PROFILE` and `REALSENSE_DEPTH_PROFILE` (plus any depth preset/exposure overrides):

```bash
docker rm -f g1_pc2_realsense
docker run -d \
  --name g1_pc2_realsense \
  --network host \
  --ipc host \
  --privileged \
  -e HOME=/tmp \
  -e ROS_LOG_DIR=/tmp \
  -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
  -e CYCLONEDDS_URI=file:///etc/cyclonedds/cyclonedds_pc2.xml \
  -e REALSENSE_CAMERA_NAME=d435 \
  -e REALSENSE_CAMERA_NAMESPACE=camera \
  -e REALSENSE_COLOR_PROFILE=640x480x15 \
  -e REALSENSE_DEPTH_PROFILE=640x480x15 \
  -e REALSENSE_HOLE_FILLING_ENABLE=true \
  -e REALSENSE_DEPTH_VISUAL_PRESET=high_density \
  -e REALSENSE_LASER_POWER=150 \
  -v /dev/bus/usb:/dev/bus/usb \
  -v "$HOME/g1_pc2_realsense/cyclonedds_pc2.xml:/etc/cyclonedds/cyclonedds_pc2.xml:ro" \
  g1-pc2-realsense:arm64
```

*(Note: `docker-compose.yml` is also included in this directory if Docker Compose v2 is installed on PC2.)*

## 5. Clock Synchronisation (Fixing RViz2 TF Cache Drops)

PC2's default `/etc/chrony/chrony.conf` syncs only to G1 PC1 (`192.168.123.161`, Stratum 10), which can lag real UTC by more than 10 seconds. Because `robot_state_publisher` runs on your Linux PC using UTC, RViz2's TF2 `MessageFilter` will drop `d435_color_optical_frame` images with:

```text
Message Filter dropping message: frame 'd435_color_optical_frame' ... for reason 'the timestamp on the message is earlier than all the data in the transform cache'
```

To lock PC2's clock to your Linux PC over Ethernet (and fall back cleanly to PC1 whenever the Linux PC is unplugged):

1. **On your Linux PC (`192.168.123.222`):**
   ```bash
   sudo apt update && sudo apt install -y chrony
   echo "allow 192.168.123.0/24" | sudo tee /etc/chrony/conf.d/g1-subnet.conf
   sudo systemctl restart chrony
   ```
   *(If `ufw` is active on your Linux PC, also allow UDP port 123 on the G1 subnet: `sudo ufw allow from 192.168.123.0/24 to any port 123 proto udp`.)*

2. **On G1 PC2 (`192.168.123.164`):**
   ```bash
   sudo cp /etc/chrony/chrony.conf /etc/chrony/chrony.conf.bak
   sudo sed -i '1i server 192.168.123.222 iburst minpoll 4 maxpoll 6 prefer trust' /etc/chrony/chrony.conf
   sudo systemctl restart chrony
   sleep 5
   sudo chronyc makestep
   chronyc sources -v
   ```
   Confirm `chronyc sources -v` shows `^* 192.168.123.222`. `prefer trust` breaks the two-source tie against PC1 when your workstation is connected, while preserving stock PC1 sync whenever you unplug.

   *(To revert PC2 back to stock: `sudo mv /etc/chrony/chrony.conf.bak /etc/chrony/chrony.conf && sudo systemctl restart chrony`.)*

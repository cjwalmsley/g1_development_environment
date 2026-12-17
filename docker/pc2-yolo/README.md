# PC2 & Workstation YOLO26 Containers (ROS 2 Humble)

Standalone, portable ROS 2 Humble containers for 2D **Item** recognition using Ultralytics **YOLO26** (`g1_perception_nodes`). Designed for GPU-accelerated execution on Unitree G1 PC2 (`192.168.123.164`, Jetson Orin NX, JetPack 5.1.1 / `L4T R35.3.1`, `linux/arm64`) as well as portable workstation execution (`linux/amd64` with `cpu`, NVIDIA `cuda`, or AMD `rocm`).

- **Architecture & Licensing:** Built on Ultralytics YOLO26 (`yolo26s`) under **AGPL-3.0** ([ADR-0001](../../docs/adr/0001-ultralytics-yolo26-agpl.md)) in a standalone container decoupled from `g1_pc2_realsense` and downstream 3D MoveIt 2 localization ([ADR-0002](../../docs/adr/0002-standalone-portable-yolo-container.md)).
- **Domain Vocabulary:** Follows [GLOSSARY.md](../../GLOSSARY.md) (**Item**, **Item Class**, **Detection**).
- **Full Workflow Runbook:** See [docs/item-recognition-yolo26.md](../../docs/item-recognition-yolo26.md) for data collection, offline X-AnyLabeling annotation, dataset validation/splitting, multi-GPU training, and end-to-end verification.

---

## What Is Included

| Image | Dockerfile | Base Image | Platform & Runtime | Default Model Path |
| --- | --- | --- | --- | --- |
| `g1-pc2-yolo:arm64` | [`Dockerfile.jetson`](Dockerfile.jetson) | `dustynv/ros:humble-pytorch-l4t-r35.3.1` *(overridable via `BASE_IMAGE`)* | `linux/arm64`, JetPack 5.1.1 (`L4T R35.3.1`), CUDA/TensorRT FP16 | `/models/best.engine` *(via `active_model.env` or auto-detected, else `/models/best.pt`)* |
| `g1-yolo-workstation:<variant>` | [`Dockerfile.workstation`](Dockerfile.workstation) | `ros:humble-ros-base` *(overridable via `BASE_IMAGE`)* | `linux/amd64`, `TORCH_VARIANT` = `cpu` \| `cuda` (`cu124`) \| `rocm` (`rocm6.4`) | `/models/best.pt` |

Both images package the same `g1_perception_nodes` ROS 2 package, `ultralytics>=8.4.0,<8.5.0`, `rmw_cyclonedds_cpp`, `vision_msgs`, and `/usr/local/bin/yolo-entrypoint.sh`.

- **Jetson specifics (`Dockerfile.jetson`):** Preserves JetPack's preinstalled CUDA PyTorch/torchvision wheels, pins `numpy>=1.23.0,<2`, installs [`jetson_numpy_compat.py`](jetson_numpy_compat.py) via `.pth` (aliasing `np.bool = np.bool_` for JetPack 5.1.1 TensorRT 8.5 compatibility), clears legacy Tegra OpenCV `config-*.py` shims, and installs `/usr/local/bin/yolo-export-engine.sh` for on-PC2 TensorRT FP16 export.
- **Workstation specifics (`Dockerfile.workstation`):** Installs `ros-humble-rosbag2` and `ros-humble-rosbag2-storage-default-plugins` alongside `onnxruntime` (or `onnxruntime-gpu` for `cuda`) so the same image also powers offline ROS 2 bag replay.

---

## 1. Build (`linux/arm64`) & Deploy to PC2

`build_and_export.sh` cross-compiles `g1-pc2-yolo:arm64` on `x86_64` Linux (auto-registering QEMU `arm64` binfmt if `/proc/sys/fs/binfmt_misc/qemu-aarch64` is absent) or builds natively on `arm64` hosts.

From the repository root:

```bash
# Direct build + SSH deploy to G1 PC2 (unitree@192.168.123.164):
./docker/pc2-yolo/build_and_export.sh --deploy unitree@192.168.123.164
```

Or build and export a compressed `.tar.gz` archive (defaults to `docker/pc2-yolo/g1-pc2-yolo-arm64.tar.gz`) for offline transfer:

```bash
./docker/pc2-yolo/build_and_export.sh
```

When `--deploy` (or `--target`/`--host`) is passed, `build_and_export.sh`:
1. Runs an automatic L4T release preflight check (`cat /etc/nv_tegra_release`) on the remote host and warns if it diverges from `R35.3.1` (JetPack 5.1.1).
2. Creates `~/g1_pc2_yolo/models` on PC2 and copies `docker-compose.jetson.yml`, `cyclonedds_pc2.xml`, `yolo_config.sh`, `pc2_common.sh`, `start_yolo.sh`, and `export_engine.sh` into `~/g1_pc2_yolo/`.
3. Streams `docker save <image> | gzip` over SSH into `gunzip | docker load`.

If exporting a tarball manually, transfer and load it onto PC2 with:

```bash
ssh unitree@192.168.123.164 'mkdir -p ~/g1_pc2_yolo/models'
scp docker/pc2-yolo/g1-pc2-yolo-arm64.tar.gz \
  docker/pc2-yolo/docker-compose.jetson.yml \
  docker/pc2-yolo/cyclonedds_pc2.xml \
  docker/pc2-yolo/yolo_config.sh \
  docker/pc2-yolo/pc2_common.sh \
  docker/pc2-yolo/start_yolo.sh \
  docker/pc2-yolo/export_engine.sh \
  unitree@192.168.123.164:~/g1_pc2_yolo/
ssh unitree@192.168.123.164 'gunzip -c ~/g1_pc2_yolo/g1-pc2-yolo-arm64.tar.gz | docker load'
```

### `build_and_export.sh` Options

| Option | Default | Description |
| --- | --- | --- |
| `--deploy [user@host]` | `unitree@192.168.123.164` (`G1_PC2_TARGET`) | Build and stream image + bundle to PC2 over SSH |
| `--target`, `--host <user@host>` | *(unset)* | Force deploy to a specific SSH user/host |
| `--tag <image:tag>` | `g1-pc2-yolo:arm64` (`IMAGE_TAG`) | Output Docker image tag |
| `--base-image <image>` | `dustynv/ros:humble-pytorch-l4t-r35.3.1` | Override `Dockerfile.jetson` `BASE_IMAGE` build arg |
| `--export-path <path>` | `docker/pc2-yolo/g1-pc2-yolo-arm64.tar.gz` | Output tarball path when not deploying |
| `--no-cache` | `false` | Pass `--no-cache` to `docker buildx build` |
| `--dry-run` | `false` | Print resolved SSH/build/deploy commands and exit |

---

## 2. On-PC2 TensorRT FP16 Export (`export_engine.sh`)

TensorRT `.engine` binaries are hardware- and TensorRT-version-specific, so always copy portable `.pt` weights to PC2 and compile the FP16 `.engine` directly on the Jetson Orin NX ([ADR-0002](../../docs/adr/0002-standalone-portable-yolo-container.md)).

```bash
# 1. Copy portable weights to PC2's host-mounted models directory:
scp models/best.pt unitree@192.168.123.164:~/g1_pc2_yolo/models/best.pt

# 2. Export TensorRT FP16 .engine on PC2 from the Linux workstation (auto-detects remote mode):
./docker/pc2-yolo/export_engine.sh --remote unitree@192.168.123.164 --model best.pt --imgsz 640
```

Or run directly on PC2:

```bash
~/g1_pc2_yolo/export_engine.sh --local --model best.pt --imgsz 640
```

Inside the container, `/usr/local/bin/yolo-export-engine.sh` runs `yolo export model=/models/<model> format=engine half=True imgsz=<imgsz> device=<device>` under `--runtime nvidia --ipc host`. When export succeeds, `export_engine.sh` writes `~/g1_pc2_yolo/models/active_model.env` with `YOLO_MODEL_PATH` and `YOLO_IMGSZ` so `start_yolo.sh` automatically launches the exported engine at the matching image size.

### `export_engine.sh` Options

| Option | Default | Description |
| --- | --- | --- |
| `--local` | *(auto if `/etc/nv_tegra_release` exists)* | Run export directly on this machine (PC2) |
| `--remote [user@host]` | `unitree@192.168.123.164` (`G1_PC2_TARGET`) | Run export on PC2 over `ssh -t` |
| `--target`, `--host <user@host>` | *(unset)* | Force remote mode with the specified SSH user/host |
| `--models-dir <dir>` | `~/g1_pc2_yolo/models` (`YOLO_HOST_MODELS_DIR`) | Host models directory mounted read-write to `/models` during export |
| `--model`, `--model-path <path>` | `best.pt` (`YOLO_EXPORT_MODEL`) | Source `.pt` path relative to models dir (or `/models/...`) |
| `--output <path>` | `<stem>.engine` (`YOLO_EXPORT_OUTPUT`) | Destination `.engine` path relative to models dir (must end with `.engine`) |
| `--imgsz <px>` | `640` (`YOLO_EXPORT_IMGSZ`) | Square export input size in pixels (`> 0`) |
| `--device <dev>` | `0` (`YOLO_EXPORT_DEVICE`) | CUDA device index on PC2 |
| `--workspace <GiB>` | *(unset)* (`YOLO_EXPORT_WORKSPACE`) | Optional TensorRT workspace size in GiB (`> 0`) |
| `--image <image:tag>` | `g1-pc2-yolo:arm64` (`IMAGE_TAG`) | Docker image tag on PC2 |
| `--dry-run` | `false` | Print resolved commands without executing |

---

## 3. Start & Manage the PC2 Container (`start_yolo.sh`)

> **Prerequisite:** Start the standalone RealSense D435i container on PC2 first (`./docker/pc2-realsense/start_realsense.sh --no-logs`); see [docker/pc2-realsense/README.md](../pc2-realsense/README.md).

`start_yolo.sh` checks `/etc/nv_tegra_release` (warning if L4T differs from `R35.3.1`), removes any existing `g1_pc2_yolo` container, mounts `cyclonedds_pc2.xml` and `~/g1_pc2_yolo/models` read-only, starts the container with `--runtime nvidia --network host --ipc host`, and follows `docker logs -f`. It auto-detects local vs. remote SSH execution:

```bash
# From your Linux workstation (runs on unitree@192.168.123.164 over ssh -t):
./docker/pc2-yolo/start_yolo.sh

# Start detached without following logs:
./docker/pc2-yolo/start_yolo.sh --no-logs

# Override confidence threshold, FPS cap, or suppress /perception/annotated_image:
./docker/pc2-yolo/start_yolo.sh --conf 0.60 --max-fps 15.0 --no-annotated-image

# Or directly on PC2:
~/g1_pc2_yolo/start_yolo.sh --local --no-logs
```

**Default model resolution on PC2:** When `--model` / `--model-path` (or `YOLO_MODEL_PATH`) is not explicitly provided, `start_yolo.sh` resolves the model in this order:
1. `YOLO_MODEL_PATH` (and `YOLO_IMGSZ`, unless `--imgsz` was passed) from `~/g1_pc2_yolo/models/active_model.env`
2. `/models/best.engine` if `best.engine` exists in the host models directory
3. `/models/best.pt`

### `start_yolo.sh` PC2 Options

*(Plus all shared perception options in [Section 5](#5-parameter-flag--environment-variable-reference).)*

| Option | Default | Description |
| --- | --- | --- |
| `--local` | *(auto on Jetson)* | Run directly on PC2 |
| `--remote [user@host]` | `unitree@192.168.123.164` (`G1_PC2_TARGET`) | Run on PC2 over `ssh -t` |
| `--target`, `--host <user@host>` | *(unset)* | Force remote mode with the specified SSH user/host |
| `--models-dir <dir>` | `~/g1_pc2_yolo/models` (`YOLO_HOST_MODELS_DIR`) | Host directory bind-mounted read-only to `/models` |
| `--cyclonedds-config <file>` | `~/g1_pc2_yolo/cyclonedds_pc2.xml` (`CYCLONEDDS_CONFIG`) | CycloneDDS XML file mounted read-only on PC2 |
| `--image <image:tag>` | `g1-pc2-yolo:arm64` (`IMAGE_TAG`) | Docker image tag |
| `--name <container>` | `g1_pc2_yolo` (`CONTAINER_NAME`) | Docker container name |
| `--no-logs`, `--detach` | `false` | Start detached without following `docker logs -f` |
| `--dry-run` | `false` | Print resolved `docker` / `ssh` command and exit |

### Manual `docker run` Reference & Swapping Weights

PC2's stock Ubuntu 20.04 host does not ship with Docker Compose v2 by default (`docker-compose.jetson.yml` is included in `~/g1_pc2_yolo/` if Compose v2 is installed). Equivalent manual `docker run` invocation on PC2:

```bash
docker run -d \
  --name g1_pc2_yolo \
  --runtime nvidia \
  --network host \
  --ipc host \
  -e HOME=/tmp \
  -e ROS_LOG_DIR=/tmp \
  -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
  -e CYCLONEDDS_URI=file:///etc/cyclonedds/cyclonedds_pc2.xml \
  -e YOLO_CONFIG_DIR=/tmp/Ultralytics \
  -e YOLO_MODELS_DIR=/models \
  -e YOLO_MODEL_PATH=/models/best.engine \
  -e YOLO_DEVICE=auto \
  -e YOLO_CONF_THRESHOLD=0.50 \
  -e YOLO_IOU_THRESHOLD=0.45 \
  -e YOLO_IMGSZ=640 \
  -e YOLO_MAX_FPS=0.0 \
  -e YOLO_PUBLISH_ANNOTATED_IMAGE=true \
  -v "$HOME/g1_pc2_yolo/cyclonedds_pc2.xml:/etc/cyclonedds/cyclonedds_pc2.xml:ro" \
  -v "$HOME/g1_pc2_yolo/models:/models:ro" \
  g1-pc2-yolo:arm64
```

To stop and remove the container (for example, before swapping weights or offloading inference to the laptop):

```bash
docker rm -f g1_pc2_yolo
```

To deploy updated weights without rebuilding the Docker image, `scp` the new `.pt` file into `~/g1_pc2_yolo/models/`, re-run `./docker/pc2-yolo/export_engine.sh`, and restart with `./docker/pc2-yolo/start_yolo.sh`.

---

## 4. Workstation Container (`cpu` / `cuda` / `rocm`) & Bag Replay

The workstation stack runs the exact same `g1_perception_nodes` package on `linux/amd64` using portable `.pt` or `.onnx` weights.

### Build (`build_workstation.sh`)

```bash
# NVIDIA CUDA laptop/workstation (e.g. RTX 1000 Ada):
./docker/pc2-yolo/build_workstation.sh --variant cuda

# AMD ROCm workstation (e.g. Radeon Pro 32 GB):
./docker/pc2-yolo/build_workstation.sh --variant rocm

# CPU-only (headless CI or laptops without GPU pass-through):
./docker/pc2-yolo/build_workstation.sh --variant cpu
```

`build_workstation.sh` options: `--variant <cpu|cuda|rocm>` (`cpu`), `--tag <image:tag>` (`g1-yolo-workstation:<variant>`), `--base-image <image>`, `--cpu-index-url <url>`, `--cuda-index-url <url>`, `--rocm-index-url <url>`, `--no-cache`, `--dry-run`.

### Start Detector (`start_workstation.sh`)

`start_workstation.sh` defaults to `--mode offline` (`ROS_LOCALHOST_ONLY=1` for local rosbag verification) and mounts `models/` read-only to `/models`:

```bash
# Offline CUDA verification against localhost rosbag replay:
./docker/pc2-yolo/start_workstation.sh --variant cuda --mode offline --model best.pt

# Offline AMD ROCm verification:
./docker/pc2-yolo/start_workstation.sh --variant rocm --mode offline --model best.pt

# Live mode over G1 CycloneDDS (mounts config/cyclonedds_linux.xml, sets ROS_LOCALHOST_ONLY=0):
./docker/pc2-yolo/start_workstation.sh --variant cuda --mode live --model best.pt
```

Workstation-specific options (`start_workstation.sh`):
- `--variant <cpu|cuda|rocm>` (default: `cpu`; selects `--gpus all` for `cuda`, or `/dev/kfd`, `/dev/dri`, `--group-add video`, `--group-add <render_gid>`, and `--security-opt seccomp=unconfined` for `rocm`)
- `--mode <offline|live>` (default: `offline`, `YOLO_DDS_MODE`)
- `--models-dir <dir>` (default: `models/`, `YOLO_HOST_MODELS_DIR`)
- `--cyclonedds-config <file>` (default: `config/cyclonedds_linux.xml`, `CYCLONEDDS_CONFIG`)
- `--image <image:tag>` (default: `g1-yolo-workstation:<variant>`)
- `--name <container>` (default: `g1_yolo_workstation`)
- `--build` (build the workstation image before starting)
- `--no-logs`, `--detach`, `--dry-run`, plus all shared perception options from [Section 5](#5-parameter-flag--environment-variable-reference).

> **AMD ROCm notes:** `start_workstation.sh` auto-detects the host `render` GID via `getent group render` (override with `ROCM_RENDER_GID`) and forwards `HSA_OVERRIDE_GFX_VERSION` if set in your shell environment.

### Replay Recorded ROS 2 Bags (`replay_rosbag.sh`)

Replay a recorded bag inside the workstation image so `/camera/d435/color/image_raw` feeds `yolo_detector_node`:

```bash
./docker/pc2-yolo/replay_rosbag.sh \
  --variant cuda \
  --bag captures/lab_belt/bags/item_yellow_sponge_20261210_160727 \
  --loop
```

`replay_rosbag.sh` options:

| Option | Default | Description |
| --- | --- | --- |
| `--bag <dir>` | `captures/lab_belt/bags/item_yellow_sponge_20261210_160727` | ROS 2 bag directory mounted read-only to `/bag` |
| `--rate <float>` | `1.0` (`ROSBAG_RATE`) | Playback speed multiplier (`> 0`) |
| `--loop` / `--no-loop` | `--loop` | Loop playback continuously or play once and exit |
| `--clock` / `--no-clock` | `--clock` | Publish `/clock` during playback |
| `--topics "<t1> ..."` | `/camera/d435/color/image_raw /camera/d435/color/camera_info /tf /tf_static /joint_states` | Space-separated list of topics to replay |
| `--all-topics` | `false` | Replay every topic stored in the bag |
| `--mode <offline|live>` | `offline` | `offline` (`ROS_LOCALHOST_ONLY=1`) or `live` (`config/cyclonedds_linux.xml`) |
| `--cyclonedds-config <file>` | `config/cyclonedds_linux.xml` | CycloneDDS XML path for `--mode live` |
| `--variant <cpu|cuda|rocm>` | `cpu` | Default image variant when `--image` is unset |
| `--image <image:tag>` | `g1-yolo-workstation:<variant>` | Container image containing `ros2 bag` |
| `--name <container>` | `g1_yolo_rosbag_replay` | Container name |
| `--dry-run` | `false` | Print resolved `docker run` command and exit |

### Docker Compose Alternative (`docker-compose.workstation.yml`)

Profiles defined in [`docker-compose.workstation.yml`](docker-compose.workstation.yml): `cpu`, `cuda`, `rocm`, and `replay`:

```bash
# Example: start CUDA detector + rosbag replay via Compose profiles
docker compose -f docker/pc2-yolo/docker-compose.workstation.yml --profile cuda --profile replay up --build
```

---

## 5. Parameter, Flag & Environment Variable Reference

[`entrypoint.sh`](entrypoint.sh) (`/usr/local/bin/yolo-entrypoint.sh`) and [`yolo_config.sh`](yolo_config.sh) validate all perception flags and environment variables (CLI flags override environment variables) before launching `ros2 launch g1_perception_nodes yolo_detector.launch.py`.

| Environment Variable | CLI Flag(s) | Default | Valid Values | `yolo_detector_node` Parameter |
| --- | --- | --- | --- | --- |
| `YOLO_MODELS_DIR` | *(startup mount base)* | `/models` | Directory path for relative `--model` resolution | *(prepended to relative paths)* |
| `YOLO_MODEL_PATH` | `--model-path`, `--model` | `/models/best.pt` *(PC2: `active_model.env` / `/models/best.engine` / `/models/best.pt`)* | `.engine`, `.pt`, or `.onnx` path | `model_path` (`str`, restart required to change) |
| `YOLO_DEVICE` | `--device` | `auto` | `auto` (`0` if CUDA/ROCm available, else `cpu`), `0`, `cpu`, `cuda:0`, etc. | `device` (`str`) |
| `YOLO_CONF_THRESHOLD` | `--conf-threshold`, `--conf` | `0.50` | Float in `[0.0, 1.0]` | `conf_threshold` (`float`) |
| `YOLO_IOU_THRESHOLD` | `--iou-threshold`, `--iou` | `0.45` | Float in `[0.0, 1.0]` | `iou_threshold` (`float`) |
| `YOLO_IMGSZ` | `--imgsz` | `640` | Positive integer (`> 0`) | `imgsz` (`int`) |
| `YOLO_MAX_FPS` | `--max-fps` | `0.0` | Non-negative float (`0.0` = uncapped) | `max_fps` (`float`) |
| `YOLO_PUBLISH_ANNOTATED_IMAGE` | `--publish-annotated-image <bool>`, `--no-annotated-image` | `true` | `true`/`false`/`1`/`0` | `publish_annotated_image` (`bool`) |
| `YOLO_ITEM_CLASS_NAMES` | `--item-class-names` | `""` *(uses model / canonical 4 **Item Classes**)* | JSON object (e.g. `'{"0":"yellow_sponge"}'`) or CSV string | `item_class_names` (`str`) |

Preview the resolved `ros2 launch` invocation without starting ROS 2:

```bash
./docker/pc2-yolo/entrypoint.sh --dry-run --model best.pt --conf 0.50 --iou 0.45 --imgsz 640 --max-fps 0.0
```

Tune parameters live on the running node from `g1_dev_linux` (all parameters except `model_path` update dynamically):

```bash
ros2 param set /yolo_detector_node publish_annotated_image false
ros2 param set /yolo_detector_node conf_threshold 0.60
ros2 param set /yolo_detector_node max_fps 10.0
```

---

## 6. ROS 2 Interface Contract & Troubleshooting

### Topics & QoS

| Direction | Topic | Message Type | QoS Profile | Notes |
| --- | --- | --- | --- | --- |
| Subscribed | `/camera/d435/color/image_raw` | `sensor_msgs/msg/Image` | `BEST_EFFORT`, `KEEP_LAST` depth `1` | Latest-frame-wins worker drops stale intermediate frames under load |
| Published | `/perception/detections` | `vision_msgs/msg/Detection2DArray` | `RELIABLE`, `KEEP_LAST` depth `10` | Preserves exact source `header.stamp` and `frame_id`; `results[0].hypothesis.class_id` holds canonical **Item Class**; publishes empty `detections` array when no **Items** exceed `conf_threshold` |
| Published | `/perception/annotated_image` | `sensor_msgs/msg/Image` (`bgr8`) | `BEST_EFFORT`, `KEEP_LAST` depth `1` | Toggleable at startup or runtime via `publish_annotated_image`; displayed in `src/g1_cognitive_nodes/config/g1_default.rviz` |

### Quick Troubleshooting

- **L4T release mismatch warning (`R35.3.1`):** Each of: `build_and_export.sh --deploy`, `export_engine.sh`, and `start_yolo.sh` inspect `/etc/nv_tegra_release` and warn if the Jetson differs from `R35.3.1` (JetPack 5.1.1). Check `cat /etc/nv_tegra_release` on PC2; if PC2 runs a different JetPack release, rebuild with `--base-image <matching-dustynv-tag>` and set `EXPECTED_L4T_RELEASE` if needed.
- **CycloneDDS discovery & `ros2 daemon`:** Ensure `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`, static host IP `192.168.123.222/24`, and matching peers in [`cyclonedds_pc2.xml`](cyclonedds_pc2.xml) and [`config/cyclonedds_linux.xml`](../../config/cyclonedds_linux.xml). Run `ros2 daemon stop` inside `g1_dev_linux` after switching network modes or editing CycloneDDS XML. Offline containers set `ROS_LOCALHOST_ONLY=1`; live containers set `ROS_LOCALHOST_ONLY=0`.
- **`HOME=/tmp` and `ROS_LOG_DIR=/tmp`:** Always keep both variables set in custom `docker run` commands; `rclpy` segfaults (exit `139`) if `HOME` resolves to `/`.
- **JetPack TensorRT & `numpy<2`:** Keep `numpy<2` pinned when modifying `Dockerfile.jetson` or `Dockerfile.workstation`. On PC2, `jetson_numpy_compat.py` is loaded via `.pth` at Python startup so TensorRT 8.5 bindings referencing `np.bool` work cleanly with NumPy `>=1.23.0,<2`.
- **AGPL-3.0 compliance ([ADR-0001](../../docs/adr/0001-ultralytics-yolo26-agpl.md)):** Ultralytics YOLO26 (`ultralytics>=8.4.0,<8.5.0`) is licensed under AGPL-3.0; any combined distribution or network service integrating Ultralytics code or weights must comply with AGPL-3.0 (or obtain a commercial Ultralytics Enterprise License).

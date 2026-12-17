# End-to-End Custom Item Recognition Runbook (YOLO26)

Complete operator runbook for collecting frames, annotating locally, validating datasets, training `yolo26s`, verifying offline against ROS 2 bags, deploying to Unitree G1 PC2 (`L4T R35.3.1` with TensorRT FP16), and relocating inference to a Linux workstation.

> **Domain Vocabulary & Architecture:**
> - Terminology follows [GLOSSARY.md](../GLOSSARY.md): **Item** (physical manipulable workspace item), **Item Class** (canonical semantic category), and **Detection** (timestamped 2D recognition of a single **Item**).
> - Model choice and AGPL-3.0 licensing are documented in [ADR-0001](adr/0001-ultralytics-yolo26-agpl.md).
> - Standalone container decoupling from RealSense (`g1_pc2_realsense`) and downstream 3D MoveIt 2 localization is documented in [ADR-0002](adr/0002-standalone-portable-yolo-container.md).
> - For container script details, flags, and manual `docker run` commands, see [docker/pc2-yolo/README.md](../docker/pc2-yolo/README.md) and [docker/pc2-realsense/README.md](../docker/pc2-realsense/README.md).

---

## Canonical Item Class Schema & ROS 2 Contract

All dataset preparation, training, validation, and runtime inference share the canonical four-**Item Class** manifest in [`config/g1_items_dataset.yaml`](../config/g1_items_dataset.yaml):

```yaml
path: datasets/g1_items/prepared
train: images/train
val: images/val
nc: 4
names:
  0: yellow_sponge
  1: blue_box
  2: yellow_box
  3: medicine_bag
```

> **Git hygiene:** Raw `datasets/`, `runs/`, `*.pt`, `*.onnx`, `*.engine`, `slurm-*.out`, and `slurm-*.err` are excluded by [`.gitignore`](../.gitignore); only schemas, helper scripts, and documentation are tracked in Git.

### ROS 2 Interface Summary (`g1_perception_nodes`)

| Endpoint | Topic / Parameter | Type / Default | QoS / Notes |
| --- | --- | --- | --- |
| Subscription | `/camera/d435/color/image_raw` | `sensor_msgs/msg/Image` | `BEST_EFFORT`, `KEEP_LAST` depth `1` (latest-frame-wins worker drops stale queued frames) |
| Publication | `/perception/detections` | `vision_msgs/msg/Detection2DArray` | `RELIABLE`, `KEEP_LAST` depth `10`; preserves exact source `header.stamp` and `frame_id`; `results[0].hypothesis.class_id` holds canonical **Item Class**; publishes empty `detections` array on empty-belt frames |
| Debug publication | `/perception/annotated_image` | `sensor_msgs/msg/Image` (`bgr8`) | `BEST_EFFORT`, `KEEP_LAST` depth `1`; toggleable via `publish_annotated_image` (default `true`) |
| Key parameters | `model_path`, `device`, `conf_threshold`, `iou_threshold`, `imgsz`, `max_fps`, `publish_annotated_image`, `item_class_names` | `device:=auto`, `conf_threshold:=0.50`, `iou_threshold:=0.45`, `imgsz:=640`, `max_fps:=0.0`, `publish_annotated_image:=true` | All except `model_path` support runtime `ros2 param set` updates |

---

## Prerequisites

1. **Build `g1_perception_nodes` (`g1_dev_headless` or `g1_dev_linux`):**
   ```bash
   docker compose up -d g1-dev-headless
   docker exec g1_dev_headless /usr/local/bin/g1-entrypoint.sh colcon build --symlink-install
   ```
   *(If running on the Linux workstation with RViz2 and robot Ethernet, use `g1-dev-linux` / `g1_dev_linux` instead; see [README.md](../README.md).)*

2. **Create local directories on the Linux host (gitignored):**
   ```bash
   mkdir -p datasets/g1_items/raw_frames datasets/g1_items/annotated models
   ```

---

## Step 1 — Collect Diverse Training Frames

Single-**Item** captures already exist under `captures/lab_belt/` and are great for seeding an initial dataset, but robust generalization across conveyor runs requires intentional visual diversity.

### Capture Diversity Checklist

Collect frames covering all of the following conditions:
1. **Multiple angles & orientations:** Rotate, flip, and tilt each **Item** (`yellow_sponge`, `blue_box`, `yellow_box`, `medicine_bag`) across yaw and resting faces.
2. **Varied conveyor belt positions:** Place **Items** near the left, center, right, near-camera, and far-camera regions of the D435i field of view.
3. **Varied lighting & exposure:** Capture under bright overhead lab lights, partial shadow, and specular glare—especially important to distinguish `yellow_sponge` from `yellow_box`.
4. **Multi-Item scenes with partial occlusion:** Place 2–4 **Items** together on the belt, adjacent and partially occluding one another, and record while moving or repositioned.
5. **Empty-belt negatives (~10–15% of frames):** Record empty conveyor belt scenes (stationary and moving) so the detector learns not to emit false **Detections** on belt texture, shadows, or fixtures.

### Option A — Record New ROS 2 Bags on the Physical G1

1. **Start RealSense on PC2** (**Linux host**):
   ```bash
   ./docker/pc2-realsense/start_realsense.sh --no-logs
   ```
2. **Start telemetry & RViz2** (**`g1_dev_linux`**, Terminal A):
   ```bash
   docker exec -it g1_dev_linux bash
   ros2 launch g1_cognitive_nodes g1_sim_visualisation.launch.py
   ```
3. **Record multi-Item and empty-belt bags** (**`g1_dev_linux`**, Terminal B):
   ```bash
   # Multi-Item scene (move/reposition Items on the belt during recording)
   ros2 launch g1_scene_capture record_workstation.launch.py \
     scene_name:=g1_items_train mode:=item item_name:=multi_item_01 duration_sec:=15.0

   # Empty-belt negative scene
   ros2 launch g1_scene_capture record_workstation.launch.py \
     scene_name:=g1_items_train mode:=static duration_sec:=10.0
   ```
   *(Bags are written to `/workspace/captures/g1_items_train/bags/...`.)*

### Option B — Extract PNG Frames (`extract_training_frames`)

Run inside **`g1_dev_linux`** or **`g1_dev_headless`** using `ros2 run g1_perception_nodes extract_training_frames` (`npz`, `bag`, or `live` subcommands). Use `--stride` to avoid redundant near-identical frames.

1. **Seed from existing `.npz` RGB-D bundles (`captures/lab_belt/`):**
   ```bash
   for cls in yellow_sponge blue_box yellow_box medicine_bag; do
     ros2 run g1_perception_nodes extract_training_frames npz \
       --input "/workspace/captures/lab_belt/raw_items/${cls}" \
       --output /workspace/datasets/g1_items/raw_frames \
       --stride 5 \
       --prefix "${cls}"
   done

   # Empty-belt negatives from static capture
   ros2 run g1_perception_nodes extract_training_frames npz \
     --input /workspace/captures/lab_belt/raw_static \
     --output /workspace/datasets/g1_items/raw_frames \
     --stride 5 \
     --prefix empty_belt
   ```

2. **Extract from recorded ROS 2 bags (`bag` subcommand):**
   ```bash
   ros2 run g1_perception_nodes extract_training_frames bag \
     --input /workspace/captures/g1_items_train/bags/item_multi_item_01_<TIMESTAMP> \
     --output /workspace/datasets/g1_items/raw_frames \
     --topic /camera/d435/color/image_raw \
     --stride 5 \
     --prefix multi_item_01
   ```
   *(Optional `--max-frames N` caps saved PNGs per invocation.)*

3. **Capture a live burst directly from `/camera/d435/color/image_raw` (`live` subcommand):**
   ```bash
   ros2 run g1_perception_nodes extract_training_frames live \
     --output /workspace/datasets/g1_items/raw_frames \
     --topic /camera/d435/color/image_raw \
     --stride 3 \
     --count 30 \
     --timeout 30.0 \
     --prefix live_multi
   ```

4. **Fix host file permissions before local annotation** (**Linux host**):
   ```bash
   sudo chown -R "$USER:$USER" datasets/g1_items
   ```

---

## Step 2 — Offline Bounding-Box Annotation (X-AnyLabeling)

All annotation is performed **100% locally** on your workstation in **X-AnyLabeling**—do not upload lab imagery to cloud platforms.

1. **Create a canonical `classes.txt` file** (**Linux host**):
   ```bash
   cat <<'EOF' > datasets/g1_items/classes.txt
   yellow_sponge
   blue_box
   yellow_box
   medicine_bag
   EOF
   ```
   The line order (`0..3`) **must** match [`config/g1_items_dataset.yaml`](../config/g1_items_dataset.yaml).

2. **Annotate locally in X-AnyLabeling** (**Linux host**):
   - Launch X-AnyLabeling (`x-anylabeling` or `anylabeling` from your local Python environment) and open `datasets/g1_items/raw_frames/`.
   - Load `datasets/g1_items/classes.txt` so the four **Item Classes** map to IDs `0`–`3`.
   - For each positive frame, draw a tight 2D `Rectangle` bounding box around every visible **Item** (including partially occluded **Items**), selecting its exact **Item Class**.
   - Leave empty-belt negative frames unannotated (zero boxes).
   - Export YOLO format `.txt` annotation files (normalized `class_id x_center y_center width height` per line) alongside the images in `datasets/g1_items/annotated/` (either flat `frame.png` + `frame.txt`, or `images/` + `labels/` subdirectories).
   - Copy `datasets/g1_items/classes.txt` into `datasets/g1_items/annotated/` so `prepare_yolo_dataset` verifies the **Item Class** order automatically.
   - For empty-belt negative frames, either keep empty `.txt` files (`0` lines) or pass `--allow-unlabeled-negatives` in Step 3.

---

## Step 3 — Validate Annotations & Create Stratified Train/Validation Splits

Run `prepare_yolo_dataset` inside **`g1_dev_headless`** (or **`g1_dev_linux`**) to catch bad **Item Class** IDs, mismatched `classes.txt`, out-of-bounds coordinates, or missing image pairs before training.

1. **Validate annotations without writing splits (`--validate-only`):**
   ```bash
   docker exec g1_dev_headless /usr/local/bin/g1-entrypoint.sh \
     ros2 run g1_perception_nodes prepare_yolo_dataset \
       --input /workspace/datasets/g1_items/annotated \
       --manifest /workspace/config/g1_items_dataset.yaml \
       --validate-only
   ```
   *(Add `--allow-unlabeled-negatives` if empty-belt frames do not have empty `.txt` files, or `--images-dir` / `--labels-dir` if PNGs and `.txt` files live in separate directories.)*

2. **Generate deterministic, stratified train/validation splits:**
   ```bash
   docker exec g1_dev_headless /usr/local/bin/g1-entrypoint.sh \
     ros2 run g1_perception_nodes prepare_yolo_dataset \
       --input /workspace/datasets/g1_items/annotated \
       --output /workspace/datasets/g1_items/prepared \
       --manifest /workspace/config/g1_items_dataset.yaml \
       --val-ratio 0.2 \
       --seed 42 \
       --overwrite
   ```

3. **Inspect the generated outputs** under `datasets/g1_items/prepared/`:
   - `images/train/`, `images/val/`, `labels/train/`, `labels/val/` (empty-belt negatives are stratified separately and written with empty `.txt` files)
   - `dataset.yaml` (Ultralytics manifest pointing to `images/train` and `images/val`)
   - `split_summary.json` (per-split frame counts, per-**Item Class** frame/box counts, and empty-belt negative counts)

> **Portability note:** `prepare_yolo_dataset` writes the resolved absolute path of `--output` into `prepared/dataset.yaml` (`path: /workspace/datasets/g1_items/prepared`). When training on the Linux host directly, on a home ROCm PC, or on an HPC cluster, either update `path:` in `prepared/dataset.yaml` to that machine's directory or run from the repository root with `--data config/g1_items_dataset.yaml`.

---

## Step 4 — Train `yolo26s` Across Hardware Targets

[`scripts/train_yolo26.sh`](../scripts/train_yolo26.sh) provides a single portable wrapper for `yolo detect train` with small-dataset tabletop defaults (`model=yolo26s.pt`, `epochs=100`, `imgsz=640`, `batch=16`, `patience=25`, `workers=4`, `seed=42`, `close_mosaic=10`, `cos_lr=true`, `fliplr=0.5`, `flipud=0.0`, `hsv_h=0.015`, `hsv_s=0.5`, `hsv_v=0.4`, `project=runs/detect`, `name=g1_items_yolo26s`).

Each training environment needs Python with `ultralytics>=8.4.0,<8.5.0`, `numpy<2`, and the PyTorch build matching its GPU (`cuda`, `rocm`, or `cpu`). Use `--dry-run` first to preview the resolved `yolo detect train` command.

### A. Linux Laptop (NVIDIA RTX 1000 Ada Laptop GPU, CUDA)

Run on the **Linux laptop** from the repository root (or inside a CUDA Python venv):

```bash
# Preview the resolved training command:
./scripts/train_yolo26.sh \
  --target cuda \
  --data config/g1_items_dataset.yaml \
  --dry-run

# Launch training (reduce --batch 8 if 6 GB laptop VRAM hits OOM):
./scripts/train_yolo26.sh \
  --target cuda \
  --data config/g1_items_dataset.yaml \
  --batch 16 \
  --epochs 100 \
  --name g1_items_yolo26s_laptop
```
*(Uses [`config/g1_items_dataset.yaml`](../config/g1_items_dataset.yaml), which points to `datasets/g1_items/prepared`. If you pass `datasets/g1_items/prepared/dataset.yaml` instead, first update its `path:` from `/workspace/datasets/g1_items/prepared` to `$PWD/datasets/g1_items/prepared`.)*

### B. Home Linux Workstation (AMD Radeon Pro 32 GB, ROCm)

Run on the **home ROCm workstation** from the repository root with PyTorch ROCm installed:

```bash
./scripts/train_yolo26.sh \
  --target rocm \
  --data config/g1_items_dataset.yaml \
  --batch 32 \
  --epochs 100 \
  --name g1_items_yolo26s_rocm
```

- `train_yolo26.sh` inspects `HIP_VISIBLE_DEVICES` / `ROCR_VISIBLE_DEVICES` automatically when `--device auto` is active.
- If your AMD GPU requires an explicit GFX override on ROCm, export `HSA_OVERRIDE_GFX_VERSION=<version>` in your shell before running `train_yolo26.sh`.

### C. University HPC Cluster (NVIDIA A100, Slurm)

[`scripts/train_yolo26_hpc_a100.slurm`](../scripts/train_yolo26_hpc_a100.slurm) requests 1× NVIDIA A100 (`#SBATCH --partition=gpu`, `--gres=gpu:a100:1`, `--cpus-per-task=8`, `--mem=32G`, `--time=04:00:00`) and delegates to `scripts/train_yolo26.sh --target slurm --batch 32`.

1. **Sync repository and prepared dataset to the cluster:**
   ```bash
   rsync -av --exclude='.git' --exclude='captures' . <user>@<hpc-login>:~/g1_development_environment/
   ```
2. **Update `path:` in `datasets/g1_items/prepared/dataset.yaml`** on the cluster to its cluster filesystem path (for example `/home/<user>/g1_development_environment/datasets/g1_items/prepared`).
3. **Submit the Slurm job** (set `YOLO_HPC_MODULES` plus `YOLO_VENV_DIR` or `YOLO_CONDA_ENV` to match your cluster environment):
   ```bash
   cd ~/g1_development_environment
   sbatch --export=ALL,YOLO_HPC_MODULES="cuda/12.4",YOLO_VENV_DIR="$HOME/venvs/yolo26" \
     scripts/train_yolo26_hpc_a100.slurm \
     --data "$PWD/datasets/g1_items/prepared/dataset.yaml" \
     --epochs 100
   ```
4. **Monitor progress and copy weights back:**
   ```bash
   squeue -u "$USER"
   tail -f slurm-g1-yolo26s-items-*.out
   ```

### Stage Trained Weights for Verification & Deployment

Inspect `runs/detect/<name>/results.csv` and validation confusion matrices, then copy the best checkpoint into `models/best.pt` on your Linux workstation:

```bash
cp runs/detect/<name>/weights/best.pt models/best.pt
```

*(Extra Ultralytics arguments can be forwarded after `--`, for example `./scripts/train_yolo26.sh --target cuda -- --cache=ram`.)*

---

## Step 5 — Offline Verification (Workstation Container + Rosbag Replay + RViz2)

Before deploying to the physical G1, verify `models/best.pt` offline against recorded ROS 2 bags using the portable workstation container (`cpu`, `cuda`, or `rocm`) and RViz2.

1. **Build the workstation container** (**Linux host**, one-time per variant):
   ```bash
   ./docker/pc2-yolo/build_workstation.sh --variant cuda
   # Or: --variant rocm   /   --variant cpu
   ```

2. **Start the workstation detector in offline mode** (**Linux host**, Terminal 1):
   ```bash
   ./docker/pc2-yolo/start_workstation.sh \
     --variant cuda \
     --mode offline \
     --model best.pt
   ```
   *(`--mode offline` sets `ROS_LOCALHOST_ONLY=1` so CycloneDDS stays isolated on localhost.)*

3. **Replay recorded ROS 2 bags** (**Linux host**, Terminal 2):
   ```bash
   # Yellow sponge
   ./docker/pc2-yolo/replay_rosbag.sh \
     --variant cuda \
     --bag captures/lab_belt/bags/item_yellow_sponge_20261210_160727 \
     --loop
   ```
   Repeat with each **Item Class** bag and an empty-belt bag to confirm zero false positives:
   - `captures/lab_belt/bags/item_blue_box_20261210_160838`
   - `captures/lab_belt/bags/item_yellow_box_20261210_160910`
   - `captures/lab_belt/bags/item_medicine_bag_20261210_160956`
   - `captures/lab_belt/bags/static_20261210_153518` *(empty belt — verify `detections: []`)*

4. **Verify ROS 2 topics and RViz2 overlay** (**`g1_dev_linux`**, Terminal 3):
   ```bash
   docker exec -it g1_dev_linux bash
   ```
   *(If the G1 Ethernet NIC is unplugged, [`scripts/g1_dds_env.sh`](../scripts/g1_dds_env.sh) automatically falls back to `ROS_LOCALHOST_ONLY=1`.)*
   ```bash
   ros2 topic hz /perception/detections
   ros2 topic echo /perception/detections --once
   ros2 topic hz /perception/annotated_image

   # Open RViz2 with the preconfigured "YOLO26 Detections" display (/perception/annotated_image)
   rviz2 -d /workspace/src/g1_cognitive_nodes/config/g1_default.rviz
   ```
   Confirm that:
   - `/perception/detections` preserves `header.frame_id: d435_color_optical_frame` and the exact source `header.stamp`.
   - `results[0].hypothesis.class_id` reports the expected canonical **Item Class** (`yellow_sponge`, `blue_box`, `yellow_box`, or `medicine_bag`).
   - Empty-belt frames publish valid `Detection2DArray` messages with `detections: []`.
   - The **`YOLO26 Detections`** Image display in `g1_default.rviz` renders bounding boxes and scores cleanly.

5. **Clean up offline containers** when finished:
   ```bash
   docker rm -f g1_yolo_workstation g1_yolo_rosbag_replay 2>/dev/null || true
   ```

---

## Step 6 — Deploy to G1 PC2, Export TensorRT FP16 Engine & Verify Live

Confirm Ethernet connectivity to PC2 (`ping -c 3 192.168.123.164`, static host IP `192.168.123.222/24` per [README.md](../README.md)) and `chrony` clock sync between your Linux PC and PC2 (per [docker/pc2-realsense/README.md](../docker/pc2-realsense/README.md#5-clock-synchronisation-fixing-rviz2-tf-cache-drops)) so RViz2 TF2 does not drop `d435_color_optical_frame` messages.

1. **Build & deploy `g1-pc2-yolo:arm64` to PC2** (**Linux host**, one-time or when `g1_perception_nodes` / container changes):
   ```bash
   ./docker/pc2-yolo/build_and_export.sh --deploy unitree@192.168.123.164
   ```
   *(Runs an automatic L4T `R35.3.1` preflight check, cross-builds `linux/arm64` via QEMU if on `x86_64`, copies scripts/XML to `~/g1_pc2_yolo/`, and loads the image onto PC2.)*

2. **Copy portable `.pt` weights to PC2** (**Linux host** — repeatable whenever you retrain without rebuilding the image):
   ```bash
   scp models/best.pt unitree@192.168.123.164:~/g1_pc2_yolo/models/best.pt
   ```

3. **Export the TensorRT FP16 `.engine` directly on PC2** (**Linux host**):
   ```bash
   ./docker/pc2-yolo/export_engine.sh \
     --remote unitree@192.168.123.164 \
     --model best.pt \
     --imgsz 640
   ```
   This compiles `~/g1_pc2_yolo/models/best.engine` on PC2's Jetson Orin NX GPU (`half=True`) and records `YOLO_MODEL_PATH=/models/best.engine` and `YOLO_IMGSZ=640` in `~/g1_pc2_yolo/models/active_model.env`.

4. **Start the standalone RealSense D435i container on PC2** (**Linux host**):
   ```bash
   ./docker/pc2-realsense/start_realsense.sh --no-logs
   ```

5. **Start the standalone PC2 YOLO26 container** (**Linux host**):
   ```bash
   ./docker/pc2-yolo/start_yolo.sh --no-logs
   ```
   *(Automatically selects `active_model.env` → `/models/best.engine`; pass `--conf`, `--iou`, `--max-fps`, or `--no-annotated-image` to override startup defaults.)*

6. **Verify live topics and RViz2 on the Linux workstation** (**`g1_dev_linux`**):
   ```bash
   docker exec -it g1_dev_linux bash
   ros2 topic list | grep -E 'd435|perception'
   ros2 topic hz /perception/detections
   ros2 topic echo /perception/detections --once
   ros2 launch g1_cognitive_nodes g1_sim_visualisation.launch.py
   ```
   Confirm the **`YOLO26 Detections`** display in RViz2 tracks physical **Items** on the belt alongside the G1 robot model.

   To save robot Ethernet bandwidth once visual verification is complete, disable `/perception/annotated_image` dynamically without restarting inference:
   ```bash
   ros2 param set /yolo_detector_node publish_annotated_image false
   ```

---

## Step 7 — Relocate Inference from PC2 to the Linux Laptop

Per [ADR-0002](adr/0002-standalone-portable-yolo-container.md), YOLO inference is decoupled from both `g1_pc2_realsense` and downstream consumers, so you can move inference off PC2 onto your CUDA laptop without changing the RealSense container or RViz2/MoveIt 2 topics:

1. **Stop only the YOLO container on PC2** (**Linux host** — leave `g1_pc2_realsense` running):
   ```bash
   ssh unitree@192.168.123.164 'docker rm -f g1_pc2_yolo'
   ```
2. **Start the workstation YOLO container in live mode** (**Linux laptop**):
   ```bash
   ./docker/pc2-yolo/start_workstation.sh \
     --variant cuda \
     --mode live \
     --model best.pt
   ```
3. **Verify `/perception/detections` and RViz2** in `g1_dev_linux` as in Step 6.

---

## Troubleshooting & License Boundary

- **L4T release mismatch warnings (`R35.3.1`):** `build_and_export.sh --deploy`, `export_engine.sh`, and `start_yolo.sh` query `/etc/nv_tegra_release` on PC2 and warn if it diverges from `R35.3.1` (JetPack 5.1.1). Check `cat /etc/nv_tegra_release` on PC2; if PC2 is flashed to a different JetPack release, rebuild with `--base-image <matching-dustynv-image>` and override `EXPECTED_L4T_RELEASE`.
- **CycloneDDS discovery failures:** Confirm `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`, static IP `192.168.123.222/24` on `enx6c6e072266fc`, matching peers in [`config/cyclonedds_linux.xml`](../config/cyclonedds_linux.xml) and [`docker/pc2-yolo/cyclonedds_pc2.xml`](../docker/pc2-yolo/cyclonedds_pc2.xml), and run `ros2 daemon stop` inside `g1_dev_linux` after network changes. Ensure you did not leave `start_workstation.sh` in `--mode offline` (`ROS_LOCALHOST_ONLY=1`) when expecting live PC2 traffic.
- **RViz2 drops `d435_color_optical_frame` images:** Re-check `chrony` clock synchronization on PC2 (`chronyc sources -v` should show `^* 192.168.123.222`; see [docker/pc2-realsense/README.md](../docker/pc2-realsense/README.md#5-clock-synchronisation-fixing-rviz2-tf-cache-drops)).
- **TensorRT `.engine` compatibility & `imgsz`:** Never copy a `.engine` built on a laptop or different JetPack version to PC2; always transfer `.pt` and run `export_engine.sh` on PC2. Keep `imgsz` aligned with the exported engine size (`active_model.env` handles this automatically).
- **JetPack NumPy / `rclpy` runtime invariants:** `Dockerfile.jetson` pins `numpy<2` and preloads `jetson_numpy_compat.py` (`np.bool = np.bool_`) for TensorRT 8.5 compatibility; all containers set `HOME=/tmp` and `ROS_LOG_DIR=/tmp` so `rclpy` does not segfault (exit `139`).
- **AGPL-3.0 license boundary ([ADR-0001](adr/0001-ultralytics-yolo26-agpl.md)):** Ultralytics YOLO26 (`ultralytics>=8.4.0,<8.5.0`) is licensed under AGPL-3.0 alongside this repository's GPL-3.0 `LICENSE`. Open-source research use is compliant; any closed-source commercial product or network-served deployment integrating Ultralytics code or trained weights requires either AGPL-3.0 source disclosure or a commercial Ultralytics Enterprise License.

# AGENTS.md — Unitree G1 Development Environment

Containerised **ROS 2 Humble** workspace (Ubuntu 22.04, `linux/amd64` and `linux/arm64`) for the **Unitree G1 edu+** humanoid (29-DOF body + 14-DOF Dex3-1 hands):
- `src/g1_cognitive_nodes` (`ament_python`): bridges `/lowstate` (`unitree_hg/msg/LowState`) to `/joint_states`, launches `robot_state_publisher` + `rviz2`, and hosts high-level cognitive logic.
- `src/g1_control_nodes` (`ament_cmake`): C++17 scaffold for low-level joint control.
- `src/g1_perception_nodes` (`ament_python`): portable 2D **Item** detection node (`/camera/d435/color/image_raw` → `/perception/detections` & `/perception/annotated_image`) plus dataset extraction/preparation helpers.

## Execution & Containers

All ROS 2 builds, tests, and nodes run inside Docker:

- **Platform split:** Run interactive GUI (`rviz2`/X11) and live robot DDS on **Linux hosts only** via `g1-dev-linux`. **macOS** (and Linux hosts without X11 or the G1 Ethernet NIC) supports code editing, multi-arch image builds, and headless builds/tests via `g1-dev-headless` (`G1_HEADLESS=1`, `CYCLONEDDS_URI` unset).
- **One-shot commands:** Prefix `docker exec` invocations with `/usr/local/bin/g1-entrypoint.sh` so non-interactive shells source the full overlay stack (`/opt/ros/humble` → `/opt/unitree_ws` → `/opt/livox_ws` → `/opt/g1_ws` → `/workspace/install`) and export `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`. Local `/workspace/install` builds override the image-baked `/opt/g1_ws`.

```bash
# Headless build & test (macOS or Linux)
docker compose up -d g1-dev-headless
docker exec g1_dev_headless /usr/local/bin/g1-entrypoint.sh colcon build --symlink-install
docker exec g1_dev_headless /usr/local/bin/g1-entrypoint.sh colcon test
docker exec g1_dev_headless /usr/local/bin/g1-entrypoint.sh colcon test-result --verbose
docker exec g1_dev_headless /usr/local/bin/g1-entrypoint.sh python3 -m pytest src/g1_cognitive_nodes/test/ -v

# Rebuild dev images
docker compose build g1-dev-headless   # Host arch (or g1-dev-linux on Linux)
docker buildx build --platform linux/arm64 --load -t g1-humble-dev:arm64 -f .devcontainer/Dockerfile .
```

### Runtime Invariants

- **`HOME` and `ROS_LOG_DIR`:** Set `HOME=/workspace` (or `/tmp`) and `ROS_LOG_DIR=/tmp` in every container or custom runner; `rclpy`/`rclcpp` segfaults (exit 139) if `HOME` resolves to `/`.
- **CycloneDDS `0.10.x`:** Keep `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp` and `/opt/cyclonedds/lib:/usr/local/lib` on `LD_LIBRARY_PATH` for wire compatibility with the G1's CycloneDDS `0.10.2`. Run `ros2 daemon stop` inside the container after editing CycloneDDS XML.
- **Livox Mid-360 auto-start:** `g1-dev-linux` (and `g1_telemetry_listener`) starts the `livox_driver` Compose service (`g1_livox_driver`) automatically, so `g1_sim_visualisation.launch.py` defaults to `enable_livox:=false`. Pass `enable_livox:=true` only when launching standalone.
- **NumPy `<2`:** Keep `numpy<2` pinned whenever modifying Python dependencies (`unitree_sdk2_python` requires NumPy 1.x).
- **Pytest invocation:** Run `python3 -m pytest` (the bare `pytest` script is absent from container `PATH`).

## Code & Workflow Conventions

- **Python (`g1_cognitive_nodes`):** Format with Black; pass `ament_flake8` and `ament_pep257` docstrings on non-test modules (enforced by `colcon test`). Specify QoS profiles explicitly (`/lowstate` uses `qos_profile_sensor_data` / `BEST_EFFORT`; `/joint_states` uses `RELIABLE` depth 10). Keep `JointState` names aligned with `g1_29dof_with_hand_rev_1_0.urdf`: 29 body joints (`motor_state[:29]` in hardware index order) followed by 14 Dex3-1 hand joints (currently zero-filled). Register nodes under `console_scripts` in `setup.py` and write launch files in Python (`launch/*launch.py`).
- **C++ (`g1_control_nodes`):** Use C++17, `#pragma once` headers, and modern CMake targets (`rclcpp::rclcpp`). Compile node logic into a library linked by both the executable and `ament_add_gtest()` tests; keep `ament_lint_auto` (`ament_lint_common`) green.
- **Git:** Work directly on `main` unless asked for a branch.

## Reference Pointers

- **Domain model & ADRs** ([`docs/agents/domain.md`](docs/agents/domain.md)): Read before exploring unfamiliar domain concepts, naming domain terms, or proposing architectural decisions that could conflict with an ADR.
- **Linux host & robot DDS setup** ([`README.md`](README.md)): Read when configuring X11 display forwarding, static IPv4 (`192.168.123.222/24` on `enx6c6e072266fc`), or CycloneDDS robot connectivity (`config/cyclonedds_linux.xml`).
- **G1 PC2 RealSense D435i** ([`docker/pc2-realsense/README.md`](docker/pc2-realsense/README.md)): Read when building or deploying the onboard `linux/arm64` camera container (`192.168.123.164`), stopping `video_hub_pc4`, or fixing RViz2 TF timestamp drops (`chrony` sync).
- **Custom Item recognition runbook** ([`docs/item-recognition-yolo26.md`](docs/item-recognition-yolo26.md)): Read when collecting training frames, annotating in X-AnyLabeling, validating/splitting datasets, training `yolo26s` (CUDA/ROCm/HPC), verifying via rosbag replay, or relocating inference to the laptop.
- **G1 PC2 & workstation YOLO26 containers** ([`docker/pc2-yolo/README.md`](docker/pc2-yolo/README.md)): Read when building or deploying `g1-pc2-yolo:arm64` (`L4T R35.3.1`), exporting TensorRT FP16 engines on PC2, or running workstation `cpu`/`cuda`/`rocm` inference containers.

## Agent skills

### Issue tracker

GitHub Issues on `cjwalmsley/annabell` via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Five canonical triage roles (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout (`GLOSSARY.md` and `docs/adr/` at the repo root). See `docs/agents/domain.md`.

# Recording & Reconstructing Scenes and Items (MuJoCo & MoveIt 2)

End-to-end CLI workflow for recording the physical Unitree G1 workstation and pickable items, reconstructing them on the host, and loading the scene in **MuJoCo** and **MoveIt 2**.

> **Paths:** Host `captures/<scene>` maps directly to `/workspace/captures/<scene>` inside `g1_dev_linux`. Each command below is labeled with where it runs (**Linux host** or **`g1_dev_linux` container**).

---

## Prerequisites (One-Time Setup)

Run on the **Linux host** from the repository root (see [README.md](../README.md) for X11 forwarding and Ethernet setup):

1. Export the G1 URDF, MJCF, and meshes to `assets/g1_description/`:
   ```bash
   ./scripts/export_g1_assets.sh
   ```
2. Provision the Python 3.12 host virtual environment (installs `reconstruct-scene`, `reconstruct-item`, `preview-scene`, `export-scene`, and `run_mujoco_scene`):
   ```bash
   ./scripts/setup_host_venv.sh
   source .venv-host/bin/activate
   ```
3. Start `g1-dev-linux` (which also starts `g1_livox_driver`) and build the ROS 2 packages if `src/` changed:
   ```bash
   docker compose up -d g1-dev-linux
   docker exec g1_dev_linux /usr/local/bin/g1-entrypoint.sh colcon build --symlink-install
   ```

---

## Step 1 — Start Robot Sensors & Telemetry

1. **Start RealSense D435i on G1 PC2** (run from the **Linux host**; stops `video_hub_pc4` and launches `/camera/d435` at `848x480x15` with `high_density` preset, `hole_filling_filter`, and `150` mW laser power):
   ```bash
   ./docker/pc2-realsense/start_realsense.sh --no-logs
   ```
   *(Optional: override depth quality or exposure via `--visual-preset`, `--laser-power`, `--depth-exposure`, `--color-exposure`; see [docker/pc2-realsense/README.md](../docker/pc2-realsense/README.md).)*

2. **Start G1 telemetry & TF (`g1_dev_linux`, Terminal A)** — publishes `/joint_states`, `/tf`, and `/tf_static` and opens RViz2:
   ```bash
   docker exec -it g1_dev_linux bash
   ```

   ```bash
   ros2 launch g1_cognitive_nodes g1_sim_visualisation.launch.py
   ```

3. *(Optional)* Verify topics in a second **`g1_dev_linux`** shell:
   ```bash
   docker exec g1_dev_linux /usr/local/bin/g1-entrypoint.sh \
     ros2 topic list | grep -E 'joint_states|livox|d435'
   ```

---

## Step 2 — Record & Reconstruct the Empty Scene

Keep the G1 standing still in front of an **empty** conveyor belt.

1. **Record the static bag (`g1_dev_linux`, Terminal B)** — writes `/workspace/captures/lab_belt/bags/static_<YYYYMMDD_HHMMSS>`:
   ```bash
   docker exec -it g1_dev_linux bash
   ```
   
   ```bash
   ros2 launch g1_scene_capture record_workstation.launch.py \
     scene_name:=lab_belt mode:=static duration_sec:=10.0
   ```

2. **Extract a ROS-free bundle (`g1_dev_linux`, Terminal B)** — replace `<TIMESTAMP>` with the recorded bag timestamp:
   ```bash
   ros2 run g1_scene_capture extract_capture \
     --bag /workspace/captures/lab_belt/bags/static_<TIMESTAMP> \
     --output /workspace/captures/lab_belt/raw_static \
     --mode static \
     --scene-name lab_belt
   ```



3. **Reconstruct the scene (Linux host, `.venv-host`)** — runs FK self-filtering, Mid-360 + D435i fusion, floor grounding, conveyor belt fitting, and static obstacle meshing/CoACD:

   ```bash
   # set the permissions on the host machine as the data was captured as root in Docker
   sudo chown -R "$USER:$USER" captures/lab_belt
   ```

   ```bash
   source .venv-host/bin/activate
   reconstruct-scene \
     --capture captures/lab_belt/raw_static \
     --output captures/lab_belt \
     --scene-name lab_belt \
     --preview
   ```
   - Omit `--preview` for headless runs, or inspect any time with `preview-scene captures/lab_belt`.
   - Useful optional flags: `--roi X_MIN X_MAX Y_MIN Y_MAX Z_MIN Z_MAX`, `--belt-thickness 0.05`, `--belt-speed 0.10`, `--obstacle-max-range 4.0`.
   - You can refine `conveyor_belt` dimensions, `belt_travel_axis`, or `belt_speed_mps` in `captures/lab_belt/scene_meta.yaml` before exporting.

---

## Step 3 — Record & Reconstruct One or More Items

Keep the robot in the **same standing pose** and place **one item at a time** on the belt (`reconstruct-item` segments one primary cluster per capture and adds it to `scene_meta.yaml`).

1. **Record the item bag (`g1_dev_linux`, Terminal B)** — writes `/workspace/captures/lab_belt/bags/item_red_cup_<YYYYMMDD_HHMMSS>`:
   ```bash
   ros2 launch g1_scene_capture record_workstation.launch.py \
     scene_name:=lab_belt mode:=item item_name:=red_cup duration_sec:=8.0
   ```

2. **Extract the item bundle (`g1_dev_linux`, Terminal B)**:
   ```bash
   ros2 run g1_scene_capture extract_capture \
     --bag /workspace/captures/lab_belt/bags/item_red_cup_<TIMESTAMP> \
     --output /workspace/captures/lab_belt/raw_items/red_cup \
     --mode item \
     --scene-name lab_belt \
     --item-name red_cup
   ```

3. **Reconstruct and catalog the item (Linux host, `.venv-host`)**:
   ```bash
   reconstruct-item \
     --capture captures/lab_belt/raw_items/red_cup \
     --scene captures/lab_belt \
     --item-name red_cup \
     --mass 0.25
   ```

### Optional Item Flags (Glossy/Thin or Primitive Items)

- `--empty-belt-capture captures/lab_belt/raw_static` — RGB-D silhouette completion against the empty-belt capture to recover depth-dropped or collapsed regions.
- `--shape-fit cylinder` or `--shape-fit box` (default: `freeform`) — analytic primitive fitting instead of freeform voxel meshing.
- Additional tuning flags: `--voxel-size 0.005`, `--belt-z-margin 0.015`, `--no-local-belt-plane`.

Example combining silhouette completion and cylinder fitting:

```bash
reconstruct-item \
  --capture captures/lab_belt/raw_items/red_cup \
  --scene captures/lab_belt \
  --item-name red_cup \
  --empty-belt-capture captures/lab_belt/raw_static \
  --shape-fit cylinder \
  --mass 0.25
```

### Adding More Items

Swap the item on the belt and repeat the three commands above with a new `--item-name` (for example, `blue_box`).
- **Naming rules:** match `^[A-Za-z0-9][A-Za-z0-9_-]*$` and avoid `floor`, `conveyor_belt`, and `static_obstacle_*`. Re-running with an existing `--item-name` overwrites that entry.
- **Adjusting poses/properties:** edit `resting_pose`, `mass_kg`, `friction`, `color_rgba`, or `enabled` under `items:` in `captures/lab_belt/scene_meta.yaml` (e.g., to offset items recorded at the same belt spot so they do not overlap when spawned together).

---

## Step 4 — Export for MuJoCo and MoveIt 2

Run on the **Linux host** (`.venv-host`):

```bash
export-scene captures/lab_belt --target all
```

- Outputs `captures/lab_belt/mujoco/scene.xml` and `captures/lab_belt/moveit/scene.yaml`.
- Optional flags: `--target mujoco` or `--target moveit`, `--items red_cup blue_box` (subset), `--no-items` (empty scene).
- Re-run `export-scene` after adding items or editing `scene_meta.yaml`.

---

## Step 5 — Recreate & Run in MuJoCo

Run on the **Linux host** (`.venv-host`):

```bash
# Interactive MuJoCo viewer (upper-body G1, moving belt, static obstacles, and items)
run_mujoco_scene captures/lab_belt

# Override conveyor belt speed (m/s)
run_mujoco_scene captures/lab_belt --belt-speed 0.15

# Headless rollout + simulated D435i RGB-D render (writes rgb.png and depth_m.npy)
run_mujoco_scene captures/lab_belt \
  --headless --duration 2.0 --save-rgbd captures/lab_belt/mujoco_rgbd
```

---

## Step 6 — Recreate & Plan in MoveIt 2 (RViz2)

Stop `g1_sim_visualisation.launch.py` in Terminal A first so there are no duplicate `/joint_states` or `robot_state_publisher` nodes.

Run inside **`g1_dev_linux`** (works both connected to the robot and offline — automatically falls back to `ROS_LOCALHOST_ONLY=1` when the robot NIC is down):

```bash
docker exec -it g1_dev_linux bash
ros2 launch g1_moveit_config g1_moveit.launch.py scene:=lab_belt
```

This initializes the G1 to its captured standing pose, broadcasts the grounded `world -> pelvis` TF, publishes the floor, conveyor belt, static obstacles, and cataloged items to `/planning_scene`, and opens RViz2 with the MoveIt MotionPlanning panel.

- Optional launch arguments: `scenes_root:=/workspace/captures` (default), explicit bundle/scene path (`scene:=/workspace/captures/lab_belt`), or `use_rviz:=false` for headless MoveIt 2.

---

## Capture Directory Layout

```text
captures/lab_belt/
├── bags/                    # Raw ROS 2 bags (static_*, item_*)
├── raw_static/              # Extracted ROS-free static capture bundle
├── raw_items/<item>/        # Extracted ROS-free item capture bundles
├── scene_meta.yaml          # Grounding, belt fit, standing joints, item catalog
├── fused_world.ply          # Grounded Mid-360 + D435i world point cloud
├── meshes/                  # Static obstacle visual OBJ + CoACD collision hulls
├── items/<item>/meshes/     # Item visual OBJ + CoACD collision hulls (OBJ/STL)
├── mujoco/scene.xml         # Exported MuJoCo workstation + robot + items
└── moveit/scene.yaml        # Exported MoveIt 2 PlanningScene bundle + STLs
```

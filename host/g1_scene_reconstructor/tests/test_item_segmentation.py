"""End-to-end host tests for pickable item segmentation and catalog export."""

import math
from pathlib import Path

import mujoco
import numpy as np
import open3d as o3d
import pytest
from scipy.spatial.transform import Rotation
import trimesh
import yaml

from tests.fixtures import (
    create_synthetic_item_raw_capture,
    create_synthetic_raw_capture,
)


def _build_static_scene(tmp_path: Path, name: str = "cell") -> Path:
    from g1_scene_reconstructor.pipeline import reconstruct_scene
    from g1_scene_reconstructor.types import ReconstructionConfig

    capture_dir, _ = create_synthetic_raw_capture(
        tmp_path / f"raw_static_{name}",
        pelvis_pitch_deg=2.0,
        pelvis_roll_deg=-1.5,
        belt_center_xy=(0.65, 0.05),
        belt_top_z=0.82,
        belt_length=1.20,
        belt_width=0.45,
        belt_yaw_deg=78.0,
        include_self_returns=True,
        include_obstacles=True,
        volumetric_obstacles=True,
    )
    scene_dir = tmp_path / f"scene_{name}"
    reconstruct_scene(
        capture_dir,
        scene_dir,
        ReconstructionConfig(),
        scene_name=f"{name}_cell",
    )
    return scene_dir


def test_reconstruct_item_segments_meshes_and_updates_scene_meta(tmp_path: Path):
    """reconstruct-item isolates item into watertight visual + CoACD hulls."""
    from g1_scene_reconstructor.cli import reconstruct_item_main
    from g1_scene_reconstructor.io import load_scene_meta

    scene_dir = _build_static_scene(tmp_path, name="bread")
    meta_before = load_scene_meta(scene_dir / "scene_meta.yaml")

    item_capture_dir, item_gt = create_synthetic_item_raw_capture(
        tmp_path / "raw_item_bread",
        item_name="bread_roll",
        item_size_xyz=(0.14, 0.09, 0.07),
        item_offset_belt_xy=(0.04, -0.02),
        item_rgb=(230, 95, 35),
        pelvis_pitch_deg=2.0,
        pelvis_roll_deg=-1.5,
        belt_center_xy=(0.65, 0.05),
        belt_top_z=0.82,
        belt_length=1.20,
        belt_width=0.45,
        belt_yaw_deg=78.0,
    )

    rc = reconstruct_item_main(
        [
            "--capture",
            str(item_capture_dir),
            "--scene",
            str(scene_dir),
        ]
    )
    assert rc == 0

    meta_after = load_scene_meta(scene_dir / "scene_meta.yaml")
    assert np.allclose(meta_after.T_world_pelvis, meta_before.T_world_pelvis, atol=1e-7)
    assert meta_after.conveyor_belt.size_xyz == meta_before.conveyor_belt.size_xyz
    assert "bread_roll" in meta_after.items

    entry = meta_after.items["bread_roll"]
    assert entry.name == "bread_roll"
    assert entry.enabled is True
    assert entry.mass_kg > 0.0

    # Visual mesh exists, is watertight, has positive volume, and carries item RGB.
    vis_path = scene_dir / entry.visual_mesh
    assert vis_path.is_file()
    vis_tm = trimesh.load(str(vis_path), force="mesh")
    assert isinstance(vis_tm, trimesh.Trimesh)
    assert vis_tm.is_watertight
    assert float(vis_tm.volume) > 1e-5

    vis_o3d = o3d.io.read_triangle_mesh(str(vis_path))
    assert vis_o3d.has_vertex_colors()
    mean_rgb = np.mean(np.asarray(vis_o3d.vertex_colors), axis=0)
    expected_rgb = np.array(item_gt.item_rgb, dtype=np.float64) / 255.0
    assert np.allclose(mean_rgb, expected_rgb, atol=0.15)
    assert np.allclose(entry.color_rgba[:3], mean_rgb, atol=0.05)

    # CoACD collision hulls exist in both OBJ and STL formats and are convex watertight.
    assert len(entry.collision_meshes_obj) >= 1
    assert len(entry.collision_meshes_stl) == len(entry.collision_meshes_obj)
    for obj_rel, stl_rel in zip(entry.collision_meshes_obj, entry.collision_meshes_stl):
        obj_p = scene_dir / obj_rel
        stl_p = scene_dir / stl_rel
        assert obj_p.is_file() and obj_p.suffix == ".obj"
        assert stl_p.is_file() and stl_p.suffix == ".stl"
        for p in (obj_p, stl_p):
            hull = trimesh.load(str(p), force="mesh")
            assert isinstance(hull, trimesh.Trimesh)
            assert hull.is_watertight
            assert hull.is_convex
            assert float(hull.volume) > 0.0

    # Resting pose places item centered in XY near ground truth and flush on belt top.
    pos = np.asarray(entry.resting_pose.position, dtype=np.float64)
    assert np.linalg.norm(pos[:2] - item_gt.item_center_world[:2]) < 0.025
    assert np.allclose(entry.size_xyz, item_gt.item_size_xyz, atol=0.025)
    bottom_z = float(pos[2]) - 0.5 * float(entry.size_xyz[2])
    assert abs(bottom_z - meta_after.conveyor_belt.top_z_world) < 0.01

    rot_item = Rotation.from_quat(entry.resting_pose.orientation_xyzw).as_matrix()
    rot_err = Rotation.from_matrix(
        rot_item.T @ meta_after.conveyor_belt.T_world_belt[:3, :3]
    ).magnitude()
    assert rot_err < 1e-4


def test_reconstruct_item_supports_multiple_items_meta_path_and_reoverwrite(
    tmp_path: Path,
):
    """Passing scene_meta.yaml directly, adding a 2nd item, and overwriting works."""
    from g1_scene_reconstructor.cli import reconstruct_item_main
    from g1_scene_reconstructor.io import load_scene_meta

    scene_dir = _build_static_scene(tmp_path, name="multi")
    scene_meta_path = scene_dir / "scene_meta.yaml"

    cap_a, _ = create_synthetic_item_raw_capture(
        tmp_path / "raw_a",
        item_name="tray_a",
        item_size_xyz=(0.20, 0.14, 0.05),
        item_offset_belt_xy=(-0.05, 0.0),
        item_rgb=(60, 180, 90),
        pelvis_pitch_deg=2.0,
        pelvis_roll_deg=-1.5,
    )
    cap_b, _ = create_synthetic_item_raw_capture(
        tmp_path / "raw_b",
        item_name="package_b",
        item_size_xyz=(0.11, 0.11, 0.09),
        item_offset_belt_xy=(0.08, 0.03),
        item_rgb=(210, 180, 40),
        pelvis_pitch_deg=2.0,
        pelvis_roll_deg=-1.5,
    )

    assert (
        reconstruct_item_main(
            [
                "--capture",
                str(cap_a),
                "--scene",
                str(scene_meta_path),
            ]
        )
        == 0
    )
    assert (
        reconstruct_item_main(
            [
                "--capture",
                str(cap_b),
                "--scene",
                str(scene_dir),
                "--item-name",
                "parcel_b",
                "--mass",
                "0.42",
            ]
        )
        == 0
    )

    meta = load_scene_meta(scene_meta_path)
    assert set(meta.items.keys()) == {"tray_a", "parcel_b"}
    assert meta.items["parcel_b"].mass_kg == pytest.approx(0.42)

    # Plant a stale hull file inside tray_a collision dir, then re-run tray_a.
    stale_stl = scene_dir / "items" / "tray_a" / "meshes" / "collision" / "hull_999.stl"
    stale_stl.write_text("stale", encoding="utf-8")
    assert (
        reconstruct_item_main(
            [
                "--capture",
                str(cap_a),
                "--scene",
                str(scene_dir),
            ]
        )
        == 0
    )
    assert not stale_stl.exists()


def test_reconstruct_item_rejects_empty_belt_and_invalid_names(tmp_path: Path):
    """Empty item scan and invalid/reserved item names fail loudly."""
    from g1_scene_reconstructor.item_segmentation import reconstruct_item

    scene_dir = _build_static_scene(tmp_path, name="invalid")
    empty_cap, _ = create_synthetic_item_raw_capture(
        tmp_path / "raw_empty",
        item_name="ghost",
        empty_item=True,
        include_stray_noise=True,
        pelvis_pitch_deg=2.0,
        pelvis_roll_deg=-1.5,
    )

    with pytest.raises(ValueError, match="No item"):
        reconstruct_item(empty_cap, scene_dir)

    valid_cap, _ = create_synthetic_item_raw_capture(
        tmp_path / "raw_valid",
        item_name="box",
        pelvis_pitch_deg=2.0,
        pelvis_roll_deg=-1.5,
    )
    for bad_name in ("../escape", "floor", "conveyor_belt", "bad name"):
        with pytest.raises(ValueError):
            reconstruct_item(valid_cap, scene_dir, item_name=bad_name)


def test_export_scene_spawns_items_transports_on_belt_and_renders_rgbd(
    tmp_path: Path,
):
    """export-scene spawns item bodies, steps belt transport, and renders RGB-D."""
    from g1_scene_reconstructor.cli import export_scene_main, reconstruct_item_main
    from g1_scene_reconstructor.io import load_scene_meta
    from g1_scene_reconstructor.mujoco_runner import MujocoSceneRunner

    scene_dir = _build_static_scene(tmp_path, name="mj_item")
    item_cap, item_gt = create_synthetic_item_raw_capture(
        tmp_path / "raw_mj_item",
        item_name="bread_roll",
        item_size_xyz=(0.14, 0.09, 0.07),
        item_offset_belt_xy=(0.0, 0.0),
        item_rgb=(230, 60, 30),
        pelvis_pitch_deg=2.0,
        pelvis_roll_deg=-1.5,
        belt_center_xy=(0.65, 0.05),
        belt_top_z=0.82,
        belt_length=1.20,
        belt_width=0.45,
        belt_yaw_deg=78.0,
    )
    assert (
        reconstruct_item_main(
            [
                "--capture",
                str(item_cap),
                "--scene",
                str(scene_dir),
                "--mass",
                "0.32",
            ]
        )
        == 0
    )

    # First render baseline scene without items (--no-items).
    assert export_scene_main(["--scene", str(scene_dir), "--no-items"]) == 0
    with MujocoSceneRunner(scene_dir) as baseline_runner:
        assert (
            mujoco.mj_name2id(
                baseline_runner.model, mujoco.mjtObj.mjOBJ_BODY, "item_bread_roll"
            )
            < 0
        )
        baseline_frame = baseline_runner.render_rgbd()

    # Now export with the cataloged item spawned.
    assert export_scene_main(["--scene", str(scene_dir), "--items", "bread_roll"]) == 0
    meta = load_scene_meta(scene_dir / "scene_meta.yaml")
    entry = meta.items["bread_roll"]

    with MujocoSceneRunner(scene_dir) as runner:
        model = runner.model
        data = runner.data
        assert len(model.key_qpos[0]) == model.nq

        item_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "item_bread_roll")
        assert item_bid >= 0
        assert float(model.body_mass[item_bid]) == pytest.approx(0.32, rel=1e-4)

        vis_gid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "item_bread_roll_visual"
        )
        assert vis_gid >= 0
        assert model.geom_group[vis_gid] == 1
        assert model.geom_contype[vis_gid] == 0
        assert model.geom_conaffinity[vis_gid] == 0

        for idx in range(len(entry.collision_meshes_stl)):
            col_gid = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_GEOM, f"item_bread_roll_col_{idx:03d}"
            )
            assert col_gid >= 0
            assert model.geom_group[col_gid] == 3
            assert model.geom_contype[col_gid] > 0

        # Render 848x480 d435_color RGB-D and verify item is visible vs baseline.
        item_frame = runner.render_rgbd()
        assert item_frame.rgb.shape == (480, 848, 3)
        assert item_frame.depth_m.shape == (480, 848)
        depth_diff = baseline_frame.depth_m - item_frame.depth_m
        closer_mask = depth_diff > 0.02
        assert int(np.sum(closer_mask)) > 150
        # Visible item pixels should reflect the reddish item color more than baseline.
        item_redness = item_frame.rgb[closer_mask, 0].astype(
            np.float32
        ) - item_frame.rgb[closer_mask, 2].astype(np.float32)
        base_redness = baseline_frame.rgb[closer_mask, 0].astype(
            np.float32
        ) - baseline_frame.rgb[closer_mask, 2].astype(np.float32)
        assert float(np.mean(item_redness)) > float(np.mean(base_redness)) + 20.0

        # Step headless simulation: G1 stays upright, item moves smoothly on belt.
        pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        pelvis_init = data.xpos[pelvis_id].copy()

        runner.step_duration(0.25)
        pos_start = data.xpos[item_bid].copy()
        t_start = float(data.time)

        runner.step_duration(1.25)
        pos_end = data.xpos[item_bid].copy()
        t_end = float(data.time)

        assert np.all(np.isfinite(data.qpos))
        assert np.all(np.isfinite(data.qvel))
        assert np.allclose(data.xpos[pelvis_id], pelvis_init, atol=1e-6)

        disp = pos_end - pos_start
        dt = t_end - t_start
        xy_disp = disp[:2]
        dist = float(np.linalg.norm(xy_disp))
        measured_speed = dist / dt
        expected_speed = float(meta.conveyor_belt.belt_speed_mps)
        assert abs(measured_speed - abs(expected_speed)) < 0.02

        belt_axis = np.asarray(
            meta.conveyor_belt.belt_travel_axis[:2], dtype=np.float64
        )
        expected_dir = belt_axis / float(np.linalg.norm(belt_axis))
        actual_dir = xy_disp / dist
        cos_ang = float(np.clip(np.dot(actual_dir, expected_dir), -1.0, 1.0))
        assert math.degrees(math.acos(cos_ang)) < 3.0

        expected_z = float(meta.conveyor_belt.top_z_world) + 0.5 * float(
            entry.size_xyz[2]
        )
        assert abs(float(pos_end[2]) - expected_z) < 0.015


def test_export_scene_respects_item_selection_and_scene_meta_edits(tmp_path: Path):
    """Editing enabled/mass_kg/resting_pose in scene_meta.yaml updates MuJoCo XML."""
    from g1_scene_reconstructor.cli import export_scene_main, reconstruct_item_main

    scene_dir = _build_static_scene(tmp_path, name="mj_edits")
    cap_a, _ = create_synthetic_item_raw_capture(
        tmp_path / "raw_edit_a",
        item_name="item_a",
        item_offset_belt_xy=(-0.05, 0.0),
        pelvis_pitch_deg=2.0,
        pelvis_roll_deg=-1.5,
    )
    cap_b, _ = create_synthetic_item_raw_capture(
        tmp_path / "raw_edit_b",
        item_name="item_b",
        item_offset_belt_xy=(0.08, 0.0),
        pelvis_pitch_deg=2.0,
        pelvis_roll_deg=-1.5,
    )
    assert (
        reconstruct_item_main(["--capture", str(cap_a), "--scene", str(scene_dir)]) == 0
    )
    assert (
        reconstruct_item_main(["--capture", str(cap_b), "--scene", str(scene_dir)]) == 0
    )

    meta_path = scene_dir / "scene_meta.yaml"
    with open(meta_path, "r", encoding="utf-8") as handle:
        raw_meta = yaml.safe_load(handle)

    raw_meta["items"]["item_a"]["enabled"] = False
    raw_meta["items"]["item_b"]["mass_kg"] = 0.75
    raw_meta["items"]["item_b"]["resting_pose"]["position"][0] += 0.05
    expected_pos = list(raw_meta["items"]["item_b"]["resting_pose"]["position"])
    with open(meta_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(raw_meta, handle, sort_keys=False)

    assert export_scene_main(["--scene", str(scene_dir), "--target", "mujoco"]) == 0
    model = mujoco.MjModel.from_xml_path(str(scene_dir / "mujoco" / "scene.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "item_item_a") < 0
    bid_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "item_item_b")
    assert bid_b >= 0
    assert float(model.body_mass[bid_b]) == pytest.approx(0.75, rel=1e-4)
    assert np.allclose(data.xpos[bid_b], expected_pos, atol=1e-4)

    # Explicit --items overrides enabled=False.
    assert (
        export_scene_main(
            ["--scene", str(scene_dir), "--target", "mujoco", "--items", "item_a"]
        )
        == 0
    )
    model_override = mujoco.MjModel.from_xml_path(
        str(scene_dir / "mujoco" / "scene.xml")
    )
    assert (
        mujoco.mj_name2id(model_override, mujoco.mjtObj.mjOBJ_BODY, "item_item_a") >= 0
    )
    assert (
        mujoco.mj_name2id(model_override, mujoco.mjtObj.mjOBJ_BODY, "item_item_b") < 0
    )


def test_validate_item_name_and_invalid_catalog_entries(tmp_path: Path):
    """validate_item_name and SceneMeta loading reject unsafe or reserved names."""
    from g1_scene_reconstructor.io import load_scene_meta, validate_item_name
    from g1_scene_reconstructor.types import ItemCatalogEntry, SceneMeta

    assert validate_item_name("bread_roll") == "bread_roll"
    assert validate_item_name("static_obstacle") == "static_obstacle"

    for bad_name in (
        "static_obstacle_000",
        "static_obstacle_custom",
        "static_obstacle_",
        "floor",
        "conveyor_belt",
        "../escape",
        "bad name",
        "",
    ):
        with pytest.raises(ValueError):
            validate_item_name(bad_name)

    base_entry_data = {
        "visual_mesh": "items/bread_roll/meshes/visual.obj",
        "collision_meshes_obj": ["items/bread_roll/meshes/collision/hull_000.obj"],
        "collision_meshes_stl": ["items/bread_roll/meshes/collision/hull_000.stl"],
        "resting_pose": {
            "position": [0.6, 0.0, 0.85],
            "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
        },
        "size_xyz": [0.1, 0.1, 0.06],
        "mass_kg": 0.25,
        "friction": [1.0, 0.005, 0.0001],
        "color_rgba": [0.8, 0.4, 0.2, 1.0],
        "enabled": True,
    }

    parsed_ok = ItemCatalogEntry.from_dict(
        "bread_roll", {**base_entry_data, "name": "bread_roll"}
    )
    assert parsed_ok.name == "bread_roll"

    for bad_key in ("../escape", "floor", "conveyor_belt", "static_obstacle_000"):
        with pytest.raises(ValueError):
            ItemCatalogEntry.from_dict(bad_key, base_entry_data)

    for bad_nested in ("../escape", "other_item"):
        with pytest.raises(ValueError):
            ItemCatalogEntry.from_dict(
                "bread_roll", {**base_entry_data, "name": bad_nested}
            )

    # Malformed or non-finite numeric fields must fail validation.
    for field_patch in (
        {"resting_pose": {"position": [0.6, float("nan"), 0.85]}},
        {"resting_pose": {"position": [0.6, 0.0], "orientation_xyzw": [0, 0, 0, 1]}},
        {"resting_pose": {"position": [0.6, 0.0, 0.85], "orientation_xyzw": [0, 0, 0]}},
        {"size_xyz": [0.1, -0.1, 0.06]},
        {"friction": [1.0, float("inf"), 0.0]},
        {"color_rgba": [0.5, 1.5, 0.2, 1.0]},
    ):
        with pytest.raises(ValueError):
            ItemCatalogEntry.from_dict("bread_roll", {**base_entry_data, **field_patch})

    # SceneMeta.from_dict rejects duplicate normalized keys and invalid keys.
    scene_dir = _build_static_scene(tmp_path, name="invalid_cat")
    meta_path = scene_dir / "scene_meta.yaml"
    with open(meta_path, "r", encoding="utf-8") as handle:
        raw_meta = yaml.safe_load(handle)

    raw_meta["items"] = {" bread_roll ": base_entry_data, "bread_roll": base_entry_data}
    with pytest.raises(ValueError, match="Duplicate"):
        SceneMeta.from_dict(raw_meta)

    raw_meta["items"] = {"static_obstacle_000": base_entry_data}
    with open(meta_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(raw_meta, handle, sort_keys=False)
    with pytest.raises(ValueError):
        load_scene_meta(meta_path)


def test_conveyor_belt_box_belt_top_frame_round_trip():
    """ConveyorBeltBox converts 1D, 2D, and empty points to/from belt-top frame."""
    from g1_scene_reconstructor.types import ConveyorBeltBox

    t_wb = np.eye(4, dtype=np.float64)
    t_wb[:3, :3] = Rotation.from_euler("z", 90.0, degrees=True).as_matrix()
    t_wb[:3, 3] = np.array([1.0, 2.0, 0.70], dtype=np.float64)
    belt = ConveyorBeltBox(
        T_world_belt=t_wb,
        size_xyz=(1.0, 0.4, 0.05),
        top_z_world=0.80,
        belt_travel_axis=[0.0, 1.0, 0.0],
        belt_speed_mps=0.10,
        inlier_count=100,
    )

    world_pts = np.array(
        [
            [1.0, 2.0, 0.80],
            [1.0, 2.1, 0.85],
            [1.2, 2.0, 0.78],
        ],
        dtype=np.float64,
    )
    expected_local = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.05],
            [0.0, -0.2, -0.02],
        ],
        dtype=np.float64,
    )

    local_2d = belt.world_to_belt_top(world_pts)
    assert local_2d.shape == (3, 3)
    assert np.allclose(local_2d, expected_local, atol=1e-7)

    roundtrip_2d = belt.belt_top_to_world(local_2d)
    assert roundtrip_2d.shape == (3, 3)
    assert np.allclose(roundtrip_2d, world_pts, atol=1e-7)

    local_1d = belt.world_to_belt_top(world_pts[1])
    assert local_1d.shape == (3,)
    assert np.allclose(local_1d, expected_local[1], atol=1e-7)

    roundtrip_1d = belt.belt_top_to_world(local_1d)
    assert roundtrip_1d.shape == (3,)
    assert np.allclose(roundtrip_1d, world_pts[1], atol=1e-7)

    empty = np.empty((0, 3), dtype=np.float64)
    assert belt.world_to_belt_top(empty).shape == (0, 3)
    assert belt.belt_top_to_world(empty).shape == (0, 3)


def test_segment_item_above_belt_in_memory_and_coacd_config():
    """segment_item_above_belt segments a colored item in memory using nested coacd."""
    from g1_scene_reconstructor import SegmentedItem, segment_item_above_belt
    from g1_scene_reconstructor.types import CoacdConfig, ItemReconstructionConfig
    from tests.fixtures import SyntheticBeltSpec

    default_cfg = ItemReconstructionConfig()
    assert default_cfg.coacd == CoacdConfig(
        input_max_triangles=2000,
        threshold=0.05,
        max_convex_hull=8,
        preprocess_resolution=40,
        max_ch_vertex=256,
        seed=42,
        min_hull_volume_m3=1e-8,
    )

    belt_rot = Rotation.from_euler("z", 78.0, degrees=True).as_matrix()
    belt_spec = SyntheticBeltSpec(
        center_world=np.array([0.65, 0.05, 0.82], dtype=np.float64),
        length=1.20,
        width=0.45,
        top_z=0.82,
        rotation=belt_rot,
    )
    belt = belt_spec.to_conveyor_belt_box()

    # Sample belt-top plane points and an item box resting on top of the belt.
    bx, by = np.meshgrid(np.linspace(-0.5, 0.5, 30), np.linspace(-0.2, 0.2, 16))
    belt_pts_local = np.column_stack([bx.ravel(), by.ravel(), np.zeros(bx.size)])
    belt_cols = np.tile(np.array([0.1, 0.1, 0.15]), (len(belt_pts_local), 1))

    item_size = np.array([0.14, 0.09, 0.07], dtype=np.float64)
    item_offset_xy = np.array([0.04, -0.02], dtype=np.float64)
    item_center_local = np.array(
        [item_offset_xy[0], item_offset_xy[1], 0.5 * item_size[2]]
    )
    ix = np.linspace(-0.5 * item_size[0], 0.5 * item_size[0], 24)
    iy = np.linspace(-0.5 * item_size[1], 0.5 * item_size[1], 16)
    iz = np.linspace(0.01, item_size[2], 12)
    grid_x, grid_y, grid_z = np.meshgrid(ix, iy, iz)
    item_pts_local = np.column_stack(
        [
            grid_x.ravel() + item_center_local[0],
            grid_y.ravel() + item_center_local[1],
            grid_z.ravel(),
        ]
    )
    expected_rgb = np.array([0.85, 0.30, 0.15], dtype=np.float64)
    item_cols = np.tile(expected_rgb, (len(item_pts_local), 1))

    belt_only_world = belt.belt_top_to_world(belt_pts_local)
    with pytest.raises(ValueError, match="No item"):
        segment_item_above_belt(belt_only_world, belt_cols, belt)

    all_world = belt.belt_top_to_world(np.vstack([belt_pts_local, item_pts_local]))
    all_cols = np.vstack([belt_cols, item_cols])

    cfg = ItemReconstructionConfig(
        coacd=CoacdConfig(
            input_max_triangles=1500,
            threshold=0.05,
            max_convex_hull=4,
            preprocess_resolution=32,
            max_ch_vertex=128,
            seed=42,
            min_hull_volume_m3=1e-8,
        )
    )
    segmented = segment_item_above_belt(all_world, all_cols, belt, config=cfg)
    assert isinstance(segmented, SegmentedItem)
    assert segmented.visual_is_watertight is True
    assert segmented.cropped_point_count >= segmented.cluster_point_count > 0
    assert segmented.candidate_cluster_count >= 1

    vis_tm = trimesh.Trimesh(
        vertices=np.asarray(segmented.visual_mesh.vertices, dtype=np.float64),
        faces=np.asarray(segmented.visual_mesh.triangles, dtype=np.int64),
        process=True,
    )
    assert vis_tm.is_watertight
    assert float(vis_tm.volume) > 1e-5
    assert np.allclose(segmented.color_rgba[:3], expected_rgb, atol=0.10)
    assert segmented.color_rgba[3] == 1.0

    assert 1 <= len(segmented.collision_hulls) <= 4
    for hull in segmented.collision_hulls:
        assert hull.is_watertight
        assert hull.is_convex
        assert float(hull.volume) > 0.0

    expected_world_xy = belt.belt_top_to_world(item_center_local)[:2]
    pos = np.asarray(segmented.resting_pose.position, dtype=np.float64)
    assert np.linalg.norm(pos[:2] - expected_world_xy) < 0.025
    assert np.allclose(segmented.size_xyz, item_size, atol=0.025)
    bottom_z = float(pos[2]) - 0.5 * float(segmented.size_xyz[2])
    assert abs(bottom_z - belt.top_z_world) < 0.01

    rot_item = Rotation.from_quat(segmented.resting_pose.orientation_xyzw).as_matrix()
    rot_err = Rotation.from_matrix(rot_item.T @ belt.T_world_belt[:3, :3]).magnitude()
    assert rot_err < 1e-4


def test_segment_item_above_belt_rejects_belt_bleedthrough_by_default():
    """Default belt_z_margin_m rejects noisy belt bleed-through up to 15 mm."""
    from g1_scene_reconstructor import segment_item_above_belt
    from tests.fixtures import SyntheticBeltSpec

    belt_rot = Rotation.from_euler("z", 78.0, degrees=True).as_matrix()
    belt = SyntheticBeltSpec(
        center_world=np.array([0.65, 0.05, 0.82], dtype=np.float64),
        length=1.20,
        width=0.45,
        top_z=0.82,
        rotation=belt_rot,
    ).to_conveyor_belt_box()

    # Dense belt cloud with noisy bleed-through up to z=0.012m (between 8mm and 15mm).
    bx, by = np.meshgrid(np.linspace(-0.5, 0.5, 50), np.linspace(-0.2, 0.2, 24))
    belt_base = np.column_stack([bx.ravel(), by.ravel(), np.zeros(bx.size)])
    belt_bleed = np.column_stack([bx.ravel(), by.ravel(), np.full(bx.size, 0.012)])
    belt_pts_local = np.vstack([belt_base, belt_bleed])
    belt_rgb = np.array([0.15, 0.15, 0.20], dtype=np.float64)
    belt_cols = np.tile(belt_rgb, (len(belt_pts_local), 1))

    belt_only_world = belt.belt_top_to_world(belt_pts_local)
    with pytest.raises(ValueError, match="No item"):
        segment_item_above_belt(belt_only_world, belt_cols, belt)

    # Densely sample (~2mm spacing) a yellow sponge on top of the noisy belt.
    sponge_size = (0.095, 0.065, 0.040)
    ix = np.arange(-0.5 * sponge_size[0], 0.5 * sponge_size[0] + 1e-9, 0.002)
    iy = np.arange(-0.5 * sponge_size[1], 0.5 * sponge_size[1] + 1e-9, 0.002)
    iz = np.arange(0.002, sponge_size[2] + 1e-9, 0.002)
    gx, gy, gz = np.meshgrid(ix, iy, iz)
    sponge_pts_local = np.column_stack(
        [gx.ravel() + 0.03, gy.ravel() - 0.01, gz.ravel()]
    )
    sponge_rgb = np.array([0.95, 0.85, 0.15], dtype=np.float64)
    sponge_cols = np.tile(sponge_rgb, (len(sponge_pts_local), 1))

    all_world = belt.belt_top_to_world(np.vstack([belt_pts_local, sponge_pts_local]))
    all_cols = np.vstack([belt_cols, sponge_cols])

    segmented = segment_item_above_belt(all_world, all_cols, belt)
    assert segmented.visual_is_watertight is True
    assert np.allclose(segmented.size_xyz, sponge_size, atol=0.012)
    assert np.allclose(segmented.color_rgba[:3], sponge_rgb, atol=0.10)


def test_segment_item_above_belt_fine_default_voxels_and_config_validation():
    """Default 5 mm voxels preserve ~4 cm sponge detail and reject invalid configs."""
    from g1_scene_reconstructor import segment_item_above_belt
    from g1_scene_reconstructor.types import ItemReconstructionConfig
    from tests.fixtures import SyntheticBeltSpec

    belt_rot = Rotation.from_euler("z", 78.0, degrees=True).as_matrix()
    belt = SyntheticBeltSpec(
        center_world=np.array([0.65, 0.05, 0.82], dtype=np.float64),
        length=1.20,
        width=0.45,
        top_z=0.82,
        rotation=belt_rot,
    ).to_conveyor_belt_box()

    bx, by = np.meshgrid(np.linspace(-0.5, 0.5, 30), np.linspace(-0.2, 0.2, 16))
    belt_pts_local = np.column_stack([bx.ravel(), by.ravel(), np.zeros(bx.size)])
    belt_cols = np.tile(np.array([0.1, 0.1, 0.15]), (len(belt_pts_local), 1))

    sponge_size = np.array([0.085, 0.055, 0.042], dtype=np.float64)
    ix = np.arange(-0.5 * sponge_size[0], 0.5 * sponge_size[0] + 1e-9, 0.002)
    iy = np.arange(-0.5 * sponge_size[1], 0.5 * sponge_size[1] + 1e-9, 0.002)
    iz = np.arange(0.002, sponge_size[2] + 1e-9, 0.002)
    gx, gy, gz = np.meshgrid(ix, iy, iz)
    sponge_pts_local = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    sponge_cols = np.tile(np.array([0.95, 0.85, 0.15]), (len(sponge_pts_local), 1))

    all_world = belt.belt_top_to_world(np.vstack([belt_pts_local, sponge_pts_local]))
    all_cols = np.vstack([belt_cols, sponge_cols])

    default_seg = segment_item_above_belt(all_world, all_cols, belt)
    coarse_seg = segment_item_above_belt(
        all_world,
        all_cols,
        belt,
        config=ItemReconstructionConfig(voxel_size_m=0.008),
    )

    vis_tm = trimesh.Trimesh(
        vertices=np.asarray(default_seg.visual_mesh.vertices, dtype=np.float64),
        faces=np.asarray(default_seg.visual_mesh.triangles, dtype=np.int64),
        process=True,
    )
    assert vis_tm.is_watertight
    assert len(vis_tm.split()) == 1
    assert np.allclose(default_seg.size_xyz, sponge_size, atol=0.006)
    assert len(default_seg.visual_mesh.triangles) > len(
        coarse_seg.visual_mesh.triangles
    )
    default_max_err = float(
        np.max(np.abs(np.asarray(default_seg.size_xyz) - sponge_size))
    )
    coarse_max_err = float(
        np.max(np.abs(np.asarray(coarse_seg.size_xyz) - sponge_size))
    )
    assert default_max_err < coarse_max_err

    for bad_voxel in (0.0, -0.005, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="voxel_size_m"):
            segment_item_above_belt(
                all_world,
                all_cols,
                belt,
                config=ItemReconstructionConfig(voxel_size_m=bad_voxel),
            )

    for bad_margin in (-0.001, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="belt_z_margin_m"):
            segment_item_above_belt(
                all_world,
                all_cols,
                belt,
                config=ItemReconstructionConfig(belt_z_margin_m=bad_margin),
            )


def test_reconstruct_item_cli_voxel_size_flag_and_fine_sponge_reconstruction(
    tmp_path: Path,
):
    """--voxel-size tunes item mesh resolution cleanly without fusion aliasing gaps."""
    from g1_scene_reconstructor.cli import reconstruct_item_main
    from g1_scene_reconstructor.io import load_scene_meta

    scene_dir = _build_static_scene(tmp_path, name="sponge")
    sponge_size = (0.085, 0.055, 0.042)
    sponge_cap, _ = create_synthetic_item_raw_capture(
        tmp_path / "raw_sponge",
        item_name="sponge",
        item_size_xyz=sponge_size,
        item_offset_belt_xy=(0.02, -0.01),
        item_rgb=(240, 210, 45),
        pelvis_pitch_deg=2.0,
        pelvis_roll_deg=-1.5,
    )

    assert (
        reconstruct_item_main(
            [
                "--capture",
                str(sponge_cap),
                "--scene",
                str(scene_dir),
                "--item-name",
                "sponge_coarse",
                "--voxel-size",
                "0.008",
            ]
        )
        == 0
    )
    assert (
        reconstruct_item_main(
            [
                "--capture",
                str(sponge_cap),
                "--scene",
                str(scene_dir),
                "--item-name",
                "sponge_default",
            ]
        )
        == 0
    )
    assert (
        reconstruct_item_main(
            [
                "--capture",
                str(sponge_cap),
                "--scene",
                str(scene_dir),
                "--item-name",
                "sponge_fine",
                "--voxel-size",
                "0.004",
            ]
        )
        == 0
    )

    meta = load_scene_meta(scene_dir / "scene_meta.yaml")
    meshes = {}
    for name in ("sponge_coarse", "sponge_default", "sponge_fine"):
        entry = meta.items[name]
        tm = trimesh.load(str(scene_dir / entry.visual_mesh), force="mesh")
        assert isinstance(tm, trimesh.Trimesh)
        assert tm.is_watertight
        assert float(tm.volume) > 0.0
        assert len(entry.collision_meshes_stl) >= 1
        for stl_rel in entry.collision_meshes_stl:
            hull = trimesh.load(str(scene_dir / stl_rel), force="mesh")
            assert isinstance(hull, trimesh.Trimesh)
            assert hull.is_watertight
            assert hull.is_convex
        meshes[name] = tm

    assert len(meshes["sponge_default"].split()) == 1
    assert len(meshes["sponge_fine"].split()) == 1
    assert (
        len(meshes["sponge_fine"].faces)
        > len(meshes["sponge_default"].faces)
        > len(meshes["sponge_coarse"].faces)
    )
    assert np.allclose(meta.items["sponge_default"].size_xyz, sponge_size, atol=0.012)
    assert np.allclose(meta.items["sponge_fine"].size_xyz, sponge_size, atol=0.012)

    for bad_args in (
        ["--voxel-size", "0"],
        ["--voxel-size", "-0.004"],
        ["--belt-z-margin", "-0.01"],
    ):
        with pytest.raises(ValueError):
            reconstruct_item_main(
                [
                    "--capture",
                    str(sponge_cap),
                    "--scene",
                    str(scene_dir),
                    *bad_args,
                ]
            )


def _make_sponge_points_and_colors(
    size_xyz: tuple[float, float, float] = (0.085, 0.055, 0.040),
    offset_xy: tuple[float, float] = (0.0, 0.0),
    z_min: float = 0.002,
    step: float = 0.002,
    rgb: tuple[float, float, float] = (0.95, 0.85, 0.15),
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a dense rectangular item point cloud on z >= z_min."""
    ix = np.arange(-0.5 * size_xyz[0], 0.5 * size_xyz[0] + 1e-9, step)
    iy = np.arange(-0.5 * size_xyz[1], 0.5 * size_xyz[1] + 1e-9, step)
    iz = np.arange(z_min, size_xyz[2] + 1e-9, step)
    gx, gy, gz = np.meshgrid(ix, iy, iz)
    pts = np.column_stack(
        [
            gx.ravel() + float(offset_xy[0]),
            gy.ravel() + float(offset_xy[1]),
            gz.ravel(),
        ]
    )
    cols = np.tile(np.array(rgb, dtype=np.float64), (len(pts), 1))
    return pts, cols


def _make_warped_belt_and_sponge(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    quad_coeff: float,
    slope_bias: float,
    item_dx: float,
    sponge_local: np.ndarray,
    sponge_cols: np.ndarray,
    belt_rgb: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a parabolic-warped belt cloud and locally tangent sponge cloud."""
    x_flat = x_grid.ravel()
    raw_z = quad_coeff * (x_flat / 0.55) ** 2 + slope_bias * (x_flat + 0.25)
    z_med = float(np.median(raw_z))
    belt_z = raw_z - z_med
    belt_pts = np.column_stack([x_flat, y_grid.ravel(), belt_z])
    belt_cols = np.tile(np.array(belt_rgb, dtype=np.float64), (len(belt_pts), 1))

    item_dz = float(
        quad_coeff * (item_dx / 0.55) ** 2 + slope_bias * (item_dx + 0.25) - z_med
    )
    item_slope = 2.0 * quad_coeff * item_dx / (0.55**2) + slope_bias
    item_rot = Rotation.from_euler("y", -math.atan(item_slope)).as_matrix()
    sponge_pts = sponge_local @ item_rot.T + np.array([item_dx, 0.0, item_dz])
    return belt_pts, belt_cols, sponge_pts, sponge_cols


def test_segment_item_above_tilted_and_warped_belt_recovers_small_item():
    """Local belt-plane fitting handles ~5 deg tilt and gentle warp without bleed."""
    from g1_scene_reconstructor import LocalBeltPlaneConfig, segment_item_above_belt
    from g1_scene_reconstructor.types import ItemReconstructionConfig
    from tests.fixtures import SyntheticBeltSpec

    belt_rot = Rotation.from_euler("z", 78.0, degrees=True).as_matrix()
    belt = SyntheticBeltSpec(
        center_world=np.array([0.65, 0.05, 0.82], dtype=np.float64),
        length=1.20,
        width=0.45,
        top_z=0.82,
        rotation=belt_rot,
    ).to_conveyor_belt_box()

    # ~5 deg residual belt slope in belt_top frame (across X and Y).
    tilt_rot = Rotation.from_euler("xy", [3.0, -4.0], degrees=True).as_matrix()
    expected_tilt_deg = math.degrees(
        math.acos(np.clip(float(tilt_rot[2, 2]), -1.0, 1.0))
    )
    assert expected_tilt_deg == pytest.approx(5.0, abs=0.1)

    bx, by = np.meshgrid(np.linspace(-0.55, 0.55, 56), np.linspace(-0.20, 0.20, 24))
    belt_flat = np.column_stack([bx.ravel(), by.ravel(), np.zeros(bx.size)])
    belt_tilted = belt_flat @ tilt_rot.T
    belt_rgb = np.array([0.12, 0.14, 0.18], dtype=np.float64)
    belt_cols = np.tile(belt_rgb, (len(belt_tilted), 1))

    # Tilted belt only -> zero belt bleed-through, must fail with "No item".
    tilted_belt_world = belt.belt_top_to_world(belt_tilted)
    with pytest.raises(ValueError, match="No item"):
        segment_item_above_belt(tilted_belt_world, belt_cols, belt)

    # Small ~4 cm item placed on the lower/near side of the 5 deg tilted belt.
    sponge_size = (0.085, 0.055, 0.040)
    sponge_offset = (-0.28, -0.06)
    sponge_rgb = (0.95, 0.85, 0.15)
    sponge_local, sponge_cols = _make_sponge_points_and_colors(
        size_xyz=sponge_size, offset_xy=sponge_offset, rgb=sponge_rgb
    )
    sponge_tilted = sponge_local @ tilt_rot.T

    all_world = belt.belt_top_to_world(np.vstack([belt_tilted, sponge_tilted]))
    all_cols = np.vstack([belt_cols, sponge_cols])

    for margin in (0.015, 0.008):
        cfg = ItemReconstructionConfig(
            belt_z_margin_m=margin,
            local_belt_plane=LocalBeltPlaneConfig(),
        )
        seg = segment_item_above_belt(all_world, all_cols, belt, config=cfg)
        assert seg.local_belt_plane.used is True
        assert seg.local_belt_plane.tilt_deg == pytest.approx(
            expected_tilt_deg, abs=0.35
        )
        assert seg.local_belt_plane.inlier_count >= 50
        assert seg.visual_is_watertight is True

        vis_tm = trimesh.Trimesh(
            vertices=np.asarray(seg.visual_mesh.vertices, dtype=np.float64),
            faces=np.asarray(seg.visual_mesh.triangles, dtype=np.int64),
            process=True,
        )
        assert vis_tm.is_watertight
        assert len(vis_tm.split()) == 1
        assert np.allclose(seg.color_rgba[:3], sponge_rgb, atol=0.10)
        assert np.allclose(seg.size_xyz, sponge_size, atol=0.008)

        expected_center_local = (
            np.array(
                [sponge_offset[0], sponge_offset[1], 0.5 * sponge_size[2]],
                dtype=np.float64,
            )
            @ tilt_rot.T
        )
        expected_world_xy = belt.belt_top_to_world(expected_center_local)[:2]
        pos = np.asarray(seg.resting_pose.position, dtype=np.float64)
        assert np.linalg.norm(pos[:2] - expected_world_xy) < 0.012
        bottom_z = float(pos[2]) - 0.5 * float(seg.size_xyz[2])
        assert abs(bottom_z - belt.top_z_world) < 0.001

        rot_item = Rotation.from_quat(seg.resting_pose.orientation_xyzw).as_matrix()
        rot_err = Rotation.from_matrix(
            rot_item.T @ belt.T_world_belt[:3, :3]
        ).magnitude()
        assert rot_err < 1e-4

    # Gently warped/bowed belt where far ends curve up by +20 mm while local patch
    # under the item has ~4 deg slope.
    local_dx = -0.25
    sponge_w_local, sponge_w_cols = _make_sponge_points_and_colors(
        size_xyz=sponge_size, offset_xy=(0.0, 0.0), rgb=sponge_rgb
    )
    belt_warped, _, sponge_warped, _ = _make_warped_belt_and_sponge(
        bx,
        by,
        quad_coeff=0.020,
        slope_bias=0.070,
        item_dx=local_dx,
        sponge_local=sponge_w_local,
        sponge_cols=sponge_w_cols,
        belt_rgb=(0.12, 0.14, 0.18),
    )

    warped_world = belt.belt_top_to_world(np.vstack([belt_warped, sponge_warped]))
    warped_cols = np.vstack([belt_cols, sponge_w_cols])
    seg_warped = segment_item_above_belt(
        warped_world,
        warped_cols,
        belt,
        config=ItemReconstructionConfig(belt_z_margin_m=0.008),
    )
    assert seg_warped.local_belt_plane.used is True
    assert seg_warped.visual_is_watertight is True
    assert np.allclose(seg_warped.color_rgba[:3], sponge_rgb, atol=0.10)
    assert np.allclose(seg_warped.size_xyz, sponge_size, atol=0.010)

    # Gently bowed belt (18 mm symmetric quadratic bow) where coarse plane fits,
    # while a curved belt end rises above belt_z_margin_m with MORE points than the
    # small sponge, forcing multi-cluster probing beyond coarse_ranked[0].
    dense_bx, dense_by = np.meshgrid(
        np.linspace(-0.55, 0.55, 340), np.linspace(-0.20, 0.20, 80)
    )
    dx_flat = dense_bx.ravel()
    bow_dx = -0.10
    dense_sponge_local, dense_sponge_cols = _make_sponge_points_and_colors(
        size_xyz=sponge_size, offset_xy=(0.0, 0.0), step=0.005, rgb=sponge_rgb
    )
    belt_bowed, belt_bowed_cols, sponge_bowed, _ = _make_warped_belt_and_sponge(
        dense_bx,
        dense_by,
        quad_coeff=0.018,
        slope_bias=0.0,
        item_dx=bow_dx,
        sponge_local=dense_sponge_local,
        sponge_cols=dense_sponge_cols,
        belt_rgb=(0.12, 0.14, 0.18),
    )
    assert int(np.sum((dx_flat > 0.35) & (belt_bowed[:, 2] > 0.008))) > len(
        sponge_bowed
    )

    seg_bowed = segment_item_above_belt(
        belt.belt_top_to_world(np.vstack([belt_bowed, sponge_bowed])),
        np.vstack([belt_bowed_cols, dense_sponge_cols]),
        belt,
        config=ItemReconstructionConfig(belt_z_margin_m=0.008),
    )
    assert seg_bowed.local_belt_plane.used is True
    assert seg_bowed.visual_is_watertight is True
    assert np.allclose(seg_bowed.color_rgba[:3], sponge_rgb, atol=0.10)
    assert np.allclose(seg_bowed.size_xyz, sponge_size, atol=0.010)
    expected_bow_world_xy = belt.belt_top_to_world(
        np.array([bow_dx, 0.0, 0.5 * sponge_size[2]], dtype=np.float64)
    )[:2]
    assert (
        np.linalg.norm(
            np.asarray(seg_bowed.resting_pose.position[:2], dtype=np.float64)
            - expected_bow_world_xy
        )
        < 0.015
    )

    # Strongly warped belt (>25 mm bow) carrying a small sponge on the low side while
    # the far end rises above +15 mm with more points than the sponge.
    strong_dx = -0.25
    belt_strong_warp, _, sponge_sw, _ = _make_warped_belt_and_sponge(
        dense_bx,
        dense_by,
        quad_coeff=0.032,
        slope_bias=0.055,
        item_dx=strong_dx,
        sponge_local=dense_sponge_local,
        sponge_cols=dense_sponge_cols,
        belt_rgb=(0.12, 0.14, 0.18),
    )
    assert int(np.sum((dx_flat > 0.0) & (belt_strong_warp[:, 2] > 0.015))) > len(
        sponge_sw
    )

    seg_strong = segment_item_above_belt(
        belt.belt_top_to_world(np.vstack([belt_strong_warp, sponge_sw])),
        np.vstack([belt_bowed_cols, dense_sponge_cols]),
        belt,
        config=ItemReconstructionConfig(belt_z_margin_m=0.008),
    )
    assert seg_strong.local_belt_plane.used is True
    assert np.allclose(seg_strong.color_rgba[:3], sponge_rgb, atol=0.10)
    assert np.allclose(seg_strong.size_xyz, sponge_size, atol=0.010)
    expected_strong_world_xy = belt.belt_top_to_world(
        np.array([strong_dx, 0.0, 0.5 * sponge_size[2]], dtype=np.float64)
    )[:2]
    assert (
        np.linalg.norm(
            np.asarray(seg_strong.resting_pose.position[:2], dtype=np.float64)
            - expected_strong_world_xy
        )
        < 0.015
    )

    with pytest.raises(ValueError, match="No item"):
        segment_item_above_belt(
            belt.belt_top_to_world(belt_strong_warp),
            belt_bowed_cols,
            belt,
            config=ItemReconstructionConfig(belt_z_margin_m=0.008),
        )

    # Tilted belt with roller/frame points 3 cm underneath (no item) still rejects.
    rx, ry = np.meshgrid(np.linspace(-0.4, 0.4, 16), np.linspace(-0.15, 0.15, 5))
    roller_pts = np.column_stack([rx.ravel(), ry.ravel(), np.full(rx.size, -0.03)])
    roller_tilted = roller_pts @ tilt_rot.T
    roller_cols = np.tile(np.array([0.2, 0.2, 0.2]), (len(roller_tilted), 1))
    with pytest.raises(ValueError, match="No item"):
        segment_item_above_belt(
            belt.belt_top_to_world(np.vstack([belt_tilted, roller_tilted])),
            np.vstack([belt_cols, roller_cols]),
            belt,
        )


def test_segment_item_above_belt_local_plane_disable_fallbacks_and_validation():
    """Local belt-plane handles disable, fallback, and validation."""
    from g1_scene_reconstructor import LocalBeltPlaneConfig, segment_item_above_belt
    from g1_scene_reconstructor.types import ItemReconstructionConfig
    from tests.fixtures import SyntheticBeltSpec

    belt_rot = Rotation.from_euler("z", 78.0, degrees=True).as_matrix()
    belt = SyntheticBeltSpec(
        center_world=np.array([0.65, 0.05, 0.82], dtype=np.float64),
        length=1.20,
        width=0.45,
        top_z=0.82,
        rotation=belt_rot,
    ).to_conveyor_belt_box()

    # 1. Disabling local belt plane reproduces flat global belt_top Z cropping
    #    (the high side of a 5 deg tilted belt bleeds through above belt_z_margin_m).
    tilt_5 = Rotation.from_euler("y", -5.0, degrees=True).as_matrix()
    bx, by = np.meshgrid(np.linspace(-0.55, 0.55, 100), np.linspace(-0.20, 0.20, 40))
    belt_tilted = (
        np.column_stack([bx.ravel(), by.ravel(), np.zeros(bx.size)]) @ tilt_5.T
    )
    belt_cols = np.tile(np.array([0.12, 0.14, 0.18]), (len(belt_tilted), 1))

    disabled_cfg = ItemReconstructionConfig(
        local_belt_plane=LocalBeltPlaneConfig(enabled=False)
    )
    seg_disabled_bleed = segment_item_above_belt(
        belt.belt_top_to_world(belt_tilted), belt_cols, belt, config=disabled_cfg
    )
    assert seg_disabled_bleed.local_belt_plane.used is False
    assert seg_disabled_bleed.local_belt_plane.tilt_deg == 0.0
    assert seg_disabled_bleed.local_belt_plane.inlier_count == 0
    assert np.allclose(seg_disabled_bleed.color_rgba[:3], [0.12, 0.14, 0.18], atol=0.05)

    # Confirm the same dense tilted belt is rejected when local plane is enabled.
    with pytest.raises(ValueError, match="No item"):
        segment_item_above_belt(belt.belt_top_to_world(belt_tilted), belt_cols, belt)

    # 2. Absent local belt points:
    #    (a) ~4 cm item with zero belt points
    sponge_size = (0.085, 0.055, 0.040)
    sponge_rgb = (0.95, 0.85, 0.15)
    sponge_pts, sponge_cols = _make_sponge_points_and_colors(
        size_xyz=sponge_size, offset_xy=(0.02, -0.01), rgb=sponge_rgb
    )
    seg_no_belt_small = segment_item_above_belt(
        belt.belt_top_to_world(sponge_pts), sponge_cols, belt
    )
    assert seg_no_belt_small.local_belt_plane.used is False
    assert np.allclose(seg_no_belt_small.size_xyz, sponge_size, atol=0.008)

    #    (b) Larger box (0.20 x 0.16 x 0.08 m) with zero belt points
    #        (must not snap to top face)
    large_size = (0.20, 0.16, 0.08)
    large_rgb = (0.85, 0.35, 0.15)
    large_pts, large_cols = _make_sponge_points_and_colors(
        size_xyz=large_size, offset_xy=(0.0, 0.0), step=0.005, rgb=large_rgb
    )
    seg_no_belt_large = segment_item_above_belt(
        belt.belt_top_to_world(large_pts), large_cols, belt
    )
    assert seg_no_belt_large.local_belt_plane.used is False
    assert np.allclose(seg_no_belt_large.size_xyz, large_size, atol=0.012)

    #    (b2) Thin wide box (0.20 x 0.16 x 0.025 m) with zero belt points
    thin_wide_size = (0.20, 0.16, 0.025)
    thin_wide_pts, thin_wide_cols = _make_sponge_points_and_colors(
        size_xyz=thin_wide_size, offset_xy=(0.0, 0.0), step=0.005, rgb=large_rgb
    )
    seg_no_belt_thin = segment_item_above_belt(
        belt.belt_top_to_world(thin_wide_pts), thin_wide_cols, belt
    )
    assert seg_no_belt_thin.local_belt_plane.used is False
    assert np.allclose(seg_no_belt_thin.size_xyz, thin_wide_size, atol=0.010)

    #    (b3) Top-view-only wide flat item (0.20 x 0.16 m top surface at z=0.04 m,
    #         zero side/bottom points below and zero belt points)
    tx, ty = np.meshgrid(np.linspace(-0.10, 0.10, 41), np.linspace(-0.08, 0.08, 33))
    top_only_pts = np.column_stack([tx.ravel(), ty.ravel(), np.full(tx.size, 0.04)])
    top_only_cols = np.tile(
        np.array(large_rgb, dtype=np.float64), (len(top_only_pts), 1)
    )
    seg_no_belt_top = segment_item_above_belt(
        belt.belt_top_to_world(top_only_pts), top_only_cols, belt
    )
    assert seg_no_belt_top.local_belt_plane.used is False
    assert np.allclose(seg_no_belt_top.size_xyz, (0.20, 0.16, 0.04), atol=0.012)

    #    (c) Sparse (< min_inliers=50) belt points around the item
    sparse_belt = belt_tilted[:20]
    sparse_cols = belt_cols[:20]
    seg_sparse = segment_item_above_belt(
        belt.belt_top_to_world(np.vstack([sparse_belt, sponge_pts])),
        np.vstack([sparse_cols, sponge_cols]),
        belt,
    )
    assert seg_sparse.local_belt_plane.used is False
    assert np.allclose(seg_sparse.size_xyz, sponge_size, atol=0.008)

    #    (d) Belt points only far outside local_radius_m (item at x=-0.25)
    far_belt_mask = bx.ravel() > 0.25
    far_belt = np.column_stack(
        [
            bx.ravel()[far_belt_mask],
            by.ravel()[far_belt_mask],
            np.zeros(np.sum(far_belt_mask)),
        ]
    )
    far_cols = np.tile(np.array([0.12, 0.14, 0.18]), (len(far_belt), 1))
    sponge_far_pts, sponge_far_cols = _make_sponge_points_and_colors(
        size_xyz=sponge_size, offset_xy=(-0.25, 0.0), rgb=sponge_rgb
    )
    seg_far = segment_item_above_belt(
        belt.belt_top_to_world(np.vstack([far_belt, sponge_far_pts])),
        np.vstack([far_cols, sponge_far_cols]),
        belt,
    )
    assert seg_far.local_belt_plane.used is False
    assert np.allclose(seg_far.size_xyz, sponge_size, atol=0.008)

    # 3. Overly tilted belt (20 deg > max_tilt_deg=10 deg) above global belt_top
    tilt_20 = Rotation.from_euler("y", -20.0, degrees=True).as_matrix()
    # Keep tilted belt on low side (x < -0.10) or below z_margin, and item above z=0.
    low_x_mask = bx.ravel() < -0.10
    steep_belt = (
        np.column_stack(
            [
                bx.ravel()[low_x_mask],
                by.ravel()[low_x_mask],
                np.zeros(np.sum(low_x_mask)),
            ]
        )
        @ tilt_20.T
    )
    steep_cols = np.tile(np.array([0.12, 0.14, 0.18]), (len(steep_belt), 1))
    seg_overtilted = segment_item_above_belt(
        belt.belt_top_to_world(np.vstack([steep_belt, sponge_pts])),
        np.vstack([steep_cols, sponge_cols]),
        belt,
        config=ItemReconstructionConfig(
            local_belt_plane=LocalBeltPlaneConfig(max_tilt_deg=10.0)
        ),
    )
    assert seg_overtilted.local_belt_plane.used is False
    assert np.allclose(seg_overtilted.size_xyz, sponge_size, atol=0.008)

    # 4. Invalid LocalBeltPlaneConfig values raise ValueError.
    item_only_world = belt.belt_top_to_world(sponge_pts)
    for bad_lp in (
        LocalBeltPlaneConfig(z_band_m=0.0),
        LocalBeltPlaneConfig(z_band_m=-0.05),
        LocalBeltPlaneConfig(local_radius_m=0.0),
        LocalBeltPlaneConfig(item_exclude_margin_m=-0.01),
        LocalBeltPlaneConfig(ransac_distance_threshold_m=0.0),
        LocalBeltPlaneConfig(ransac_iterations=0),
        LocalBeltPlaneConfig(min_inliers=2),
        LocalBeltPlaneConfig(min_xy_span_m=-0.01),
        LocalBeltPlaneConfig(max_tilt_deg=-1.0),
        LocalBeltPlaneConfig(max_tilt_deg=89.0),
        LocalBeltPlaneConfig(max_tilt_deg=float("nan")),
    ):
        with pytest.raises(ValueError, match="local_belt_plane"):
            segment_item_above_belt(
                item_only_world,
                sponge_cols,
                belt,
                config=ItemReconstructionConfig(local_belt_plane=bad_lp),
            )


def test_reconstruct_item_cli_local_belt_plane_and_mujoco_resting_stability(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    """CLI flags and tilted-belt E2E export yield flat resting pose in MuJoCo."""
    from g1_scene_reconstructor.cli import export_scene_main, reconstruct_item_main
    from g1_scene_reconstructor.io import load_scene_meta
    from g1_scene_reconstructor.mujoco_runner import MujocoSceneRunner

    scene_dir = _build_static_scene(tmp_path, name="tilted_e2e")
    sponge_size = (0.085, 0.055, 0.040)
    # Place ~4 cm sponge on the low side (-X) of a -5 deg pitched belt (-19.2 mm base).
    tilted_cap, item_gt = create_synthetic_item_raw_capture(
        tmp_path / "raw_tilted_sponge",
        item_name="sponge_tilted",
        item_size_xyz=sponge_size,
        item_offset_belt_xy=(-0.22, -0.02),
        item_rgb=(240, 210, 45),
        pelvis_pitch_deg=2.0,
        pelvis_roll_deg=-1.5,
        belt_center_xy=(0.65, 0.05),
        belt_top_z=0.82,
        belt_length=1.20,
        belt_width=0.45,
        belt_yaw_deg=78.0,
        belt_tilt_pitch_deg=-5.0,
        belt_tilt_roll_deg=0.0,
    )
    assert float(item_gt.item_center_world[2]) - 0.5 * sponge_size[2] < 0.82 - 0.015

    # Invalid --local-plane-max-tilt fails loudly.
    with pytest.raises(ValueError, match="max_tilt_deg"):
        reconstruct_item_main(
            [
                "--capture",
                str(tilted_cap),
                "--scene",
                str(scene_dir),
                "--local-plane-max-tilt",
                "-1",
            ]
        )

    # Default (local belt plane enabled) reconstructs the tilted-belt sponge cleanly.
    capsys.readouterr()
    assert (
        reconstruct_item_main(
            [
                "--capture",
                str(tilted_cap),
                "--scene",
                str(scene_dir),
            ]
        )
        == 0
    )
    default_out = capsys.readouterr().out
    assert "local_belt_plane: used=True" in default_out

    # --no-local-belt-plane and --local-plane-max-tilt are wired and runnable.
    # On this 5 deg tilted belt, --no-local-belt-plane falls back to flat belt_top Z
    # cropping, while --local-plane-max-tilt 12.0 accepts the ~5 deg plane.
    assert (
        reconstruct_item_main(
            [
                "--capture",
                str(tilted_cap),
                "--scene",
                str(scene_dir),
                "--item-name",
                "sponge_no_local",
                "--no-local-belt-plane",
            ]
        )
        == 0
    )
    assert (
        reconstruct_item_main(
            [
                "--capture",
                str(tilted_cap),
                "--scene",
                str(scene_dir),
                "--item-name",
                "sponge_max_tilt",
                "--local-plane-max-tilt",
                "12.0",
            ]
        )
        == 0
    )

    meta = load_scene_meta(scene_dir / "scene_meta.yaml")
    entry = meta.items["sponge_tilted"]
    assert np.allclose(entry.size_xyz, sponge_size, atol=0.010)
    expected_rgb = np.array(item_gt.item_rgb, dtype=np.float64) / 255.0
    assert np.allclose(entry.color_rgba[:3], expected_rgb, atol=0.15)

    max_tilt_entry = meta.items["sponge_max_tilt"]
    assert np.allclose(max_tilt_entry.size_xyz, sponge_size, atol=0.010)
    assert np.allclose(max_tilt_entry.color_rgba[:3], expected_rgb, atol=0.15)

    no_local_entry = meta.items["sponge_no_local"]
    assert max(no_local_entry.size_xyz) > 0.20 or not np.allclose(
        no_local_entry.color_rgba[:3], expected_rgb, atol=0.15
    )

    # Canonical flat resting pose: bottom_z == belt.top_z_world and zero tilt artifact.
    pos = np.asarray(entry.resting_pose.position, dtype=np.float64)
    assert np.linalg.norm(pos[:2] - item_gt.item_center_world[:2]) < 0.025
    bottom_z = float(pos[2]) - 0.5 * float(entry.size_xyz[2])
    assert abs(bottom_z - meta.conveyor_belt.top_z_world) < 0.002
    rot_item = Rotation.from_quat(entry.resting_pose.orientation_xyzw).as_matrix()
    rot_err = Rotation.from_matrix(
        rot_item.T @ meta.conveyor_belt.T_world_belt[:3, :3]
    ).magnitude()
    assert rot_err < 1e-4

    # Export to MuJoCo and verify flat resting, upright pose, and belt transport.
    assert (
        export_scene_main(
            [
                "--scene",
                str(scene_dir),
                "--target",
                "mujoco",
                "--items",
                "sponge_tilted",
            ]
        )
        == 0
    )
    with MujocoSceneRunner(scene_dir) as runner:
        model = runner.model
        data = runner.data
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "item_sponge_tilted")
        assert bid >= 0
        pos_initial = data.xpos[bid].copy()

        runner.step_duration(0.25)
        pos_settled = data.xpos[bid].copy()
        t_start = float(data.time)
        assert abs(float(pos_settled[2]) - float(pos_initial[2])) < 0.005

        settled_rot = data.xmat[bid].reshape(3, 3)
        tilt_rad = math.acos(np.clip(float(settled_rot[2, 2]), -1.0, 1.0))
        assert math.degrees(tilt_rad) < 2.0

        runner.step_duration(1.00)
        pos_end = data.xpos[bid].copy()
        t_end = float(data.time)
        assert abs(float(pos_end[2]) - float(pos_initial[2])) < 0.005

        xy_dist = float(np.linalg.norm(pos_end[:2] - pos_settled[:2]))
        measured_speed = xy_dist / (t_end - t_start)
        assert abs(measured_speed - abs(meta.conveyor_belt.belt_speed_mps)) < 0.02


def test_local_belt_plane_config_validate():
    """LocalBeltPlaneConfig.validate() accepts defaults and rejects invalid fields."""
    from g1_scene_reconstructor import LocalBeltPlaneConfig

    LocalBeltPlaneConfig().validate()
    for bad_lp in (
        LocalBeltPlaneConfig(z_band_m=0.0),
        LocalBeltPlaneConfig(z_band_m=-0.05),
        LocalBeltPlaneConfig(local_radius_m=0.0),
        LocalBeltPlaneConfig(item_exclude_margin_m=-0.01),
        LocalBeltPlaneConfig(ransac_distance_threshold_m=0.0),
        LocalBeltPlaneConfig(ransac_iterations=0),
        LocalBeltPlaneConfig(min_inliers=2),
        LocalBeltPlaneConfig(min_xy_span_m=-0.01),
        LocalBeltPlaneConfig(max_tilt_deg=-1.0),
        LocalBeltPlaneConfig(max_tilt_deg=89.0),
        LocalBeltPlaneConfig(max_tilt_deg=float("nan")),
    ):
        with pytest.raises(ValueError, match="local_belt_plane"):
            bad_lp.validate()

"""End-to-end host tests for MoveIt 2 scene export."""

from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh
import yaml

from tests.fixtures import (
    create_synthetic_item_raw_capture,
    create_synthetic_raw_capture,
)


def _build_reconstructed_scene(
    tmp_path: Path,
    *,
    name: str,
    include_obstacles: bool = True,
) -> Path:
    from g1_scene_reconstructor.pipeline import reconstruct_scene
    from g1_scene_reconstructor.types import ReconstructionConfig

    capture_dir, _ = create_synthetic_raw_capture(
        tmp_path / f"raw_{name}",
        pelvis_pitch_deg=2.0,
        pelvis_roll_deg=-1.5,
        belt_center_xy=(0.65, 0.05),
        belt_top_z=0.82,
        belt_length=1.20,
        belt_width=0.45,
        belt_yaw_deg=78.0,
        include_self_returns=True,
        include_obstacles=include_obstacles,
        volumetric_obstacles=include_obstacles,
    )
    scene_dir = tmp_path / f"scene_{name}"
    reconstruct_scene(
        capture_dir,
        scene_dir,
        ReconstructionConfig(),
        scene_name=f"{name}_cell",
    )
    return scene_dir


def _load_moveit_yaml(path: Path) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    assert isinstance(data, dict)
    return data


def test_export_scene_emits_moveit_bundle_and_mujoco_by_default(tmp_path: Path):
    """export-scene emits both moveit/scene.yaml + STLs and mujoco/scene.xml."""
    from g1_scene_reconstructor.cli import export_scene_main
    from g1_scene_reconstructor.io import load_scene_meta

    scene_dir = _build_reconstructed_scene(
        tmp_path, name="full", include_obstacles=True
    )
    rc = export_scene_main(["--scene", str(scene_dir)])
    assert rc == 0

    assert (scene_dir / "mujoco" / "scene.xml").is_file()
    moveit_dir = scene_dir / "moveit"
    scene_yaml_path = moveit_dir / "scene.yaml"
    assert scene_yaml_path.is_file()

    meta = load_scene_meta(scene_dir / "scene_meta.yaml")
    bundle = _load_moveit_yaml(scene_yaml_path)

    assert bundle["schema_version"] == 1
    assert bundle["scene_name"] == meta.scene_name
    assert bundle["frame_id"] == "world"
    assert bundle["robot_root_frame"] == "pelvis"

    t_wp = np.asarray(bundle["T_world_pelvis"], dtype=np.float64)
    assert t_wp.shape == (4, 4)
    assert np.allclose(t_wp, meta.T_world_pelvis, atol=1e-6)

    primitives = bundle["primitives"]
    assert isinstance(primitives, list)
    prim_by_id = {str(p["id"]): p for p in primitives}
    assert {"floor", "conveyor_belt"} <= set(prim_by_id.keys())

    floor = prim_by_id["floor"]
    assert floor["type"] == "box"
    floor_dims = [float(v) for v in floor["dimensions"]]
    floor_pos = [float(v) for v in floor["pose"]["position"]]
    floor_quat = [float(v) for v in floor["pose"]["orientation_xyzw"]]
    assert len(floor_dims) == 3 and all(d > 0.0 for d in floor_dims)
    expected_floor_z = float(meta.floor.get("z_height", 0.0))  # type: ignore[arg-type]
    assert np.isclose(floor_pos[2] + 0.5 * floor_dims[2], expected_floor_z, atol=1e-6)
    assert np.allclose(floor_quat, [0.0, 0.0, 0.0, 1.0], atol=1e-6)

    belt_prim = prim_by_id["conveyor_belt"]
    assert belt_prim["type"] == "box"
    belt_dims = [float(v) for v in belt_prim["dimensions"]]
    belt_pos = [float(v) for v in belt_prim["pose"]["position"]]
    belt_quat = [float(v) for v in belt_prim["pose"]["orientation_xyzw"]]
    assert np.allclose(belt_dims, meta.conveyor_belt.size_xyz, atol=1e-6)
    assert np.isclose(belt_pos[0], meta.conveyor_belt.T_world_belt[0, 3], atol=1e-6)
    assert np.isclose(belt_pos[1], meta.conveyor_belt.T_world_belt[1, 3], atol=1e-6)
    assert np.isclose(
        belt_pos[2],
        float(meta.conveyor_belt.top_z_world) - 0.5 * belt_dims[2],
        atol=1e-6,
    )
    rot_from_quat = Rotation.from_quat(belt_quat).as_matrix()
    assert np.allclose(
        rot_from_quat, meta.conveyor_belt.T_world_belt[:3, :3], atol=1e-5
    )

    meshes = bundle["meshes"]
    assert isinstance(meshes, list)
    expected_stls = meta.artifacts.get("static_obstacles_collision_meshes_stl", [])
    assert isinstance(expected_stls, list) and len(expected_stls) >= 2
    assert len(meshes) == len(expected_stls)

    for mesh_entry in meshes:
        rel_file = str(mesh_entry["file"])
        assert rel_file.startswith("meshes/") and rel_file.endswith(".stl")
        stl_path = moveit_dir / rel_file
        assert stl_path.is_file()
        loaded = trimesh.load(str(stl_path), force="mesh")
        assert isinstance(loaded, trimesh.Trimesh)
        assert len(loaded.faces) > 0 and len(loaded.vertices) > 0
        assert mesh_entry["pose"]["position"] == [0.0, 0.0, 0.0]
        assert mesh_entry["pose"]["orientation_xyzw"] == [0.0, 0.0, 0.0, 1.0]
        assert mesh_entry["scale"] == [1.0, 1.0, 1.0]


def test_moveit_reexport_reflects_scene_meta_overrides_and_cleans_stale_meshes(
    tmp_path: Path,
):
    """Editing scene_meta.yaml and re-exporting updates MoveIt bundle."""
    from g1_scene_reconstructor.cli import export_scene_main

    scene_dir = _build_reconstructed_scene(
        tmp_path, name="override", include_obstacles=True
    )
    assert export_scene_main(["--scene", str(scene_dir), "--target", "moveit"]) == 0

    moveit_meshes_dir = scene_dir / "moveit" / "meshes"
    initial_stls = sorted(moveit_meshes_dir.glob("*.stl"))
    assert len(initial_stls) >= 2

    # Edit scene_meta.yaml manually: T_world_pelvis, floor, belt, and subset of hulls.
    meta_path = scene_dir / "scene_meta.yaml"
    with open(meta_path, "r", encoding="utf-8") as handle:
        raw_meta = yaml.safe_load(handle)

    new_t_wp = np.eye(4, dtype=np.float64)
    new_t_wp[:3, :3] = Rotation.from_euler("Z", 15.0, degrees=True).as_matrix()
    new_t_wp[:3, 3] = np.array([0.04, -0.02, 0.74], dtype=np.float64)
    raw_meta["T_world_pelvis"] = [[float(c) for c in row] for row in new_t_wp]
    raw_meta["floor"]["z_height"] = 0.02

    new_belt_rot = Rotation.from_euler("Z", -25.0, degrees=True).as_matrix()
    new_t_wb = np.eye(4, dtype=np.float64)
    new_t_wb[:3, :3] = new_belt_rot
    new_t_wb[:3, 3] = np.array([0.85, -0.10, 0.88], dtype=np.float64)
    raw_meta["conveyor_belt"]["T_world_belt"] = [
        [float(c) for c in row] for row in new_t_wb
    ]
    raw_meta["conveyor_belt"]["size_xyz"] = [1.45, 0.60, 0.09]
    raw_meta["conveyor_belt"]["top_z_world"] = 0.91

    kept_stl = raw_meta["artifacts"]["static_obstacles_collision_meshes_stl"][:1]
    raw_meta["artifacts"]["static_obstacles_collision_meshes_stl"] = kept_stl

    with open(meta_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(raw_meta, handle, sort_keys=False)

    assert export_scene_main(["--scene", str(scene_dir), "--target", "moveit"]) == 0

    bundle = _load_moveit_yaml(scene_dir / "moveit" / "scene.yaml")
    assert np.allclose(
        np.asarray(bundle["T_world_pelvis"], dtype=np.float64), new_t_wp, atol=1e-6
    )

    prim_by_id = {str(p["id"]): p for p in bundle["primitives"]}
    floor = prim_by_id["floor"]
    assert np.isclose(
        float(floor["pose"]["position"][2]) + 0.5 * float(floor["dimensions"][2]),
        0.02,
        atol=1e-6,
    )

    belt = prim_by_id["conveyor_belt"]
    assert np.allclose(belt["dimensions"], [1.45, 0.60, 0.09], atol=1e-6)
    assert np.allclose(belt["pose"]["position"], [0.85, -0.10, 0.865], atol=1e-6)
    assert np.allclose(
        Rotation.from_quat(belt["pose"]["orientation_xyzw"]).as_matrix(),
        new_belt_rot,
        atol=1e-5,
    )

    meshes: List[Dict[str, object]] = list(bundle["meshes"])
    assert len(meshes) == 1
    remaining_stls = sorted(moveit_meshes_dir.glob("*.stl"))
    assert len(remaining_stls) == 1


def test_moveit_export_handles_empty_obstacles_obj_fallback_and_custom_output(
    tmp_path: Path,
):
    """Empty obstacles, OBJ-only fallback conversion, and custom --output work."""
    from g1_scene_reconstructor.cli import export_scene_main
    from g1_scene_reconstructor.moveit_export import export_moveit_scene

    empty_scene = _build_reconstructed_scene(
        tmp_path, name="empty_obs", include_obstacles=False
    )
    custom_out = tmp_path / "custom_moveit_bundle"
    assert (
        export_scene_main(
            [
                "--scene",
                str(empty_scene),
                "--target",
                "moveit",
                "--output",
                str(custom_out),
            ]
        )
        == 0
    )
    assert not (empty_scene / "mujoco").exists()
    bundle = _load_moveit_yaml(custom_out / "scene.yaml")
    assert bundle["meshes"] == []

    # Now test OBJ-only obstacle fallback (STL key absent in scene_meta.yaml).
    meta_path = empty_scene / "scene_meta.yaml"
    with open(meta_path, "r", encoding="utf-8") as handle:
        raw_meta = yaml.safe_load(handle)

    obj_rel = "meshes/collision/fallback_hull.obj"
    obj_path = empty_scene / obj_rel
    obj_path.parent.mkdir(parents=True, exist_ok=True)
    box = trimesh.creation.box(extents=[0.1, 0.2, 0.3])
    box.export(str(obj_path))

    raw_meta["artifacts"].pop("static_obstacles_collision_meshes_stl", None)
    raw_meta["artifacts"]["static_obstacles_collision_meshes_obj"] = [obj_rel]
    with open(meta_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(raw_meta, handle, sort_keys=False)

    res = export_moveit_scene(empty_scene)
    assert len(res.mesh_stl_paths) == 1
    assert res.mesh_stl_paths[0].is_file()
    assert res.mesh_stl_paths[0].suffix == ".stl"
    loaded = trimesh.load(str(res.mesh_stl_paths[0]), force="mesh")
    assert isinstance(loaded, trimesh.Trimesh) and len(loaded.faces) > 0


def test_explicit_empty_stl_override_clears_obstacles_without_obj_fallback(
    tmp_path: Path,
):
    """Setting static_obstacles_collision_meshes_stl: [] disables obstacles."""
    from g1_scene_reconstructor.cli import export_scene_main

    scene_dir = _build_reconstructed_scene(
        tmp_path, name="clear_obs", include_obstacles=True
    )
    assert export_scene_main(["--scene", str(scene_dir), "--target", "moveit"]) == 0
    assert list((scene_dir / "moveit" / "meshes").glob("*.stl"))

    meta_path = scene_dir / "scene_meta.yaml"
    with open(meta_path, "r", encoding="utf-8") as handle:
        raw_meta = yaml.safe_load(handle)

    # Keep OBJ hulls populated; clearing the STL list must still clear obstacles.
    assert raw_meta["artifacts"]["static_obstacles_collision_meshes_obj"]
    raw_meta["artifacts"]["static_obstacles_collision_meshes_stl"] = []
    with open(meta_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(raw_meta, handle, sort_keys=False)

    assert export_scene_main(["--scene", str(scene_dir), "--target", "moveit"]) == 0
    bundle = _load_moveit_yaml(scene_dir / "moveit" / "scene.yaml")
    assert bundle["meshes"] == []
    assert list((scene_dir / "moveit" / "meshes").glob("*.stl")) == []


def test_missing_obstacle_mesh_paths_raise_file_not_found(tmp_path: Path):
    """Typo'd or missing obstacle paths in scene_meta.yaml fail loudly."""
    import pytest

    from g1_scene_reconstructor.io import load_scene_meta, resolve_obstacle_asset_paths
    from g1_scene_reconstructor.moveit_export import export_moveit_scene

    scene_dir = _build_reconstructed_scene(
        tmp_path, name="missing_obs", include_obstacles=True
    )
    meta_path = scene_dir / "scene_meta.yaml"
    with open(meta_path, "r", encoding="utf-8") as handle:
        raw_meta = yaml.safe_load(handle)

    orig_stls = list(raw_meta["artifacts"]["static_obstacles_collision_meshes_stl"])
    raw_meta["artifacts"]["static_obstacles_collision_meshes_stl"] = [
        "meshes/collision/does_not_exist.stl"
    ]
    with open(meta_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(raw_meta, handle, sort_keys=False)

    with pytest.raises(FileNotFoundError, match="does_not_exist.stl"):
        export_moveit_scene(scene_dir)

    raw_meta["artifacts"]["static_obstacles_collision_meshes_stl"] = orig_stls
    raw_meta["artifacts"]["static_obstacles_visual_mesh"] = "meshes/missing_visual.obj"
    with open(meta_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(raw_meta, handle, sort_keys=False)

    with pytest.raises(FileNotFoundError, match="missing_visual.obj"):
        resolve_obstacle_asset_paths(scene_dir, load_scene_meta(meta_path))

    vis_path, col_paths = resolve_obstacle_asset_paths(
        scene_dir, load_scene_meta(meta_path), require_visual=False
    )
    assert vis_path is None
    assert len(col_paths) == len(orig_stls)

    res = export_moveit_scene(scene_dir)
    assert len(res.mesh_stl_paths) == len(orig_stls)


def test_export_scene_output_layout_with_target_all(tmp_path: Path):
    """export-scene --output with default --target all nests mujoco/ and moveit/."""
    from g1_scene_reconstructor.cli import export_scene_main

    scene_dir = _build_reconstructed_scene(
        tmp_path, name="all_layout", include_obstacles=True
    )
    custom_all_out = tmp_path / "custom_all_out"
    rc = export_scene_main(["--scene", str(scene_dir), "--output", str(custom_all_out)])
    assert rc == 0
    assert (custom_all_out / "mujoco" / "scene.xml").is_file()
    assert (custom_all_out / "moveit" / "scene.yaml").is_file()


def test_moveit_export_avoids_overwriting_colliding_collision_mesh_stems(
    tmp_path: Path,
):
    """Colliding STL stems across subdirectories do not overwrite earlier meshes."""
    from g1_scene_reconstructor.moveit_export import export_moveit_scene

    scene_dir = _build_reconstructed_scene(
        tmp_path, name="colliding_stems", include_obstacles=False
    )

    specs = [
        ("meshes/custom/a/hull_002.stl", [0.1, 0.1, 0.1]),
        ("meshes/custom/b/hull.stl", [0.2, 0.2, 0.2]),
        ("meshes/custom/c/hull.stl", [0.3, 0.3, 0.3]),
    ]
    for rel_path, extents in specs:
        stl_path = scene_dir / rel_path
        stl_path.parent.mkdir(parents=True, exist_ok=True)
        trimesh.creation.box(extents=extents).export(str(stl_path))

    meta_path = scene_dir / "scene_meta.yaml"
    with open(meta_path, "r", encoding="utf-8") as handle:
        raw_meta = yaml.safe_load(handle)

    raw_meta["artifacts"]["static_obstacles_collision_meshes_stl"] = [
        rel for rel, _ in specs
    ]
    with open(meta_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(raw_meta, handle, sort_keys=False)

    res = export_moveit_scene(scene_dir)
    assert len(res.mesh_stl_paths) == 3
    assert len({p.name for p in res.mesh_stl_paths}) == 3
    for out_stl, (_, expected_extents) in zip(res.mesh_stl_paths, specs):
        assert out_stl.is_file()
        loaded = trimesh.load(str(out_stl), force="mesh")
        assert isinstance(loaded, trimesh.Trimesh)
        assert np.allclose(loaded.extents, expected_extents, atol=1e-5)


def test_moveit_export_includes_standing_joints_and_reflects_overrides(tmp_path: Path):
    """export_moveit_scene writes standing_joints and reflects scene_meta overrides."""
    from g1_scene_reconstructor.io import load_scene_meta
    from g1_scene_reconstructor.moveit_export import export_moveit_scene

    scene_dir = _build_reconstructed_scene(
        tmp_path, name="joints_export", include_obstacles=False
    )
    meta = load_scene_meta(scene_dir / "scene_meta.yaml")
    export_moveit_scene(scene_dir)

    bundle = _load_moveit_yaml(scene_dir / "moveit" / "scene.yaml")
    assert "standing_joints" in bundle
    assert isinstance(bundle["standing_joints"], dict)
    assert set(bundle["standing_joints"].keys()) == set(meta.standing_joints.keys())
    for k, v in meta.standing_joints.items():
        assert float(bundle["standing_joints"][k]) == float(v)

    meta_path = scene_dir / "scene_meta.yaml"
    with open(meta_path, "r", encoding="utf-8") as handle:
        raw_meta = yaml.safe_load(handle)

    raw_meta["standing_joints"]["left_elbow_joint"] = 1.23
    raw_meta["standing_joints"]["right_elbow_joint"] = 1.29
    raw_meta["standing_joints"]["left_knee_joint"] = 0.41
    with open(meta_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(raw_meta, handle, sort_keys=False)

    export_moveit_scene(scene_dir)
    updated_bundle = _load_moveit_yaml(scene_dir / "moveit" / "scene.yaml")
    assert updated_bundle["standing_joints"]["left_elbow_joint"] == 1.23
    assert updated_bundle["standing_joints"]["right_elbow_joint"] == 1.29
    assert updated_bundle["standing_joints"]["left_knee_joint"] == 0.41


def test_moveit_export_includes_items_selection_cleanup_and_obj_fallback(
    tmp_path: Path,
):
    """export-scene exports cataloged items to moveit/scene.yaml and cleans STLs."""
    from g1_scene_reconstructor.cli import export_scene_main, reconstruct_item_main
    from g1_scene_reconstructor.io import load_scene_meta
    from g1_scene_reconstructor.moveit_export import export_moveit_scene

    scene_dir = _build_reconstructed_scene(
        tmp_path, name="moveit_items", include_obstacles=True
    )
    cap_a, _ = create_synthetic_item_raw_capture(
        tmp_path / "raw_mv_a",
        item_name="bread_roll",
        item_size_xyz=(0.14, 0.09, 0.07),
        item_offset_belt_xy=(-0.04, 0.0),
        item_rgb=(230, 95, 35),
        pelvis_pitch_deg=2.0,
        pelvis_roll_deg=-1.5,
    )
    cap_b, _ = create_synthetic_item_raw_capture(
        tmp_path / "raw_mv_b",
        item_name="tray_b",
        item_size_xyz=(0.18, 0.12, 0.05),
        item_offset_belt_xy=(0.08, 0.02),
        item_rgb=(70, 170, 90),
        pelvis_pitch_deg=2.0,
        pelvis_roll_deg=-1.5,
    )
    assert (
        reconstruct_item_main(["--capture", str(cap_a), "--scene", str(scene_dir)]) == 0
    )
    assert (
        reconstruct_item_main(["--capture", str(cap_b), "--scene", str(scene_dir)]) == 0
    )

    assert export_scene_main(["--scene", str(scene_dir), "--target", "moveit"]) == 0
    moveit_dir = scene_dir / "moveit"
    bundle = _load_moveit_yaml(moveit_dir / "scene.yaml")
    meta = load_scene_meta(scene_dir / "scene_meta.yaml")

    items = bundle["items"]
    assert isinstance(items, list)
    item_by_id = {str(entry["id"]): entry for entry in items}
    assert set(item_by_id.keys()) == {"bread_roll", "tray_b"}

    for item_name, item_entry in item_by_id.items():
        cat = meta.items[item_name]
        mesh_rels = item_entry["meshes"]
        assert isinstance(mesh_rels, list) and len(mesh_rels) == len(
            cat.collision_meshes_stl
        )
        for rel in mesh_rels:
            assert rel.startswith(f"meshes/items/{item_name}/") and rel.endswith(".stl")
            stl_path = moveit_dir / rel
            assert stl_path.is_file()
            loaded = trimesh.load(str(stl_path), force="mesh")
            assert isinstance(loaded, trimesh.Trimesh) and len(loaded.faces) > 0
        assert np.allclose(
            item_entry["pose"]["position"], cat.resting_pose.position, atol=1e-6
        )
        assert np.allclose(
            item_entry["pose"]["orientation_xyzw"],
            cat.resting_pose.orientation_xyzw,
            atol=1e-6,
        )
        assert item_entry["scale"] == [1.0, 1.0, 1.0]
        assert np.allclose(item_entry["color_rgba"], cat.color_rgba, atol=1e-6)

    # Subset selection via --items removes unselected item STLs.
    assert (
        export_scene_main(
            [
                "--scene",
                str(scene_dir),
                "--target",
                "moveit",
                "--items",
                "bread_roll",
            ]
        )
        == 0
    )
    subset_bundle = _load_moveit_yaml(moveit_dir / "scene.yaml")
    assert [entry["id"] for entry in subset_bundle["items"]] == ["bread_roll"]
    assert not (moveit_dir / "meshes" / "items" / "tray_b").exists()
    assert list((moveit_dir / "meshes" / "items" / "bread_roll").glob("*.stl"))

    # --no-items clears items and removes meshes/items directory.
    assert (
        export_scene_main(
            ["--scene", str(scene_dir), "--target", "moveit", "--no-items"]
        )
        == 0
    )
    cleared_bundle = _load_moveit_yaml(moveit_dir / "scene.yaml")
    assert cleared_bundle["items"] == []
    assert not (moveit_dir / "meshes" / "items").exists()

    # Setting enabled: false in scene_meta.yaml excludes item; OBJ-only fallback works.
    meta_path = scene_dir / "scene_meta.yaml"
    with open(meta_path, "r", encoding="utf-8") as handle:
        raw_meta = yaml.safe_load(handle)
    raw_meta["items"]["tray_b"]["enabled"] = False
    raw_meta["items"]["bread_roll"]["collision_meshes_stl"] = []
    with open(meta_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(raw_meta, handle, sort_keys=False)

    res = export_moveit_scene(scene_dir)
    assert res.item_ids == ["bread_roll"]
    assert len(res.item_stl_paths) == len(meta.items["bread_roll"].collision_meshes_obj)
    for stl_p in res.item_stl_paths:
        assert stl_p.is_file() and stl_p.suffix == ".stl"
        loaded = trimesh.load(str(stl_p), force="mesh")
        assert isinstance(loaded, trimesh.Trimesh) and len(loaded.faces) > 0


def test_moveit_export_rejects_invalid_item_names_from_scene_meta(tmp_path: Path):
    """Manually edited reserved or path-traversal item names fail on MoveIt export."""
    import pytest

    from g1_scene_reconstructor.moveit_export import export_moveit_scene

    scene_dir = _build_reconstructed_scene(
        tmp_path, name="moveit_invalid_item", include_obstacles=True
    )
    meta_path = scene_dir / "scene_meta.yaml"
    with open(meta_path, "r", encoding="utf-8") as handle:
        orig_raw = yaml.safe_load(handle)

    dummy_stl = scene_dir / "items" / "dummy" / "meshes" / "collision" / "hull_000.stl"
    dummy_stl.parent.mkdir(parents=True, exist_ok=True)
    trimesh.creation.box(extents=[0.1, 0.1, 0.1]).export(str(dummy_stl))

    base_item = {
        "visual_mesh": "items/dummy/meshes/visual.obj",
        "collision_meshes_obj": [],
        "collision_meshes_stl": ["items/dummy/meshes/collision/hull_000.stl"],
        "resting_pose": {
            "position": [0.65, 0.05, 0.85],
            "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
        },
        "size_xyz": [0.1, 0.1, 0.1],
    }

    for bad_key, extra in (
        ("static_obstacle_000", {}),
        ("../escape", {}),
        ("valid_key", {"name": "../escape"}),
        ("valid_key", {"name": "static_obstacle_000"}),
    ):
        patched = dict(orig_raw)
        patched["items"] = {bad_key: {**base_item, **extra}}
        with open(meta_path, "w", encoding="utf-8") as handle:
            yaml.safe_dump(patched, handle, sort_keys=False)

        with pytest.raises(ValueError):
            export_moveit_scene(scene_dir)

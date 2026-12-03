"""End-to-end host tests for MoveIt 2 scene export."""

from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh
import yaml

from tests.fixtures import create_synthetic_raw_capture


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

    # Now test OBJ-only obstacle fallback (no STL list in scene_meta.yaml).
    meta_path = empty_scene / "scene_meta.yaml"
    with open(meta_path, "r", encoding="utf-8") as handle:
        raw_meta = yaml.safe_load(handle)

    obj_rel = "meshes/collision/fallback_hull.obj"
    obj_path = empty_scene / obj_rel
    obj_path.parent.mkdir(parents=True, exist_ok=True)
    box = trimesh.creation.box(extents=[0.1, 0.2, 0.3])
    box.export(str(obj_path))

    raw_meta["artifacts"]["static_obstacles_collision_meshes_stl"] = []
    raw_meta["artifacts"]["static_obstacles_collision_meshes_obj"] = [obj_rel]
    with open(meta_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(raw_meta, handle, sort_keys=False)

    res = export_moveit_scene(empty_scene)
    assert len(res.mesh_stl_paths) == 1
    assert res.mesh_stl_paths[0].is_file()
    assert res.mesh_stl_paths[0].suffix == ".stl"
    loaded = trimesh.load(str(res.mesh_stl_paths[0]), force="mesh")
    assert isinstance(loaded, trimesh.Trimesh) and len(loaded.faces) > 0

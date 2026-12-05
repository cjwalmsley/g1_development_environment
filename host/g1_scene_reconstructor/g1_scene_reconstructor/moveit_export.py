"""MoveIt 2 PlanningScene YAML and STL collision mesh export."""

import math
from pathlib import Path
import shutil
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh
import yaml

from g1_scene_reconstructor.io import (
    load_scene_meta,
    resolve_item_asset_paths,
    resolve_obstacle_asset_paths,
    select_scene_items,
)
from g1_scene_reconstructor.types import (
    ItemCatalogEntry,
    MoveItExportConfig,
    MoveItExportResult,
    SceneMeta,
)

MOVEIT_SCENE_SCHEMA_VERSION = 1

__all__ = [
    "MOVEIT_SCENE_SCHEMA_VERSION",
    "export_moveit_scene",
]


def _validate_transform_4x4(matrix: np.ndarray, name: str) -> np.ndarray:
    mat = np.asarray(matrix, dtype=np.float64)
    if mat.shape != (4, 4) or not np.all(np.isfinite(mat)):
        raise ValueError(f"{name} must be a finite 4x4 matrix, got shape {mat.shape}")
    return mat


def _rotation_matrix_to_xyzw(rot: np.ndarray) -> List[float]:
    quat = Rotation.from_matrix(np.asarray(rot, dtype=np.float64)).as_quat()
    return [float(v) for v in quat]


def _cleanup_stale_moveit_stls(meshes_dir: Path) -> None:
    if not meshes_dir.is_dir():
        return
    for stale in meshes_dir.glob("*.stl"):
        if stale.is_file():
            stale.unlink()
    items_dir = meshes_dir / "items"
    if items_dir.is_dir():
        shutil.rmtree(items_dir)


def _copy_or_convert_stls(
    src_paths: Sequence[Path],
    dest_dir: Path,
    rel_prefix: Path,
    *,
    default_stem_prefix: str,
) -> Tuple[List[Path], List[Path]]:
    """Copy STL files (or convert OBJ meshes to STL) into dest_dir."""
    if not src_paths:
        return [], []

    dest_dir.mkdir(parents=True, exist_ok=True)
    exported_paths: List[Path] = []
    rel_paths: List[Path] = []
    used_names: set[str] = set()

    for idx, src_path in enumerate(src_paths):
        stem = src_path.stem or f"{default_stem_prefix}_{idx:03d}"
        dest_name = f"{stem}.stl"
        suffix_idx = idx
        while dest_name in used_names:
            dest_name = f"{stem}_{suffix_idx:03d}.stl"
            suffix_idx += 1
        used_names.add(dest_name)
        dest_path = dest_dir / dest_name

        if src_path.suffix.lower() == ".stl":
            shutil.copy2(src_path, dest_path)
        else:
            mesh = trimesh.load(str(src_path), force="mesh")
            if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
                raise ValueError(
                    f"Collision mesh {src_path} is empty or not a triangle mesh"
                )
            mesh.export(str(dest_path))

        exported_paths.append(dest_path)
        rel_paths.append(rel_prefix / dest_name)

    return exported_paths, rel_paths


def _export_collision_stls(
    col_mesh_paths: Sequence[Path],
    meshes_dir: Path,
) -> Tuple[List[Path], List[Path]]:
    """Copy or convert static obstacle collision hulls into moveit/meshes/*.stl."""
    _cleanup_stale_moveit_stls(meshes_dir)
    return _copy_or_convert_stls(
        col_mesh_paths,
        meshes_dir,
        Path("meshes"),
        default_stem_prefix="static_obstacle_hull",
    )


def _export_item_collision_stls(
    resolved_items: Sequence[Tuple[ItemCatalogEntry, List[Path]]],
    meshes_dir: Path,
) -> Tuple[List[Path], List[Tuple[ItemCatalogEntry, List[Path]]]]:
    """Copy or convert item collision hulls into moveit/meshes/items/<name>/*.stl."""
    all_exported: List[Path] = []
    item_rel_entries: List[Tuple[ItemCatalogEntry, List[Path]]] = []
    for entry, col_paths in resolved_items:
        item_dest_dir = meshes_dir / "items" / entry.name
        rel_prefix = Path("meshes") / "items" / entry.name
        exported, rels = _copy_or_convert_stls(
            col_paths,
            item_dest_dir,
            rel_prefix,
            default_stem_prefix="hull",
        )
        all_exported.extend(exported)
        item_rel_entries.append((entry, rels))
    return all_exported, item_rel_entries


def _build_moveit_scene_dict(
    scene_meta: SceneMeta,
    rel_stl_paths: Sequence[Path],
    item_rel_entries: Sequence[Tuple[ItemCatalogEntry, Sequence[Path]]],
    cfg: MoveItExportConfig,
) -> Tuple[Dict[str, object], List[str], List[str], List[str]]:
    t_wp = _validate_transform_4x4(scene_meta.T_world_pelvis, "T_world_pelvis")
    belt = scene_meta.conveyor_belt
    t_wb = _validate_transform_4x4(belt.T_world_belt, "conveyor_belt.T_world_belt")
    belt_center = belt.anchored_center_world()

    floor_z_raw = scene_meta.floor.get("z_height", 0.0)
    floor_z = float(floor_z_raw) if isinstance(floor_z_raw, (int, float)) else 0.0
    floor_sx, floor_sy = float(cfg.floor_size_xy_m[0]), float(cfg.floor_size_xy_m[1])
    floor_sz = float(cfg.floor_thickness_m)

    primitives: List[Dict[str, object]] = [
        {
            "id": "floor",
            "type": "box",
            "dimensions": [floor_sx, floor_sy, floor_sz],
            "pose": {
                "position": [0.0, 0.0, floor_z - 0.5 * floor_sz],
                "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
            },
            "color_rgba": [float(c) for c in cfg.floor_color_rgba],
        },
        {
            "id": "conveyor_belt",
            "type": "box",
            "dimensions": [float(v) for v in belt.size_xyz],
            "pose": {
                "position": [float(v) for v in belt_center],
                "orientation_xyzw": _rotation_matrix_to_xyzw(t_wb[:3, :3]),
            },
            "color_rgba": [float(c) for c in cfg.belt_color_rgba],
        },
    ]

    meshes: List[Dict[str, object]] = []
    for idx, rel_path in enumerate(rel_stl_paths):
        meshes.append(
            {
                "id": f"static_obstacle_{idx:03d}",
                "file": rel_path.as_posix(),
                "pose": {
                    "position": [0.0, 0.0, 0.0],
                    "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
                },
                "scale": [1.0, 1.0, 1.0],
                "color_rgba": [float(c) for c in cfg.obstacle_color_rgba],
            }
        )

    items_payload: List[Dict[str, object]] = []
    for entry, mesh_rels in item_rel_entries:
        items_payload.append(
            {
                "id": str(entry.name),
                "meshes": [rel_path.as_posix() for rel_path in mesh_rels],
                "pose": entry.resting_pose.to_dict(),
                "scale": [1.0, 1.0, 1.0],
                "color_rgba": [float(c) for c in entry.color_rgba],
            }
        )

    standing_joints: Dict[str, float] = {}
    for joint_name, joint_val in scene_meta.standing_joints.items():
        val = float(joint_val)
        if not math.isfinite(val):
            raise ValueError(
                f"standing_joints['{joint_name}'] must be finite, got {joint_val}"
            )
        standing_joints[str(joint_name)] = val

    payload: Dict[str, object] = {
        "schema_version": MOVEIT_SCENE_SCHEMA_VERSION,
        "scene_name": str(scene_meta.scene_name),
        "frame_id": "world",
        "robot_root_frame": "pelvis",
        "T_world_pelvis": [[float(c) for c in row] for row in t_wp],
        "standing_joints": standing_joints,
        "primitives": primitives,
        "meshes": meshes,
        "items": items_payload,
    }
    primitive_ids = [str(p["id"]) for p in primitives]
    mesh_ids = [str(m["id"]) for m in meshes]
    item_ids = [str(it["id"]) for it in items_payload]
    return payload, primitive_ids, mesh_ids, item_ids


def export_moveit_scene(
    scene_dir: Path | str,
    *,
    output_dir: Optional[Path | str] = None,
    items: Optional[Sequence[str]] = None,
    config: Optional[MoveItExportConfig] = None,
) -> MoveItExportResult:
    """Export a MoveIt 2 scene.yaml manifest and STL collision meshes."""
    cfg = config or MoveItExportConfig()
    if cfg.floor_size_xy_m[0] <= 0.0 or cfg.floor_size_xy_m[1] <= 0.0:
        raise ValueError(f"floor_size_xy_m must be positive, got {cfg.floor_size_xy_m}")
    if cfg.floor_thickness_m <= 0.0:
        raise ValueError(
            f"floor_thickness_m must be positive, got {cfg.floor_thickness_m}"
        )

    resolved_scene_dir = Path(scene_dir)
    scene_meta = load_scene_meta(resolved_scene_dir / "scene_meta.yaml")

    belt = scene_meta.conveyor_belt
    if not all(float(s) > 0.0 for s in belt.size_xyz):
        raise ValueError(
            f"conveyor_belt.size_xyz dimensions must be positive, got {belt.size_xyz}"
        )

    moveit_dir = (
        Path(output_dir) if output_dir is not None else resolved_scene_dir / "moveit"
    )
    moveit_dir.mkdir(parents=True, exist_ok=True)
    meshes_dir = moveit_dir / "meshes"

    _, col_mesh_paths = resolve_obstacle_asset_paths(
        resolved_scene_dir, scene_meta, require_visual=False
    )
    exported_stls, rel_stl_paths = _export_collision_stls(col_mesh_paths, meshes_dir)

    selected_entries = select_scene_items(scene_meta, items)
    resolved_items: List[Tuple[ItemCatalogEntry, List[Path]]] = []
    for entry in selected_entries:
        _, item_cols = resolve_item_asset_paths(
            resolved_scene_dir, entry, require_visual=False
        )
        resolved_items.append((entry, item_cols))
    item_stls, item_rel_entries = _export_item_collision_stls(
        resolved_items, meshes_dir
    )

    scene_payload, primitive_ids, mesh_ids, item_ids = _build_moveit_scene_dict(
        scene_meta, rel_stl_paths, item_rel_entries, cfg
    )
    scene_yaml_path = moveit_dir / "scene.yaml"
    with open(scene_yaml_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(scene_payload, handle, sort_keys=False)

    return MoveItExportResult(
        scene_dir=resolved_scene_dir,
        moveit_dir=moveit_dir,
        scene_yaml_path=scene_yaml_path,
        mesh_stl_paths=exported_stls,
        primitive_ids=primitive_ids,
        mesh_ids=mesh_ids,
        item_ids=item_ids,
        item_stl_paths=item_stls,
    )

"""On-disk bundle loaders and YAML/PLY serialization helpers."""

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import open3d as o3d
import trimesh
import yaml

from g1_scene_reconstructor.types import (
    CameraIntrinsics,
    ItemCatalogEntry,
    RawCapture,
    RgbdFrame,
    SceneMeta,
    validate_item_name,
)

SUPPORTED_RAW_CAPTURE_SCHEMA = 1
OBSTACLE_VISUAL_REL_PATH = Path("meshes") / "static_obstacles_visual.obj"
OBSTACLE_COLLISION_REL_DIR = Path("meshes") / "collision"


def load_raw_capture(capture_dir: Path | str) -> RawCapture:
    """Load a ROS-free raw_capture bundle emitted by g1_scene_capture."""
    root = Path(capture_dir)
    meta_path = root / "metadata.yaml"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing raw_capture metadata.yaml at {meta_path}")

    with open(meta_path, "r", encoding="utf-8") as handle:
        metadata = yaml.safe_load(handle)
    if not isinstance(metadata, dict):
        raise ValueError(f"Invalid metadata.yaml structure in {meta_path}")

    schema_version = int(metadata.get("schema_version", 0))
    if schema_version != SUPPORTED_RAW_CAPTURE_SCHEMA:
        raise ValueError(
            f"Unsupported raw_capture schema_version={schema_version}; "
            f"expected {SUPPORTED_RAW_CAPTURE_SCHEMA}"
        )

    root_frame = str(metadata.get("root_frame", ""))
    if root_frame != "pelvis":
        raise ValueError(f"raw_capture root_frame must be 'pelvis', got '{root_frame}'")

    lidar_path = root / "lidar" / "points_pelvis.npy"
    if not lidar_path.is_file():
        raise FileNotFoundError(f"Missing LiDAR cloud at {lidar_path}")
    lidar_points = np.load(lidar_path).astype(np.float32)
    if lidar_points.ndim != 2 or lidar_points.shape[1] != 3:
        raise ValueError(
            f"Expected (N, 3) points in {lidar_path}, got {lidar_points.shape}"
        )

    rgbd_frames: List[RgbdFrame] = []
    rgbd_dir = root / "rgbd"
    rgbd_frame_paths = sorted(rgbd_dir.glob("frame_*.npz")) if rgbd_dir.is_dir() else []
    rgbd_summary = metadata.get("rgbd_summary")
    if isinstance(rgbd_summary, dict) and rgbd_summary.get("frame_count") is not None:
        expected_rgbd_count = int(rgbd_summary["frame_count"])
        if len(rgbd_frame_paths) != expected_rgbd_count:
            raise ValueError(
                f"RGB-D frame count mismatch in raw_capture bundle '{root}': "
                f"metadata.yaml declares rgbd_summary.frame_count={expected_rgbd_count}, "
                f"but found {len(rgbd_frame_paths)} frame_*.npz files in '{rgbd_dir}'. "
                "Re-extract the bag into a clean output directory."
            )

    for frame_path in rgbd_frame_paths:
        with np.load(frame_path) as data:
            rgbd_frames.append(
                RgbdFrame(
                    rgb=np.asarray(data["rgb"], dtype=np.uint8),
                    depth_m=np.asarray(data["depth_m"], dtype=np.float32),
                    T_pelvis_camera=np.asarray(
                        data["T_pelvis_camera"], dtype=np.float64
                    ),
                    color_stamp_ns=int(data.get("color_stamp_ns", 0)),
                    depth_stamp_ns=int(data.get("depth_stamp_ns", 0)),
                )
            )

    intrinsics_raw = metadata.get("camera_intrinsics", {})
    color_intrinsics: Optional[CameraIntrinsics] = None
    if isinstance(intrinsics_raw, dict) and isinstance(
        intrinsics_raw.get("color"), dict
    ):
        color_intrinsics = CameraIntrinsics.from_dict(intrinsics_raw["color"])

    kinematic_transforms: Dict[str, np.ndarray] = {}
    raw_kine = metadata.get("kinematic_transforms", {})
    if isinstance(raw_kine, dict):
        for frame_name, mat in raw_kine.items():
            kinematic_transforms[str(frame_name)] = np.asarray(mat, dtype=np.float64)

    positions_by_name: Dict[str, float] = {}
    joint_states = metadata.get("joint_states", {})
    if isinstance(joint_states, dict):
        raw_pos = joint_states.get("positions_by_name", {})
        if isinstance(raw_pos, dict):
            positions_by_name = {str(k): float(v) for k, v in raw_pos.items()}

    gravity_dir: Optional[np.ndarray] = None
    imu_summary = metadata.get("imu_summary", {})
    if isinstance(imu_summary, dict):
        raw_g = imu_summary.get("gravity_direction_pelvis")
        if isinstance(raw_g, list) and len(raw_g) == 3:
            g_arr = np.asarray(raw_g, dtype=np.float64)
            norm = float(np.linalg.norm(g_arr))
            if norm > 1e-9:
                gravity_dir = g_arr / norm

    return RawCapture(
        capture_dir=root,
        schema_version=schema_version,
        mode=str(metadata.get("mode", "static")),
        root_frame=root_frame,
        scene_name=(
            str(metadata["scene_name"])
            if metadata.get("scene_name") is not None
            else None
        ),
        item_name=(
            str(metadata["item_name"])
            if metadata.get("item_name") is not None
            else None
        ),
        lidar_points_pelvis=lidar_points,
        rgbd_frames=rgbd_frames,
        color_intrinsics=color_intrinsics,
        kinematic_transforms=kinematic_transforms,
        positions_by_name=positions_by_name,
        gravity_direction_pelvis=gravity_dir,
        metadata=metadata,
    )


def save_scene_meta(scene_meta: SceneMeta, path: Path | str) -> Path:
    """Write canonical SceneMeta to scene_meta.yaml."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(scene_meta.to_dict(), handle, sort_keys=False)
    return out_path


def load_scene_meta(path: Path | str) -> SceneMeta:
    """Load canonical SceneMeta from scene_meta.yaml."""
    meta_path = Path(path)
    with open(meta_path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid scene_meta.yaml at {meta_path}")
    return SceneMeta.from_dict(data)


def save_point_cloud_ply(
    points: np.ndarray, colors: Optional[np.ndarray], path: Path | str
) -> Path:
    """Write an (N, 3) point cloud and optional float [0, 1] RGB colors to PLY."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    if colors is not None and len(colors) == len(points):
        col = np.clip(np.asarray(colors, dtype=np.float64), 0.0, 1.0)
        pcd.colors = o3d.utility.Vector3dVector(col)
    o3d.io.write_point_cloud(out_path, pcd)
    return out_path


def cleanup_obstacle_mesh_outputs(output_dir: Path | str) -> None:
    """Remove stale obstacle visual and collision files under output_dir."""
    out_dir = Path(output_dir)
    visual_path = out_dir / OBSTACLE_VISUAL_REL_PATH
    collision_dir = out_dir / OBSTACLE_COLLISION_REL_DIR
    if visual_path.is_file():
        visual_path.unlink()
    if collision_dir.is_dir():
        for stale in collision_dir.glob("static_obstacle_hull_*"):
            if stale.is_file():
                stale.unlink()


def save_visual_obj(mesh: o3d.geometry.TriangleMesh, path: Path | str) -> Path:
    """Write colored visual OBJ without triggering Open3D triangle-normal warnings."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_mesh = o3d.geometry.TriangleMesh(mesh)
    export_mesh.triangle_normals = o3d.utility.Vector3dVector([])
    if len(export_mesh.vertices) > 0 and not export_mesh.has_vertex_normals():
        export_mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(
        out_path,
        export_mesh,
        write_ascii=True,
        write_vertex_normals=True,
        write_vertex_colors=True,
        write_triangle_uvs=False,
    )
    return out_path


def save_obstacle_visual_obj(mesh: o3d.geometry.TriangleMesh, path: Path | str) -> Path:
    """Backward-compatible alias for save_visual_obj."""
    return save_visual_obj(mesh, path)


def resolve_scene_meta_path(scene_dir_or_meta: Path | str) -> Tuple[Path, Path]:
    """Resolve <scene_dir> or <scene_dir>/scene_meta.yaml to (scene_dir, meta)."""
    candidate = Path(scene_dir_or_meta)
    if candidate.is_file():
        return candidate.parent, candidate
    meta_path = candidate / "scene_meta.yaml"
    if meta_path.is_file():
        return candidate, meta_path
    raise FileNotFoundError(
        f"Could not find scene_meta.yaml at {candidate} or {meta_path}"
    )


def cleanup_item_mesh_outputs(scene_dir: Path | str, item_name: str) -> None:
    """Remove stale visual and collision meshes for one cataloged item."""
    validated = validate_item_name(item_name)
    meshes_dir = Path(scene_dir) / "items" / validated / "meshes"
    visual_path = meshes_dir / "visual.obj"
    collision_dir = meshes_dir / "collision"
    if visual_path.is_file():
        visual_path.unlink()
    if collision_dir.is_dir():
        for stale in collision_dir.glob("*"):
            if stale.is_file():
                stale.unlink()


def save_collision_hulls(
    hulls: Sequence[trimesh.Trimesh],
    collision_dir: Path | str,
    *,
    stem_prefix: str = "hull",
) -> Tuple[List[Path], List[Path]]:
    """Export convex collision hulls in both OBJ and STL formats."""
    col_dir = Path(collision_dir)
    obj_paths: List[Path] = []
    stl_paths: List[Path] = []
    if not hulls:
        return obj_paths, stl_paths

    col_dir.mkdir(parents=True, exist_ok=True)
    for idx, hull in enumerate(hulls):
        stem = f"{stem_prefix}_{idx:03d}"
        obj_path = col_dir / f"{stem}.obj"
        stl_path = col_dir / f"{stem}.stl"
        hull.export(str(obj_path))
        hull.export(str(stl_path))
        obj_paths.append(obj_path)
        stl_paths.append(stl_path)
    return obj_paths, stl_paths


def save_obstacle_collision_hulls(
    hulls: Sequence[trimesh.Trimesh], collision_dir: Path | str
) -> Tuple[List[Path], List[Path]]:
    """Export static obstacle convex collision hulls in OBJ and STL formats."""
    return save_collision_hulls(
        hulls, collision_dir, stem_prefix="static_obstacle_hull"
    )


def select_scene_items(
    scene_meta: SceneMeta,
    item_names: Optional[Sequence[str]] = None,
) -> List[ItemCatalogEntry]:
    """Select enabled items (or an explicit list of cataloged items)."""
    if item_names is None:
        return [entry for _, entry in sorted(scene_meta.items.items()) if entry.enabled]

    selected: List[ItemCatalogEntry] = []
    seen: set[str] = set()
    available = sorted(scene_meta.items.keys())
    for raw_name in item_names:
        name = str(raw_name).strip()
        if name not in scene_meta.items:
            raise KeyError(
                f"Unknown item '{name}' in scene_meta.yaml (available: {available})"
            )
        if name not in seen:
            seen.add(name)
            selected.append(scene_meta.items[name])
    return selected


def resolve_item_asset_paths(
    scene_dir: Path,
    entry: ItemCatalogEntry,
    *,
    require_visual: bool = True,
) -> Tuple[Optional[Path], List[Path]]:
    """Resolve visual and collision mesh paths for one cataloged item."""
    vis_path: Optional[Path] = None
    vis_candidate = scene_dir / entry.visual_mesh
    if vis_candidate.is_file():
        vis_path = vis_candidate
    elif require_visual:
        raise FileNotFoundError(
            f"Missing visual mesh '{entry.visual_mesh}' for item '{entry.name}' "
            f"at {vis_candidate}"
        )

    rel_list = (
        entry.collision_meshes_stl
        if entry.collision_meshes_stl
        else entry.collision_meshes_obj
    )
    if not rel_list:
        raise ValueError(f"Item '{entry.name}' has no collision meshes configured")

    col_paths: List[Path] = []
    for rel in rel_list:
        candidate = scene_dir / rel
        if not candidate.is_file():
            raise FileNotFoundError(
                f"Missing collision mesh '{rel}' for item '{entry.name}' at {candidate}"
            )
        col_paths.append(candidate)
    return vis_path, col_paths


def resolve_obstacle_asset_paths(
    scene_dir: Path,
    scene_meta: SceneMeta,
    *,
    require_visual: bool = True,
) -> Tuple[Optional[Path], List[Path]]:
    """Resolve static obstacle visual and collision mesh paths in scene_dir."""
    vis_path: Optional[Path] = None
    vis_rel = scene_meta.artifacts.get("static_obstacles_visual_mesh")
    if isinstance(vis_rel, str) and vis_rel:
        candidate = scene_dir / vis_rel
        if candidate.is_file():
            vis_path = candidate
        elif require_visual:
            raise FileNotFoundError(
                f"Missing static obstacle visual mesh '{vis_rel}' at {candidate}"
            )

    col_paths: List[Path] = []
    for key in (
        "static_obstacles_collision_meshes_stl",
        "static_obstacles_collision_meshes_obj",
    ):
        raw_list = scene_meta.artifacts.get(key)
        if raw_list is None:
            continue
        if not isinstance(raw_list, list):
            raise ValueError(f"{key} must be a list of relative mesh paths")
        for rel in raw_list:
            if not isinstance(rel, str) or not rel:
                raise ValueError(
                    f"{key} entries must be non-empty path strings, got {rel!r}"
                )
            candidate = scene_dir / rel
            if not candidate.is_file():
                raise FileNotFoundError(
                    f"Missing static obstacle collision mesh '{rel}' at {candidate}"
                )
            col_paths.append(candidate)
        break
    return vis_path, col_paths

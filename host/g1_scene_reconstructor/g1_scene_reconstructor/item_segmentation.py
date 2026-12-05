"""Above-belt pickable item segmentation, watertight meshing, and CoACD."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import open3d as o3d
from scipy import ndimage
from scipy.spatial.transform import Rotation
import trimesh

from g1_scene_reconstructor.fusion import fuse_sensors
from g1_scene_reconstructor.geometry import transform_points
from g1_scene_reconstructor.io import (
    cleanup_item_mesh_outputs,
    load_raw_capture,
    load_scene_meta,
    resolve_scene_meta_path,
    save_collision_hulls,
    save_obstacle_visual_obj,
    save_scene_meta,
    validate_item_name,
)
from g1_scene_reconstructor.kinematics import compute_g1_link_transforms
from g1_scene_reconstructor.obstacle_mesh import (
    _build_convex_hull_trimesh,
    _finalize_visual_mesh,
    _normalize_colors,
    build_voxel_surface_mesh_from_occupied,
    decompose_mesh_coacd,
)
from g1_scene_reconstructor.types import (
    ConveyorBeltBox,
    ItemCatalogEntry,
    ItemPose,
    ItemReconstructionConfig,
    ItemReconstructionResult,
)


def _o3d_mesh_to_trimesh(mesh: o3d.geometry.TriangleMesh) -> trimesh.Trimesh:
    """Convert an Open3D TriangleMesh into a Trimesh for watertightness checks."""
    return trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices, dtype=np.float64),
        faces=np.asarray(mesh.triangles, dtype=np.int64),
        process=True,
    )


def _resolve_voxel_grid_pinches(
    grid: np.ndarray, *, max_passes: int = 16
) -> np.ndarray:
    """Resolve 2x2 diagonal checkerboards across all axes for manifold edges."""
    padded = np.pad(
        np.asarray(grid, dtype=bool),
        pad_width=1,
        mode="constant",
        constant_values=False,
    )
    for _ in range(max_passes):
        changed = False
        for axis in range(3):
            sl = np.moveaxis(padded, axis, 0)
            a00 = sl[:, :-1, :-1]
            a01 = sl[:, :-1, 1:]
            a10 = sl[:, 1:, :-1]
            a11 = sl[:, 1:, 1:]
            diag1 = a00 & a11 & (~a01) & (~a10)
            diag2 = a01 & a10 & (~a00) & (~a11)
            if np.any(diag1):
                a01[diag1] = True
                changed = True
            if np.any(diag2):
                a00[diag2] = True
                changed = True
        if not changed:
            break
    return padded[1:-1, 1:-1, 1:-1]


def _crop_points_above_belt(
    points_world: np.ndarray,
    colors: Optional[np.ndarray],
    belt: ConveyorBeltBox,
    cfg: ItemReconstructionConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """Transform world points into belt-top frame and crop strictly above belt."""
    pts = np.asarray(points_world, dtype=np.float64)
    if len(pts) == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)

    cols = _normalize_colors(colors, len(pts))
    r_wb = np.asarray(belt.T_world_belt[:3, :3], dtype=np.float64)
    belt_top_center = np.array(
        [
            float(belt.T_world_belt[0, 3]),
            float(belt.T_world_belt[1, 3]),
            float(belt.top_z_world),
        ],
        dtype=np.float64,
    )
    local_pts = (pts - belt_top_center) @ r_wb
    sx, sy, _ = belt.size_xyz
    mask = (
        (np.abs(local_pts[:, 0]) <= 0.5 * float(sx) + float(cfg.belt_xy_margin_m))
        & (np.abs(local_pts[:, 1]) <= 0.5 * float(sy) + float(cfg.belt_xy_margin_m))
        & (local_pts[:, 2] > float(cfg.belt_z_margin_m))
        & (local_pts[:, 2] <= float(cfg.max_height_above_belt_m))
    )
    return (
        np.asarray(local_pts[mask], dtype=np.float64),
        np.asarray(cols[mask], dtype=np.float64),
    )


def _select_item_cluster(
    local_pts: np.ndarray,
    local_cols: np.ndarray,
    cfg: ItemReconstructionConfig,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Denoise cropped above-belt points and isolate the target item via DBSCAN."""
    min_required = max(1, int(cfg.dbscan_min_points), int(cfg.min_cluster_points))
    if len(local_pts) < min_required:
        raise ValueError(
            "No item points above belt after cropping "
            f"({len(local_pts)} points < {min_required})"
        )

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(local_pts)
    if int(cfg.sor_nb_neighbors) > 0 and len(local_pts) > int(cfg.sor_nb_neighbors):
        pcd, inlier_idx = pcd.remove_statistical_outlier(
            nb_neighbors=int(cfg.sor_nb_neighbors),
            std_ratio=float(cfg.sor_std_ratio),
        )
        idx_arr = np.asarray(inlier_idx, dtype=np.int64)
        local_pts = local_pts[idx_arr]
        local_cols = local_cols[idx_arr]
        if len(local_pts) < min_required:
            raise ValueError(
                f"No item cluster remained after denoising ({len(local_pts)} points)"
            )

    labels = np.asarray(
        pcd.cluster_dbscan(
            eps=float(cfg.dbscan_eps_m),
            min_points=int(cfg.dbscan_min_points),
            print_progress=False,
        ),
        dtype=np.int64,
    )
    candidates: List[
        Tuple[bool, int, float, Tuple[float, float, float], np.ndarray]
    ] = []
    resting_limit = float(cfg.belt_z_margin_m) + float(cfg.max_resting_gap_m)
    for lbl in np.unique(labels):
        if lbl < 0:
            continue
        mask = labels == lbl
        count = int(np.sum(mask))
        if count < int(cfg.min_cluster_points):
            continue
        cluster_pts = local_pts[mask]
        min_z = float(np.min(cluster_pts[:, 2]))
        centroid = np.mean(cluster_pts, axis=0)
        xy_dist = float(np.hypot(centroid[0], centroid[1]))
        candidates.append(
            (
                min_z <= resting_limit,
                count,
                xy_dist,
                (
                    round(float(centroid[0]), 4),
                    round(float(centroid[1]), 4),
                    round(float(centroid[2]), 4),
                ),
                mask,
            )
        )

    if not candidates:
        raise ValueError(
            "No item cluster met DBSCAN size threshold above the conveyor belt"
        )

    resting_candidates = [c for c in candidates if c[0]]
    pool = resting_candidates if resting_candidates else candidates
    # Largest point count first, then closest to belt center, then rounded centroid.
    pool.sort(key=lambda item: (-item[1], item[2], item[3]))
    winner_mask = pool[0][4]
    return local_pts[winner_mask], local_cols[winner_mask], len(candidates)


def _build_watertight_item_mesh(
    cluster_pts_belt_top: np.ndarray,
    cluster_cols: np.ndarray,
    cfg: ItemReconstructionConfig,
) -> Tuple[o3d.geometry.TriangleMesh, np.ndarray, Tuple[float, float, float]]:
    """Build a watertight centered colored item mesh and return belt-top origin."""
    voxel_size = float(cfg.voxel_size_m)
    ijk = np.floor(cluster_pts_belt_top / voxel_size).astype(np.int64)
    if cfg.extrude_bottom_to_belt:
        ijk[:, 2] = np.maximum(ijk[:, 2], 0)

    unique_ijk, inv = np.unique(ijk, axis=0, return_inverse=True)
    voxel_colors = np.zeros((len(unique_ijk), 3), dtype=np.float64)
    np.add.at(voxel_colors, inv, cluster_cols)
    counts = np.bincount(inv)
    voxel_colors /= counts[:, None]

    color_map: Dict[Tuple[int, int, int], np.ndarray] = {
        (int(row[0]), int(row[1]), int(row[2])): voxel_colors[idx]
        for idx, row in enumerate(unique_ijk)
    }
    fallback_color = np.mean(voxel_colors, axis=0)

    if cfg.extrude_bottom_to_belt:
        col_heights: Dict[Tuple[int, int], Tuple[int, np.ndarray]] = {}
        for row in unique_ijk:
            ix, iy, iz = int(row[0]), int(row[1]), int(row[2])
            col_key = (ix, iy)
            prev = col_heights.get(col_key)
            if prev is None or iz > prev[0]:
                col_heights[col_key] = (iz, color_map[(ix, iy, iz)])
        extruded_rows: List[Tuple[int, int, int]] = []
        for (ix, iy), (max_iz, top_col) in col_heights.items():
            for iz in range(0, max_iz + 1):
                key = (ix, iy, iz)
                extruded_rows.append(key)
                if key not in color_map:
                    color_map[key] = top_col
        base_ijk = np.asarray(extruded_rows, dtype=np.int64)
    else:
        base_ijk = unique_ijk

    mins = base_ijk.min(axis=0)
    maxs = base_ijk.max(axis=0)
    shape = (
        int(maxs[0] - mins[0] + 1),
        int(maxs[1] - mins[1] + 1),
        int(maxs[2] - mins[2] + 1),
    )
    grid = np.zeros(shape, dtype=bool)
    rel = base_ijk - mins
    grid[rel[:, 0], rel[:, 1], rel[:, 2]] = True

    grid_cells = shape[0] * shape[1] * shape[2]
    if (
        cfg.fill_interior_holes
        and grid_cells <= int(cfg.max_fill_grid_cells)
        and min(shape) >= 3
    ):
        grid = ndimage.binary_fill_holes(grid)

    grid = _resolve_voxel_grid_pinches(grid)
    occupied_ijk = np.argwhere(grid) + mins

    mesh = build_voxel_surface_mesh_from_occupied(
        occupied_ijk, color_map, fallback_color, voxel_size
    )
    if len(mesh.triangles) < 4:
        raise ValueError("Segmented item cluster produced an empty surface mesh")

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    local_origin = 0.5 * (vmin + vmax)
    size_xyz = (
        float(vmax[0] - vmin[0]),
        float(vmax[1] - vmin[1]),
        float(vmax[2] - vmin[2]),
    )
    if any(dim <= 0.0 for dim in size_xyz):
        raise ValueError(f"Reconstructed item has degenerate bounds: {size_xyz}")

    mesh.translate(-local_origin)
    centered_pts = cluster_pts_belt_top - local_origin
    mesh = _finalize_visual_mesh(mesh, centered_pts, cluster_cols)

    raw_tris = int(len(mesh.triangles))
    if raw_tris > int(cfg.visual_target_triangles):
        target_tris = min(
            int(cfg.visual_target_triangles),
            max(
                int(cfg.visual_min_triangles),
                int(round(raw_tris * float(cfg.visual_decimation_ratio))),
            ),
        )
        if 4 <= target_tris < raw_tris:
            decimated = mesh.simplify_quadric_decimation(
                target_number_of_triangles=target_tris
            )
            decimated = _finalize_visual_mesh(decimated, centered_pts, cluster_cols)
            if len(decimated.triangles) >= 4:
                tm_dec = _o3d_mesh_to_trimesh(decimated)
                if tm_dec.is_watertight and abs(float(tm_dec.volume)) > 0.0:
                    mesh = decimated

    tm_final = _o3d_mesh_to_trimesh(mesh)
    if not tm_final.is_watertight:
        raise ValueError("Reconstructed item visual mesh is not watertight")

    return mesh, local_origin, size_xyz


def reconstruct_item(
    capture_dir: Path | str,
    scene_dir_or_meta: Path | str,
    *,
    item_name: Optional[str] = None,
    mass_kg: Optional[float] = None,
    config: Optional[ItemReconstructionConfig] = None,
) -> ItemReconstructionResult:
    """Segment an item above the fitted belt, mesh + CoACD it, and update scene_meta."""
    cfg = config or ItemReconstructionConfig()
    resolved_mass = float(cfg.default_mass_kg if mass_kg is None else mass_kg)
    if not np.isfinite(resolved_mass) or resolved_mass <= 0.0:
        raise ValueError(f"mass_kg must be positive and finite, got {resolved_mass}")

    capture = load_raw_capture(capture_dir)
    raw_name = item_name if item_name is not None else (capture.item_name or "")
    resolved_item_name = validate_item_name(raw_name)

    scene_dir, scene_meta_path = resolve_scene_meta_path(scene_dir_or_meta)
    scene_meta = load_scene_meta(scene_meta_path)

    link_transforms = compute_g1_link_transforms(
        capture.positions_by_name, urdf_path=cfg.self_filter.urdf_path
    )
    fused = fuse_sensors(
        capture,
        link_transforms,
        self_filter_config=cfg.self_filter,
        fusion_config=cfg.fusion,
    )
    pts_world = transform_points(
        fused.fused_points_pelvis, scene_meta.T_world_pelvis, dtype=np.float64
    )

    cropped_pts, cropped_cols = _crop_points_above_belt(
        pts_world, fused.fused_colors, scene_meta.conveyor_belt, cfg
    )
    cluster_pts, cluster_cols, candidate_count = _select_item_cluster(
        cropped_pts, cropped_cols, cfg
    )

    visual_mesh, local_origin_belt_top, size_xyz = _build_watertight_item_mesh(
        cluster_pts, cluster_cols, cfg
    )

    hulls = decompose_mesh_coacd(
        visual_mesh,
        input_max_triangles=cfg.coacd_input_max_triangles,
        threshold=cfg.coacd_threshold,
        max_convex_hull=cfg.coacd_max_convex_hull,
        preprocess_resolution=cfg.coacd_preprocess_resolution,
        max_ch_vertex=cfg.coacd_max_ch_vertex,
        seed=cfg.coacd_seed,
        min_hull_volume_m3=cfg.min_hull_volume_m3,
    )
    if not hulls:
        fallback_hull = _build_convex_hull_trimesh(
            np.asarray(visual_mesh.vertices, dtype=np.float64)
        )
        if fallback_hull is None:
            raise ValueError(
                "CoACD and convex-hull fallback produced 0 valid collision hulls "
                f"for '{resolved_item_name}'"
            )
        hulls = [fallback_hull]

    cleanup_item_mesh_outputs(scene_dir, resolved_item_name)
    item_dir = scene_dir / "items" / resolved_item_name
    meshes_dir = item_dir / "meshes"
    visual_mesh_path = save_obstacle_visual_obj(visual_mesh, meshes_dir / "visual.obj")
    col_obj_paths, col_stl_paths = save_collision_hulls(
        hulls, meshes_dir / "collision", stem_prefix="hull"
    )

    belt = scene_meta.conveyor_belt
    r_wb = np.asarray(belt.T_world_belt[:3, :3], dtype=np.float64)
    belt_top_center = np.array(
        [
            float(belt.T_world_belt[0, 3]),
            float(belt.T_world_belt[1, 3]),
            float(belt.top_z_world),
        ],
        dtype=np.float64,
    )
    resting_pos_world = belt_top_center + r_wb @ local_origin_belt_top
    resting_quat_xyzw = Rotation.from_matrix(r_wb).as_quat()

    mean_rgb = np.mean(np.asarray(visual_mesh.vertex_colors, dtype=np.float64), axis=0)
    mean_rgb = np.clip(mean_rgb, 0.0, 1.0)
    color_rgba = (float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2]), 1.0)

    entry = ItemCatalogEntry(
        name=resolved_item_name,
        visual_mesh=visual_mesh_path.relative_to(scene_dir).as_posix(),
        collision_meshes_obj=[
            p.relative_to(scene_dir).as_posix() for p in col_obj_paths
        ],
        collision_meshes_stl=[
            p.relative_to(scene_dir).as_posix() for p in col_stl_paths
        ],
        resting_pose=ItemPose(
            position=(
                float(resting_pos_world[0]),
                float(resting_pos_world[1]),
                float(resting_pos_world[2]),
            ),
            orientation_xyzw=(
                float(resting_quat_xyzw[0]),
                float(resting_quat_xyzw[1]),
                float(resting_quat_xyzw[2]),
                float(resting_quat_xyzw[3]),
            ),
        ),
        size_xyz=size_xyz,
        mass_kg=resolved_mass,
        friction=(
            float(cfg.default_friction[0]),
            float(cfg.default_friction[1]),
            float(cfg.default_friction[2]),
        ),
        color_rgba=color_rgba,
        enabled=True,
    )
    scene_meta.items[resolved_item_name] = entry
    save_scene_meta(scene_meta, scene_meta_path)

    return ItemReconstructionResult(
        scene_dir=scene_dir,
        scene_meta_path=scene_meta_path,
        item_name=resolved_item_name,
        item_dir=item_dir,
        entry=entry,
        visual_mesh_path=visual_mesh_path,
        collision_obj_paths=col_obj_paths,
        collision_stl_paths=col_stl_paths,
        cropped_point_count=int(len(cropped_pts)),
        cluster_point_count=int(len(cluster_pts)),
        candidate_cluster_count=int(candidate_count),
        visual_triangle_count=int(len(visual_mesh.triangles)),
        collision_hull_count=int(len(hulls)),
        visual_is_watertight=True,
    )

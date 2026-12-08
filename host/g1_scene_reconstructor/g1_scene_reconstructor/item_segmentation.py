"""Above-belt pickable item segmentation, watertight meshing, and CoACD."""

from dataclasses import dataclass, replace
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import open3d as o3d
from scipy import ndimage
from scipy.spatial.transform import Rotation
import trimesh

from g1_scene_reconstructor.fusion import fuse_sensors
from g1_scene_reconstructor.geometry import (
    refine_plane_svd,
    seed_open3d,
    transform_points,
)
from g1_scene_reconstructor.io import (
    cleanup_item_mesh_outputs,
    load_raw_capture,
    load_scene_meta,
    resolve_scene_meta_path,
    save_collision_hulls,
    save_scene_meta,
    save_visual_obj,
    validate_item_name,
)
from g1_scene_reconstructor.kinematics import compute_g1_link_transforms
from g1_scene_reconstructor.obstacle_mesh import (
    build_convex_hull_trimesh,
    build_filled_voxel_grid,
    build_voxel_surface_mesh_from_occupied,
    decimate_visual_mesh,
    decompose_mesh_coacd,
    finalize_visual_mesh,
    normalize_point_colors,
    o3d_mesh_to_trimesh,
    voxelize_colored_points,
)
from g1_scene_reconstructor.types import (
    ConveyorBeltBox,
    ItemCatalogEntry,
    ItemPose,
    ItemReconstructionConfig,
    ItemReconstructionResult,
    LocalBeltPlaneConfig,
)


@dataclass
class SegmentedItem:
    """Stateless in-memory item segmentation result in world frame."""

    visual_mesh: o3d.geometry.TriangleMesh
    collision_hulls: List[trimesh.Trimesh]
    resting_pose: ItemPose
    size_xyz: Tuple[float, float, float]
    color_rgba: Tuple[float, float, float, float]
    cropped_point_count: int
    cluster_point_count: int
    candidate_cluster_count: int
    visual_is_watertight: bool
    local_belt_plane_used: bool = False
    local_belt_plane_tilt_deg: float = 0.0
    local_belt_plane_inlier_count: int = 0


@dataclass(frozen=True)
class _BeltPlane:
    """Belt surface plane expressed in canonical belt_top coordinates."""

    normal: np.ndarray
    d: float
    inlier_count: int
    tilt_deg: float
    is_local: bool

    @classmethod
    def global_flat(cls) -> "_BeltPlane":
        """Return the canonical flat belt_top Z=0 plane."""
        return cls(
            normal=np.array([0.0, 0.0, 1.0], dtype=np.float64),
            d=0.0,
            inlier_count=0,
            tilt_deg=0.0,
            is_local=False,
        )

    def signed_heights(self, points_belt_top: np.ndarray) -> np.ndarray:
        """Return signed orthogonal heights above this plane."""
        return np.asarray(points_belt_top @ self.normal + self.d, dtype=np.float64)


@dataclass(frozen=True)
class _ClusterCandidate:
    """Scored DBSCAN cluster candidate above the conveyor belt."""

    near_belt: bool
    point_count: int
    xy_distance: float
    rounded_centroid: Tuple[float, float, float]
    mask: np.ndarray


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


def _validate_positive_finite(value: float, name: str) -> None:
    """Validate that a numeric parameter is finite and strictly positive."""
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be positive and finite, got {value}")


def _validate_non_negative_finite(value: float, name: str) -> None:
    """Validate that a numeric parameter is finite and non-negative."""
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and non-negative, got {value}")


def _validate_item_config(cfg: ItemReconstructionConfig) -> None:
    """Validate belt cropping margin, meshing voxel size, and local plane config."""
    _validate_non_negative_finite(cfg.belt_z_margin_m, "belt_z_margin_m")
    _validate_positive_finite(cfg.voxel_size_m, "voxel_size_m")

    lp = cfg.local_belt_plane
    _validate_positive_finite(lp.z_band_m, "local_belt_plane.z_band_m")
    _validate_positive_finite(lp.local_radius_m, "local_belt_plane.local_radius_m")
    _validate_non_negative_finite(
        lp.item_exclude_margin_m, "local_belt_plane.item_exclude_margin_m"
    )
    _validate_positive_finite(
        lp.ransac_distance_threshold_m, "local_belt_plane.ransac_distance_threshold_m"
    )
    if int(lp.ransac_iterations) < 1:
        raise ValueError(
            "local_belt_plane.ransac_iterations must be >= 1, "
            f"got {lp.ransac_iterations}"
        )
    if int(lp.min_inliers) < 3:
        raise ValueError(
            f"local_belt_plane.min_inliers must be >= 3, got {lp.min_inliers}"
        )
    _validate_non_negative_finite(lp.min_xy_span_m, "local_belt_plane.min_xy_span_m")
    max_tilt = float(lp.max_tilt_deg)
    if not math.isfinite(max_tilt) or max_tilt < 0.0 or max_tilt >= 89.0:
        raise ValueError(
            "local_belt_plane.max_tilt_deg must be finite in [0, 89), "
            f"got {lp.max_tilt_deg}"
        )


def _compute_xy_minor_span(points_xy: np.ndarray) -> float:
    """Return minor principal-axis span (meters) of 2D XY points."""
    pts = np.asarray(points_xy, dtype=np.float64)
    if len(pts) < 3:
        return 0.0
    centered = pts - np.mean(pts, axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    proj = centered @ vt.T
    return float(np.min(np.ptp(proj, axis=0)))


def _refine_plane_huber_irls(
    points: np.ndarray,
    init_normal: np.ndarray,
    init_d: float,
    delta: float,
    *,
    iterations: int = 3,
) -> Tuple[np.ndarray, float]:
    """Refine plane normal and offset via Huber-weighted orthogonal least squares."""
    pts = np.asarray(points, dtype=np.float64)
    normal = np.asarray(init_normal, dtype=np.float64)
    normal = normal / float(np.linalg.norm(normal))
    if normal[2] < 0.0:
        normal = -normal
        d = -float(init_d)
    else:
        d = float(init_d)

    safe_delta = max(float(delta), 1e-5)
    for _ in range(iterations):
        residuals = pts @ normal + d
        weights = 1.0 / np.maximum(1.0, np.abs(residuals) / safe_delta)
        w_sum = float(np.sum(weights))
        if w_sum <= 1e-12:
            break
        mean_pt = np.sum(pts * weights[:, None], axis=0) / w_sum
        weighted_centered = (pts - mean_pt) * np.sqrt(weights)[:, None]
        _, _, vt = np.linalg.svd(weighted_centered, full_matrices=False)
        cand_normal = np.asarray(vt[-1], dtype=np.float64)
        cand_norm = float(np.linalg.norm(cand_normal))
        if cand_norm <= 1e-12:
            break
        cand_normal = cand_normal / cand_norm
        if cand_normal[2] < 0.0:
            cand_normal = -cand_normal
        normal = cand_normal
        d = -float(np.dot(normal, mean_pt))
    return normal, d


def _fit_robust_belt_plane(
    candidate_pts: np.ndarray,
    plane_cfg: LocalBeltPlaneConfig,
    *,
    reject_if_points_below: bool = False,
    min_below_points: int = 0,
) -> Optional[_BeltPlane]:
    """Fit a near-horizontal belt plane with RANSAC + Huber IRLS refinement."""
    pts = np.asarray(candidate_pts, dtype=np.float64)
    min_inliers = max(3, int(plane_cfg.min_inliers))
    if len(pts) < min_inliers:
        return None
    if _compute_xy_minor_span(pts[:, :2]) < float(plane_cfg.min_xy_span_m):
        return None

    seed_open3d(int(plane_cfg.seed))
    dist_thr = float(plane_cfg.ransac_distance_threshold_m)
    max_tilt = float(plane_cfg.max_tilt_deg)
    min_span = float(plane_cfg.min_xy_span_m)
    up_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    remaining = pts
    for _ in range(5):
        if len(remaining) < min_inliers:
            return None
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(remaining)
        model, inliers = pcd.segment_plane(
            distance_threshold=dist_thr,
            ransac_n=3,
            num_iterations=int(plane_cfg.ransac_iterations),
        )
        if len(inliers) < min_inliers:
            return None

        raw_normal = np.asarray(model[:3], dtype=np.float64)
        raw_norm = float(np.linalg.norm(raw_normal))
        if raw_norm <= 1e-12:
            return None
        raw_normal = raw_normal / raw_norm
        if raw_normal[2] < 0.0:
            raw_normal = -raw_normal
        raw_tilt_deg = math.degrees(math.acos(np.clip(float(raw_normal[2]), -1.0, 1.0)))
        inlier_idx = np.asarray(inliers, dtype=np.int64)

        if raw_tilt_deg > 45.0:
            # Peel steep vertical surfaces (e.g., side walls/rails) and retry.
            keep_mask = np.ones((len(remaining),), dtype=bool)
            keep_mask[inlier_idx] = False
            remaining = remaining[keep_mask]
            continue
        if raw_tilt_deg > max_tilt:
            return None

        svd_normal, svd_d = refine_plane_svd(remaining[inlier_idx], up_z)
        gate_mask = np.abs(pts @ svd_normal + svd_d) <= dist_thr
        if int(np.sum(gate_mask)) < min_inliers:
            return None

        normal, d = _refine_plane_huber_irls(
            pts[gate_mask], svd_normal, svd_d, delta=0.5 * dist_thr
        )
        tilt_deg = math.degrees(math.acos(np.clip(float(normal[2]), -1.0, 1.0)))
        if tilt_deg > max_tilt:
            return None

        residuals = pts @ normal + d
        final_inliers = np.abs(residuals) <= dist_thr
        inlier_count = int(np.sum(final_inliers))
        if inlier_count < min_inliers:
            return None
        if _compute_xy_minor_span(pts[final_inliers, :2]) < min_span:
            return None

        if reject_if_points_below:
            below_thr = max(0.012, 2.0 * dist_thr)
            required = max(1, int(min_below_points))
            n_below = int(np.sum(residuals < -below_thr))
            n_above = int(np.sum(residuals > below_thr))
            plane_shifted = abs(float(d)) > 2.0 * dist_thr
            if (
                n_below >= required
                and n_above < required
                and (plane_shifted or n_below > 0.5 * inlier_count)
            ):
                return None

        return _BeltPlane(
            normal=normal,
            d=d,
            inlier_count=inlier_count,
            tilt_deg=tilt_deg,
            is_local=True,
        )
    return None


def _xy_bbox_mask(
    points: np.ndarray,
    xy_min: np.ndarray,
    xy_max: np.ndarray,
    margin: float,
) -> np.ndarray:
    """Return boolean mask of points inside [xy_min - margin, xy_max + margin]."""
    m = float(margin)
    return np.asarray(
        (points[:, 0] >= float(xy_min[0]) - m)
        & (points[:, 0] <= float(xy_max[0]) + m)
        & (points[:, 1] >= float(xy_min[1]) - m)
        & (points[:, 1] <= float(xy_max[1]) + m),
        dtype=bool,
    )


def _fit_local_plane_around_cluster(
    belt_xy_pts: np.ndarray,
    cluster_pts: np.ndarray,
    coarse_plane: _BeltPlane,
    plane_cfg: LocalBeltPlaneConfig,
) -> Optional[_BeltPlane]:
    """Fit a local belt plane to belt-surface points surrounding an item cluster."""
    xy_min = np.min(cluster_pts[:, :2], axis=0)
    xy_max = np.max(cluster_pts[:, :2], axis=0)
    in_outer = _xy_bbox_mask(
        belt_xy_pts, xy_min, xy_max, float(plane_cfg.local_radius_m)
    )
    in_inner = _xy_bbox_mask(
        belt_xy_pts, xy_min, xy_max, float(plane_cfg.item_exclude_margin_m)
    )
    coarse_h = coarse_plane.signed_heights(belt_xy_pts)
    in_band = np.abs(coarse_h) <= float(plane_cfg.z_band_m)
    surrounding_pts = belt_xy_pts[in_outer & (~in_inner) & in_band]
    return _fit_robust_belt_plane(surrounding_pts, plane_cfg)


def _rotation_align_normal_to_z(normal: np.ndarray) -> np.ndarray:
    """Return minimal 3x3 Rodrigues rotation aligning unit normal (+Z) to [0,0,1]."""
    nx, ny, nz = float(normal[0]), float(normal[1]), float(normal[2])
    if 1.0 - nz <= 1e-12:
        return np.eye(3, dtype=np.float64)
    skew = np.array(
        [
            [0.0, 0.0, -nx],
            [0.0, 0.0, -ny],
            [nx, ny, 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + skew + (skew @ skew) / (1.0 + nz)


def _level_points_to_canonical_belt_top(
    cluster_pts: np.ndarray, plane: _BeltPlane
) -> np.ndarray:
    """Rigidly level cluster points from the fitted local plane onto canonical Z=0."""
    if not plane.is_local or len(cluster_pts) == 0:
        return cluster_pts
    centroid = np.mean(cluster_pts, axis=0)
    h_centroid = float(np.dot(plane.normal, centroid) + plane.d)
    base_pivot = centroid - h_centroid * plane.normal
    r_align = _rotation_align_normal_to_z(plane.normal)
    target_pivot = np.array([base_pivot[0], base_pivot[1], 0.0], dtype=np.float64)
    return np.asarray(
        (cluster_pts - base_pivot) @ r_align.T + target_pivot, dtype=np.float64
    )


def _filter_points_in_belt_xy(
    points_world: np.ndarray,
    colors: Optional[np.ndarray],
    belt: ConveyorBeltBox,
    cfg: ItemReconstructionConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """Transform world points into canonical belt_top frame and filter by belt XY."""
    pts = np.asarray(points_world, dtype=np.float64)
    if len(pts) == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)

    cols = normalize_point_colors(colors, len(pts))
    local_pts = belt.world_to_belt_top(pts)
    sx, sy, _ = belt.size_xyz
    mask = (
        np.abs(local_pts[:, 0]) <= 0.5 * float(sx) + float(cfg.belt_xy_margin_m)
    ) & (np.abs(local_pts[:, 1]) <= 0.5 * float(sy) + float(cfg.belt_xy_margin_m))
    return (
        np.asarray(local_pts[mask], dtype=np.float64),
        np.asarray(cols[mask], dtype=np.float64),
    )


def _crop_points_above_plane(
    belt_top_pts: np.ndarray,
    colors: np.ndarray,
    plane: _BeltPlane,
    cfg: ItemReconstructionConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Crop belt_top points by signed height above the active belt plane."""
    if len(belt_top_pts) == 0:
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            np.empty((0,), dtype=np.float64),
        )
    heights = plane.signed_heights(belt_top_pts)
    mask = (heights > float(cfg.belt_z_margin_m)) & (
        heights <= float(cfg.max_height_above_belt_m)
    )
    return (
        np.asarray(belt_top_pts[mask], dtype=np.float64),
        np.asarray(colors[mask], dtype=np.float64),
        np.asarray(heights[mask], dtype=np.float64),
    )


def _rank_item_clusters(
    local_pts: np.ndarray,
    local_cols: np.ndarray,
    cfg: ItemReconstructionConfig,
    *,
    heights: Optional[np.ndarray] = None,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], int]:
    """Denoise cropped above-belt points and rank DBSCAN clusters."""
    min_required = max(1, int(cfg.dbscan_min_points), int(cfg.min_cluster_points))
    if len(local_pts) < min_required:
        raise ValueError(
            "No item points above belt after cropping "
            f"({len(local_pts)} points < {min_required})"
        )

    active_heights = (
        np.asarray(heights, dtype=np.float64)
        if heights is not None
        else np.asarray(local_pts[:, 2], dtype=np.float64)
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
        active_heights = active_heights[idx_arr]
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
    candidates: List[_ClusterCandidate] = []
    resting_limit = float(cfg.belt_z_margin_m) + float(cfg.max_resting_gap_m)
    for lbl in np.unique(labels):
        if lbl < 0:
            continue
        mask = labels == lbl
        count = int(np.sum(mask))
        if count < int(cfg.min_cluster_points):
            continue
        cluster_pts = local_pts[mask]
        min_h = float(np.min(active_heights[mask]))
        centroid = np.mean(cluster_pts, axis=0)
        xy_dist = float(np.hypot(centroid[0], centroid[1]))
        candidates.append(
            _ClusterCandidate(
                near_belt=min_h <= resting_limit,
                point_count=count,
                xy_distance=xy_dist,
                rounded_centroid=(
                    round(float(centroid[0]), 4),
                    round(float(centroid[1]), 4),
                    round(float(centroid[2]), 4),
                ),
                mask=mask,
            )
        )

    if not candidates:
        raise ValueError(
            "No item cluster met DBSCAN size threshold above the conveyor belt"
        )

    resting_candidates = [c for c in candidates if c.near_belt]
    pool = resting_candidates if resting_candidates else candidates
    # Largest point count first, then closest to belt center, then rounded centroid.
    pool.sort(
        key=lambda item: (-item.point_count, item.xy_distance, item.rounded_centroid)
    )
    ranked = [(local_pts[item.mask], local_cols[item.mask]) for item in pool]
    return ranked, len(candidates)


def _crop_and_rank_clusters(
    belt_top_pts: np.ndarray,
    colors: np.ndarray,
    plane: _BeltPlane,
    cfg: ItemReconstructionConfig,
) -> Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray]], int]:
    """Crop belt_top points above plane and return ranked clusters."""
    cropped_pts, cropped_cols, cropped_h = _crop_points_above_plane(
        belt_top_pts, colors, plane, cfg
    )
    ranked, candidate_count = _rank_item_clusters(
        cropped_pts, cropped_cols, cfg, heights=cropped_h
    )
    return cropped_pts, ranked, candidate_count


def _build_watertight_item_mesh(
    cluster_pts_belt_top: np.ndarray,
    cluster_cols: np.ndarray,
    cfg: ItemReconstructionConfig,
) -> Tuple[o3d.geometry.TriangleMesh, np.ndarray, Tuple[float, float, float]]:
    """Build a watertight centered colored item mesh and return belt-top origin."""
    voxel_size = float(cfg.voxel_size_m)
    unique_ijk, color_map, fallback_color = voxelize_colored_points(
        cluster_pts_belt_top,
        cluster_cols,
        voxel_size,
        clamp_min_z_zero=cfg.extrude_bottom_to_belt,
    )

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

    grid, mins = build_filled_voxel_grid(
        base_ijk,
        fill_interior_holes=False,
        max_fill_grid_cells=cfg.max_fill_grid_cells,
    )
    if cfg.fill_interior_holes and grid.size <= int(cfg.max_fill_grid_cells):
        padded = np.pad(grid, pad_width=1, mode="constant", constant_values=False)
        grid = ndimage.binary_closing(padded, structure=np.ones((3, 3, 3), dtype=bool))[
            1:-1, 1:-1, 1:-1
        ]
        if min(grid.shape) >= 3:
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
    if int(len(mesh.triangles)) > int(cfg.visual_target_triangles):
        mesh = decimate_visual_mesh(
            mesh,
            centered_pts,
            cluster_cols,
            target_triangles=cfg.visual_target_triangles,
            decimation_ratio=cfg.visual_decimation_ratio,
            min_triangles=cfg.visual_min_triangles,
            require_watertight=True,
        )
    else:
        mesh = finalize_visual_mesh(mesh, centered_pts, cluster_cols)

    tm_final = o3d_mesh_to_trimesh(mesh)
    if not tm_final.is_watertight:
        raise ValueError("Reconstructed item visual mesh is not watertight")

    return mesh, local_origin, size_xyz


def segment_item_above_belt(
    points_world: np.ndarray,
    colors: Optional[np.ndarray],
    conveyor_belt: ConveyorBeltBox,
    config: Optional[ItemReconstructionConfig] = None,
) -> SegmentedItem:
    """Segment a colored item above the belt into watertight visual mesh and hulls."""
    cfg = config or ItemReconstructionConfig()
    _validate_item_config(cfg)
    belt_xy_pts, belt_xy_cols = _filter_points_in_belt_xy(
        points_world, colors, conveyor_belt, cfg
    )

    lp_cfg = cfg.local_belt_plane
    if not lp_cfg.enabled:
        active_plane = _BeltPlane.global_flat()
        cropped_pts, ranked_clusters, candidate_count = _crop_and_rank_clusters(
            belt_xy_pts, belt_xy_cols, active_plane, cfg
        )
        cluster_pts, cluster_cols = ranked_clusters[0]
    else:
        band_mask = np.abs(belt_xy_pts[:, 2]) <= float(lp_cfg.z_band_m)
        coarse_plane = _fit_robust_belt_plane(
            belt_xy_pts[band_mask],
            lp_cfg,
            reject_if_points_below=True,
            min_below_points=int(cfg.min_cluster_points),
        )
        if coarse_plane is None:
            coarse_plane = _BeltPlane.global_flat()

        coarse_cropped_pts, coarse_ranked, coarse_cand_count = _crop_and_rank_clusters(
            belt_xy_pts, belt_xy_cols, coarse_plane, cfg
        )
        probe_limit = 1 if coarse_plane.is_local else 5
        resolved = False
        for cand_pts, cand_cols in coarse_ranked[:probe_limit]:
            local_plane = _fit_local_plane_around_cluster(
                belt_xy_pts, cand_pts, coarse_plane, lp_cfg
            )
            if local_plane is not None:
                xy_min = np.min(cand_pts[:, :2], axis=0)
                xy_max = np.max(cand_pts[:, :2], axis=0)
                win_mask = _xy_bbox_mask(
                    belt_xy_pts, xy_min, xy_max, float(lp_cfg.local_radius_m)
                )
                try:
                    cropped_pts, local_ranked, candidate_count = (
                        _crop_and_rank_clusters(
                            belt_xy_pts[win_mask],
                            belt_xy_cols[win_mask],
                            local_plane,
                            cfg,
                        )
                    )
                except ValueError:
                    continue
                cluster_pts, cluster_cols = local_ranked[0]
                active_plane = local_plane
                resolved = True
                break

            active_plane = _BeltPlane.global_flat()
            if coarse_plane.is_local:
                cropped_pts, fallback_ranked, candidate_count = _crop_and_rank_clusters(
                    belt_xy_pts, belt_xy_cols, active_plane, cfg
                )
                cluster_pts, cluster_cols = fallback_ranked[0]
            else:
                cropped_pts = coarse_cropped_pts
                cluster_pts = cand_pts
                cluster_cols = cand_cols
                candidate_count = coarse_cand_count
            resolved = True
            break

        if not resolved:
            raise ValueError(
                "No item points above belt after local belt-plane cropping"
            )

    leveled_cluster_pts = _level_points_to_canonical_belt_top(cluster_pts, active_plane)
    visual_mesh, local_origin_belt_top, size_xyz = _build_watertight_item_mesh(
        leveled_cluster_pts, cluster_cols, cfg
    )

    hulls = decompose_mesh_coacd(visual_mesh, coacd_config=cfg.coacd)
    if not hulls:
        fallback_hull = build_convex_hull_trimesh(
            np.asarray(visual_mesh.vertices, dtype=np.float64)
        )
        if fallback_hull is None:
            raise ValueError(
                "CoACD and convex-hull fallback produced 0 valid collision hulls "
                "for segmented item"
            )
        hulls = [fallback_hull]

    r_wb = np.asarray(conveyor_belt.T_world_belt[:3, :3], dtype=np.float64)
    resting_pos_world = conveyor_belt.belt_top_to_world(local_origin_belt_top)
    resting_quat_xyzw = Rotation.from_matrix(r_wb).as_quat()

    mean_rgb = np.mean(np.asarray(visual_mesh.vertex_colors, dtype=np.float64), axis=0)
    mean_rgb = np.clip(mean_rgb, 0.0, 1.0)
    color_rgba = (float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2]), 1.0)

    return SegmentedItem(
        visual_mesh=visual_mesh,
        collision_hulls=hulls,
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
        color_rgba=color_rgba,
        cropped_point_count=int(len(cropped_pts)),
        cluster_point_count=int(len(cluster_pts)),
        candidate_cluster_count=int(candidate_count),
        visual_is_watertight=True,
        local_belt_plane_used=active_plane.is_local,
        local_belt_plane_tilt_deg=float(active_plane.tilt_deg),
        local_belt_plane_inlier_count=int(active_plane.inlier_count),
    )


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
    _validate_item_config(cfg)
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
    effective_fusion = cfg.fusion
    if float(cfg.fusion.voxel_size_m) > 0.0:
        effective_fusion = replace(
            cfg.fusion,
            voxel_size_m=min(
                float(cfg.fusion.voxel_size_m),
                0.6 * float(cfg.voxel_size_m),
            ),
        )
    fused = fuse_sensors(
        capture,
        link_transforms,
        self_filter_config=cfg.self_filter,
        fusion_config=effective_fusion,
    )
    pts_world = transform_points(
        fused.fused_points_pelvis, scene_meta.T_world_pelvis, dtype=np.float64
    )

    segmented = segment_item_above_belt(
        pts_world,
        fused.fused_colors,
        scene_meta.conveyor_belt,
        config=cfg,
    )

    cleanup_item_mesh_outputs(scene_dir, resolved_item_name)
    item_dir = scene_dir / "items" / resolved_item_name
    meshes_dir = item_dir / "meshes"
    visual_mesh_path = save_visual_obj(segmented.visual_mesh, meshes_dir / "visual.obj")
    col_obj_paths, col_stl_paths = save_collision_hulls(
        segmented.collision_hulls, meshes_dir / "collision", stem_prefix="hull"
    )

    entry = ItemCatalogEntry(
        name=resolved_item_name,
        visual_mesh=visual_mesh_path.relative_to(scene_dir).as_posix(),
        collision_meshes_obj=[
            p.relative_to(scene_dir).as_posix() for p in col_obj_paths
        ],
        collision_meshes_stl=[
            p.relative_to(scene_dir).as_posix() for p in col_stl_paths
        ],
        resting_pose=segmented.resting_pose,
        size_xyz=segmented.size_xyz,
        mass_kg=resolved_mass,
        friction=(
            float(cfg.default_friction[0]),
            float(cfg.default_friction[1]),
            float(cfg.default_friction[2]),
        ),
        color_rgba=segmented.color_rgba,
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
        cropped_point_count=segmented.cropped_point_count,
        cluster_point_count=segmented.cluster_point_count,
        candidate_cluster_count=segmented.candidate_cluster_count,
        visual_triangle_count=int(len(segmented.visual_mesh.triangles)),
        collision_hull_count=len(segmented.collision_hulls),
        visual_is_watertight=segmented.visual_is_watertight,
        local_belt_plane_used=segmented.local_belt_plane_used,
        local_belt_plane_tilt_deg=segmented.local_belt_plane_tilt_deg,
        local_belt_plane_inlier_count=segmented.local_belt_plane_inlier_count,
    )

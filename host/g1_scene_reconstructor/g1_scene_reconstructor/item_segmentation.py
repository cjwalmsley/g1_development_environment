"""Above-belt pickable item segmentation, watertight meshing, and CoACD."""

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import open3d as o3d
from scipy import ndimage
from scipy.spatial.transform import Rotation
import trimesh

from g1_scene_reconstructor.belt_plane import (
    BeltPlane,
    compute_belt_leveling_transform,
    fit_local_plane_around_cluster,
    fit_robust_belt_plane,
    xy_bbox_mask,
)
from g1_scene_reconstructor.fusion import fuse_sensors
from g1_scene_reconstructor.geometry import transform_points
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
from g1_scene_reconstructor.primitive_fit import fit_item_primitive
from g1_scene_reconstructor.silhouette_completion import (
    complete_item_silhouette_from_rgbd,
)
from g1_scene_reconstructor.types import (
    ConveyorBeltBox,
    ItemCatalogEntry,
    ItemPose,
    ItemReconstructionConfig,
    ItemReconstructionResult,
    LocalBeltPlaneSummary,
    PrimitiveFitSummary,
    RawCapture,
    SilhouetteCompletionSummary,
    _validate_non_negative_finite,
    _validate_positive_finite,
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
    local_belt_plane: LocalBeltPlaneSummary = field(
        default_factory=LocalBeltPlaneSummary
    )
    silhouette_completion: SilhouetteCompletionSummary = field(
        default_factory=SilhouetteCompletionSummary
    )
    primitive_fit: PrimitiveFitSummary = field(default_factory=PrimitiveFitSummary)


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


def _validate_item_config(cfg: ItemReconstructionConfig) -> None:
    """Validate belt cropping margin, meshing voxel size, and sub-configs."""
    _validate_non_negative_finite(cfg.belt_z_margin_m, "belt_z_margin_m")
    _validate_positive_finite(cfg.voxel_size_m, "voxel_size_m")
    cfg.local_belt_plane.validate()
    cfg.silhouette.validate()
    cfg.primitive_fit.validate()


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
    plane: BeltPlane,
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
    plane: BeltPlane,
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
    *,
    item_capture: Optional[RawCapture] = None,
    empty_belt_capture: Optional[RawCapture] = None,
    T_world_pelvis: Optional[np.ndarray] = None,
    rgbd_icp_transform: Optional[np.ndarray] = None,
) -> SegmentedItem:
    """Segment a colored item above the belt into watertight visual mesh and hulls."""
    cfg = config or ItemReconstructionConfig()
    _validate_item_config(cfg)
    if empty_belt_capture is not None and (
        item_capture is None or T_world_pelvis is None
    ):
        raise ValueError(
            "empty_belt_capture requires item_capture and T_world_pelvis "
            "for RGB-D silhouette completion"
        )
    belt_xy_pts, belt_xy_cols = _filter_points_in_belt_xy(
        points_world, colors, conveyor_belt, cfg
    )

    lp_cfg = cfg.local_belt_plane
    if not lp_cfg.enabled:
        active_plane = BeltPlane.global_flat()
        cropped_pts, ranked_clusters, candidate_count = _crop_and_rank_clusters(
            belt_xy_pts, belt_xy_cols, active_plane, cfg
        )
        cluster_pts, cluster_cols = ranked_clusters[0]
    else:
        band_mask = np.abs(belt_xy_pts[:, 2]) <= float(lp_cfg.z_band_m)
        coarse_plane = fit_robust_belt_plane(
            belt_xy_pts[band_mask],
            lp_cfg,
            reject_if_points_below=True,
            min_below_points=int(cfg.min_cluster_points),
            belt_z_margin_m=float(cfg.belt_z_margin_m),
            belt_size_xy=(
                float(conveyor_belt.size_xyz[0]),
                float(conveyor_belt.size_xyz[1]),
            ),
        )
        if coarse_plane is None:
            coarse_plane = BeltPlane.global_flat()

        coarse_cropped_pts, coarse_ranked, coarse_cand_count = _crop_and_rank_clusters(
            belt_xy_pts, belt_xy_cols, coarse_plane, cfg
        )
        probe_limit = 5
        max_local_iters = 5
        resolved = False
        for cand_pts, cand_cols in coarse_ranked[:probe_limit]:
            cur_pts = cand_pts
            ref_plane = coarse_plane
            last_valid: Optional[
                Tuple[BeltPlane, np.ndarray, np.ndarray, np.ndarray, int]
            ] = None
            rejected = False
            for _ in range(max_local_iters):
                xy_min = np.min(cur_pts[:, :2], axis=0)
                xy_max = np.max(cur_pts[:, :2], axis=0)
                win_mask = xy_bbox_mask(
                    belt_xy_pts, xy_min, xy_max, float(lp_cfg.local_radius_m)
                )
                local_plane = fit_local_plane_around_cluster(
                    belt_xy_pts, xy_min, xy_max, win_mask, ref_plane, lp_cfg
                )
                if local_plane is None:
                    if last_valid is not None:
                        (
                            active_plane,
                            cropped_pts,
                            cluster_pts,
                            cluster_cols,
                            candidate_count,
                        ) = last_valid
                        resolved = True
                    else:
                        active_plane = BeltPlane.global_flat()
                        if coarse_plane.is_fitted:
                            (
                                cropped_pts,
                                fallback_ranked,
                                candidate_count,
                            ) = _crop_and_rank_clusters(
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
                    rejected = True
                    break

                nxt_pts, nxt_cols = local_ranked[0]
                last_valid = (
                    local_plane,
                    cropped_pts,
                    nxt_pts,
                    nxt_cols,
                    candidate_count,
                )
                nxt_min = np.min(nxt_pts[:, :2], axis=0)
                nxt_max = np.max(nxt_pts[:, :2], axis=0)
                bbox_shift = max(
                    float(np.max(np.abs(nxt_min - xy_min))),
                    float(np.max(np.abs(nxt_max - xy_max))),
                )
                cur_pts = nxt_pts
                ref_plane = local_plane
                if bbox_shift < 0.015:
                    active_plane = local_plane
                    cluster_pts, cluster_cols = nxt_pts, nxt_cols
                    resolved = True
                    break
            else:
                if last_valid is not None:
                    (
                        active_plane,
                        cropped_pts,
                        cluster_pts,
                        cluster_cols,
                        candidate_count,
                    ) = last_valid
                    resolved = True

            if rejected:
                continue
            if resolved:
                break

        if not resolved:
            raise ValueError(
                "No item points above belt after local belt-plane cropping"
            )

    leveling = compute_belt_leveling_transform(cluster_pts, active_plane)
    leveled_cluster_pts = leveling.to_leveled(cluster_pts)

    if empty_belt_capture is not None:
        assert item_capture is not None and T_world_pelvis is not None
        completion = complete_item_silhouette_from_rgbd(
            item_capture,
            empty_belt_capture,
            T_world_pelvis=T_world_pelvis,
            conveyor_belt=conveyor_belt,
            leveling=leveling,
            leveled_cluster_pts=leveled_cluster_pts,
            cluster_cols=cluster_cols,
            voxel_size_m=float(cfg.voxel_size_m),
            belt_xy_margin_m=float(cfg.belt_xy_margin_m),
            max_height_above_belt_m=float(cfg.max_height_above_belt_m),
            rgbd_icp_transform=rgbd_icp_transform,
            config=cfg.silhouette,
        )
        working_pts = completion.completed_pts_leveled
        working_cols = completion.completed_cols
        silhouette_summary = completion.summary
    else:
        working_pts = leveled_cluster_pts
        working_cols = cluster_cols
        silhouette_summary = SilhouetteCompletionSummary()

    if cfg.primitive_fit.shape == "freeform":
        visual_mesh, local_origin_belt_top, size_xyz = _build_watertight_item_mesh(
            working_pts, working_cols, cfg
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
        yaw_rad = 0.0
        primitive_summary = PrimitiveFitSummary(shape="freeform")
    else:
        fitted = fit_item_primitive(working_pts, working_cols, cfg.primitive_fit)
        visual_mesh = fitted.visual_mesh
        hulls = fitted.collision_hulls
        local_origin_belt_top = fitted.local_origin_belt_top
        size_xyz = fitted.size_xyz
        yaw_rad = fitted.yaw_rad_belt_top
        primitive_summary = fitted.summary

    r_wb = np.asarray(conveyor_belt.T_world_belt[:3, :3], dtype=np.float64)
    resting_pos_world = conveyor_belt.belt_top_to_world(local_origin_belt_top)
    r_world_item = r_wb @ Rotation.from_euler("z", yaw_rad).as_matrix()
    resting_quat_xyzw = Rotation.from_matrix(r_world_item).as_quat()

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
        local_belt_plane=active_plane.summary(),
        silhouette_completion=silhouette_summary,
        primitive_fit=primitive_summary,
    )


def reconstruct_item(
    capture_dir: Path | str,
    scene_dir_or_meta: Path | str,
    *,
    item_name: Optional[str] = None,
    mass_kg: Optional[float] = None,
    config: Optional[ItemReconstructionConfig] = None,
    empty_belt_capture_dir: Optional[Path | str] = None,
) -> ItemReconstructionResult:
    """Segment an item above the fitted belt, mesh + CoACD it, and update scene_meta."""
    cfg = config or ItemReconstructionConfig()
    _validate_item_config(cfg)
    resolved_mass = float(cfg.default_mass_kg if mass_kg is None else mass_kg)
    if not np.isfinite(resolved_mass) or resolved_mass <= 0.0:
        raise ValueError(f"mass_kg must be positive and finite, got {resolved_mass}")

    capture = load_raw_capture(capture_dir)
    empty_belt_capture = (
        load_raw_capture(empty_belt_capture_dir)
        if empty_belt_capture_dir is not None
        else None
    )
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
        item_capture=capture,
        empty_belt_capture=empty_belt_capture,
        T_world_pelvis=scene_meta.T_world_pelvis,
        rgbd_icp_transform=fused.icp_transform if fused.icp_applied else None,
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
        local_belt_plane=segmented.local_belt_plane,
        silhouette_completion=segmented.silhouette_completion,
        primitive_fit=segmented.primitive_fit,
    )

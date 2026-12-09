"""Empty-belt RGB-D silhouette completion for single-view item captures."""

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from g1_scene_reconstructor.belt_plane import BeltLevelingTransform
from g1_scene_reconstructor.obstacle_mesh import normalize_point_colors
from g1_scene_reconstructor.types import (
    CameraIntrinsics,
    ConveyorBeltBox,
    RawCapture,
    RgbdFrame,
    SilhouetteCompletionConfig,
    SilhouetteCompletionSummary,
)


@dataclass
class SilhouetteCompletionResult:
    """Completed leveled item cloud and RGB-D silhouette diagnostics."""

    completed_pts_leveled: np.ndarray
    completed_cols: np.ndarray
    summary: SilhouetteCompletionSummary


def _validate_rgbd_capture(capture: RawCapture, label: str) -> CameraIntrinsics:
    """Validate that a capture has RGB-D frames and pinhole color intrinsics."""
    if not capture.rgbd_frames:
        raise ValueError(
            f"{label} capture has no rgbd_frames for silhouette completion"
        )
    if capture.color_intrinsics is None:
        raise ValueError(
            f"{label} capture has no color_intrinsics for silhouette completion"
        )
    return capture.color_intrinsics


def _select_evenly_spaced_frames(
    frames: List[RgbdFrame], max_frames: int
) -> List[RgbdFrame]:
    """Select up to max_frames evenly spaced RGB-D frames from a capture."""
    if len(frames) <= max_frames:
        return frames
    indices = np.linspace(0, len(frames) - 1, num=max_frames, dtype=int)
    return [frames[int(i)] for i in indices]


def _build_median_rgbd_composite(
    capture: RawCapture,
    cfg: SilhouetteCompletionConfig,
    label: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, CameraIntrinsics]:
    """Compute per-pixel median RGB and valid depth composite from a capture."""
    intrinsics = _validate_rgbd_capture(capture, label)
    selected = _select_evenly_spaced_frames(capture.rgbd_frames, int(cfg.max_frames))

    ref_shape = np.asarray(selected[0].rgb).shape[:2]
    rgb_stack: List[np.ndarray] = []
    depth_stack: List[np.ndarray] = []
    min_d = float(cfg.min_depth_m)
    max_d = float(cfg.max_depth_m)

    for frame in selected:
        rgb = np.asarray(frame.rgb, dtype=np.float64)
        depth = np.asarray(frame.depth_m, dtype=np.float64)
        if rgb.shape[:2] != ref_shape or depth.shape[:2] != ref_shape:
            raise ValueError(
                f"{label} capture has inconsistent RGB-D frame resolution: "
                f"rgb={rgb.shape[:2]}, depth={depth.shape[:2]}, expected={ref_shape}"
            )
        valid = np.isfinite(depth) & (depth >= min_d) & (depth <= max_d)
        clean_depth = np.where(valid, depth, np.nan)
        rgb_stack.append(rgb)
        depth_stack.append(clean_depth)

    rgb_med = np.median(np.stack(rgb_stack, axis=0), axis=0)
    depth_arr = np.stack(depth_stack, axis=0)
    depth_med = np.full(ref_shape, np.nan, dtype=np.float64)
    has_valid = np.any(np.isfinite(depth_arr), axis=0)
    if np.any(has_valid):
        depth_med[has_valid] = np.nanmedian(depth_arr[:, has_valid], axis=0)

    mid_frame = selected[len(selected) // 2]
    return (
        rgb_med,
        depth_med,
        np.asarray(mid_frame.T_pelvis_camera, dtype=np.float64),
        intrinsics,
    )


def _project_leveled_to_image(
    pts_leveled: np.ndarray,
    *,
    leveling: BeltLevelingTransform,
    conveyor_belt: ConveyorBeltBox,
    T_cam_world: np.ndarray,
    intrinsics: CameraIntrinsics,
    width: int,
    height: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project leveled canonical belt_top points into pixel coordinates."""
    pts_bt = leveling.from_leveled(pts_leveled)
    pts_world = conveyor_belt.belt_top_to_world(pts_bt)
    pts_cam = pts_world @ T_cam_world[:3, :3].T + T_cam_world[:3, 3]
    z_cam = pts_cam[:, 2]
    positive = z_cam > 1e-4
    u = np.full((len(pts_cam),), -1, dtype=np.int64)
    v = np.full((len(pts_cam),), -1, dtype=np.int64)
    u[positive] = np.rint(
        intrinsics.fx * (pts_cam[positive, 0] / z_cam[positive]) + intrinsics.cx
    ).astype(np.int64)
    v[positive] = np.rint(
        intrinsics.fy * (pts_cam[positive, 1] / z_cam[positive]) + intrinsics.cy
    ).astype(np.int64)
    in_bounds = positive & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    return u, v, in_bounds


def _compute_belt_slab_roi_mask(
    *,
    width: int,
    height: int,
    intrinsics: CameraIntrinsics,
    cam_origin_lvl: np.ndarray,
    r_lvl_cam: np.ndarray,
    half_sx: float,
    half_sy: float,
    slab_top_z: float,
    min_depth_m: float,
    max_depth_m: float,
) -> np.ndarray:
    """Compute image mask of camera rays intersecting the belt XY slab."""
    u_grid, v_grid = np.meshgrid(
        np.arange(width, dtype=np.float64),
        np.arange(height, dtype=np.float64),
    )
    dirs_cam = np.stack(
        [
            (u_grid - float(intrinsics.cx)) / float(intrinsics.fx),
            (v_grid - float(intrinsics.cy)) / float(intrinsics.fy),
            np.ones((height, width), dtype=np.float64),
        ],
        axis=-1,
    )
    dirs_lvl = dirs_cam @ r_lvl_cam.T
    dz = dirs_lvl[..., 2]
    downward = dz < -1e-6

    roi_mask = np.zeros((height, width), dtype=bool)
    safe_dz = np.where(downward, dz, -1.0)
    max_slab_z = max(0.0, min(float(slab_top_z), float(cam_origin_lvl[2]) - 0.05))
    for z_plane in (0.0, 0.5 * max_slab_z, max_slab_z):
        t_hit = (z_plane - float(cam_origin_lvl[2])) / safe_dz
        hit_x = float(cam_origin_lvl[0]) + t_hit * dirs_lvl[..., 0]
        hit_y = float(cam_origin_lvl[1]) + t_hit * dirs_lvl[..., 1]
        plane_ok = (
            downward
            & (t_hit >= float(min_depth_m))
            & (t_hit <= float(max_depth_m))
            & (np.abs(hit_x) <= half_sx)
            & (np.abs(hit_y) <= half_sy)
        )
        roi_mask |= plane_ok
    return roi_mask


def _clean_foreground_mask(fg_mask: np.ndarray, morph_kernel_px: int) -> np.ndarray:
    """Clean RGB-D foreground silhouette mask with open, close, and hole filling."""
    k = int(morph_kernel_px)
    cleaned = np.asarray(fg_mask, dtype=np.uint8)
    if k >= 3:
        open_kernel = np.ones((3, 3), dtype=np.uint8)
        cleaned = np.asarray(
            cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, open_kernel), dtype=np.uint8
        )
        close_kernel = np.ones((k, k), dtype=np.uint8)
        cleaned = np.asarray(
            cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, close_kernel), dtype=np.uint8
        )
    return np.asarray(ndimage.binary_fill_holes(cleaned > 0), dtype=bool)


def _select_cluster_anchored_component(
    fg_mask: np.ndarray,
    leveled_cluster_pts: np.ndarray,
    *,
    leveling: BeltLevelingTransform,
    conveyor_belt: ConveyorBeltBox,
    T_cam_world: np.ndarray,
    intrinsics: CameraIntrinsics,
    min_silhouette_pixels: int,
) -> Optional[np.ndarray]:
    """Pick the foreground component overlapping the 3D segmented item cluster."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        fg_mask.astype(np.uint8), connectivity=8
    )
    if num_labels <= 1:
        return None

    height, width = fg_mask.shape
    u, v, in_bounds = _project_leveled_to_image(
        leveled_cluster_pts,
        leveling=leveling,
        conveyor_belt=conveyor_belt,
        T_cam_world=T_cam_world,
        intrinsics=intrinsics,
        width=width,
        height=height,
    )
    if not np.any(in_bounds):
        return None

    overlap_counts: dict[int, int] = {}
    for ui, vi in zip(u[in_bounds], v[in_bounds]):
        v0, v1 = max(0, int(vi) - 1), min(height, int(vi) + 2)
        u0, u1 = max(0, int(ui) - 1), min(width, int(ui) + 2)
        patch = labels[v0:v1, u0:u1]
        for lbl_val in np.unique(patch):
            lbl = int(lbl_val)
            if lbl <= 0:
                continue
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area >= int(min_silhouette_pixels):
                overlap_counts[lbl] = overlap_counts.get(lbl, 0) + 1

    if not overlap_counts:
        return None

    best_lbl = max(
        overlap_counts.keys(),
        key=lambda lbl: (
            overlap_counts[lbl],
            int(stats[lbl, cv2.CC_STAT_AREA]),
            -lbl,
        ),
    )
    return np.asarray(labels == best_lbl, dtype=bool)


def _carve_parallax_free_footprint(
    comp_mask: np.ndarray,
    leveled_cluster_pts: np.ndarray,
    *,
    intrinsics: CameraIntrinsics,
    cam_origin_lvl: np.ndarray,
    r_lvl_cam: np.ndarray,
    leveling: BeltLevelingTransform,
    conveyor_belt: ConveyorBeltBox,
    T_cam_world: np.ndarray,
    half_sx: float,
    half_sy: float,
    target_height_m: float,
    grid_step_m: float,
    voxel_size_m: float,
) -> np.ndarray:
    """Carve parallax-free 2D footprint on belt plane via multi-height projection."""
    height, width = comp_mask.shape
    py, px = np.nonzero(comp_mask)
    dirs_cam = np.column_stack(
        [
            (px.astype(np.float64) - float(intrinsics.cx)) / float(intrinsics.fx),
            (py.astype(np.float64) - float(intrinsics.cy)) / float(intrinsics.fy),
            np.ones(len(px), dtype=np.float64),
        ]
    )
    dirs_lvl = dirs_cam @ r_lvl_cam.T
    downward = dirs_lvl[:, 2] < -1e-6

    xy_samples: List[np.ndarray] = [leveled_cluster_pts[:, :2]]
    if np.any(downward):
        d_ok = dirs_lvl[downward]
        for z_plane in (0.0, target_height_m):
            t_hit = (z_plane - float(cam_origin_lvl[2])) / d_ok[:, 2]
            pos = t_hit > 0.05
            if np.any(pos):
                hits = cam_origin_lvl[:2] + t_hit[pos, None] * d_ok[pos, :2]
                xy_samples.append(hits)

    all_xy = np.vstack(xy_samples)
    pad = max(2.0 * voxel_size_m, 0.01)
    x_min = max(-half_sx, float(np.min(all_xy[:, 0])) - pad)
    x_max = min(half_sx, float(np.max(all_xy[:, 0])) + pad)
    y_min = max(-half_sy, float(np.min(all_xy[:, 1])) - pad)
    y_max = min(half_sy, float(np.max(all_xy[:, 1])) + pad)
    if x_max <= x_min or y_max <= y_min:
        return np.empty((0, 2), dtype=np.float64)

    step = float(grid_step_m)
    nx = int(math.floor((x_max - x_min) / step)) + 1
    ny = int(math.floor((y_max - y_min) / step)) + 1
    max_cells = 250_000
    if nx * ny > max_cells:
        scale = math.sqrt((nx * ny) / float(max_cells))
        step *= scale
        nx = max(2, int(math.floor((x_max - x_min) / step)) + 1)
        ny = max(2, int(math.floor((y_max - y_min) / step)) + 1)

    xs = np.linspace(x_min, x_max, nx)
    ys = np.linspace(y_min, y_max, ny)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    cand_xy = np.column_stack([gx.ravel(), gy.ravel()])

    inside = np.ones(len(cand_xy), dtype=bool)
    z_levels = (0.0, 0.5 * target_height_m, 0.9 * target_height_m)
    for z_val in z_levels:
        pts_lvl = np.column_stack([cand_xy, np.full(len(cand_xy), z_val)])
        u, v, in_bounds = _project_leveled_to_image(
            pts_lvl,
            leveling=leveling,
            conveyor_belt=conveyor_belt,
            T_cam_world=T_cam_world,
            intrinsics=intrinsics,
            width=width,
            height=height,
        )
        step_ok = np.zeros(len(cand_xy), dtype=bool)
        step_ok[in_bounds] = comp_mask[v[in_bounds], u[in_bounds]]
        inside &= step_ok

    carved_grid = np.asarray(
        ndimage.binary_fill_holes(inside.reshape(nx, ny)), dtype=bool
    )
    return np.asarray(cand_xy[carved_grid.ravel()], dtype=np.float64)


def complete_item_silhouette_from_rgbd(
    item_capture: RawCapture,
    empty_belt_capture: RawCapture,
    *,
    T_world_pelvis: np.ndarray,
    conveyor_belt: ConveyorBeltBox,
    leveling: BeltLevelingTransform,
    leveled_cluster_pts: np.ndarray,
    cluster_cols: np.ndarray,
    voxel_size_m: float,
    belt_xy_margin_m: float = 0.0,
    max_height_above_belt_m: float = 0.50,
    rgbd_icp_transform: Optional[np.ndarray] = None,
    config: Optional[SilhouetteCompletionConfig] = None,
) -> SilhouetteCompletionResult:
    """Recover missing/collapsed item columns via empty-belt RGB-D subtraction."""
    cfg = config or SilhouetteCompletionConfig()
    cfg.validate()

    pts = np.asarray(leveled_cluster_pts, dtype=np.float64)
    cols = normalize_point_colors(cluster_cols, len(pts))
    if len(pts) == 0:
        raise ValueError("Cannot run silhouette completion on an empty item cluster")

    item_rgb, item_depth, item_t_pelvis_cam, item_intr = _build_median_rgbd_composite(
        item_capture, cfg, "item"
    )
    empty_rgb, empty_depth, _, _ = _build_median_rgbd_composite(
        empty_belt_capture, cfg, "empty_belt"
    )
    if item_rgb.shape[:2] != empty_rgb.shape[:2]:
        raise ValueError(
            "Item and empty-belt RGB-D captures must share the same image resolution: "
            f"item={item_rgb.shape[:2]} vs empty={empty_rgb.shape[:2]}"
        )

    t_wp = np.asarray(T_world_pelvis, dtype=np.float64)
    t_icp = (
        np.eye(4, dtype=np.float64)
        if rgbd_icp_transform is None
        else np.asarray(rgbd_icp_transform, dtype=np.float64)
    )
    t_world_cam = t_wp @ t_icp @ item_t_pelvis_cam
    t_cam_world = np.linalg.inv(t_world_cam)

    target_height_m = float(np.percentile(pts[:, 2], float(cfg.height_percentile)))
    if not math.isfinite(target_height_m) or target_height_m <= 1e-4:
        return SilhouetteCompletionResult(
            completed_pts_leveled=pts,
            completed_cols=cols,
            summary=SilhouetteCompletionSummary(used=False),
        )

    cam_origin_bt = conveyor_belt.world_to_belt_top(t_world_cam[:3, 3])
    cam_origin_lvl = leveling.to_leveled(cam_origin_bt)
    r_bt_cam = conveyor_belt.T_world_belt[:3, :3].T @ t_world_cam[:3, :3]
    r_lvl_cam = leveling.r_align @ r_bt_cam if leveling.is_fitted else r_bt_cam

    sx, sy, _ = conveyor_belt.size_xyz
    half_sx = 0.5 * float(sx) + float(belt_xy_margin_m)
    half_sy = 0.5 * float(sy) + float(belt_xy_margin_m)
    slab_top_z = min(float(max_height_above_belt_m), max(0.25, 2.0 * target_height_m))

    height, width = item_rgb.shape[:2]
    in_belt_roi = _compute_belt_slab_roi_mask(
        width=width,
        height=height,
        intrinsics=item_intr,
        cam_origin_lvl=cam_origin_lvl,
        r_lvl_cam=r_lvl_cam,
        half_sx=half_sx,
        half_sy=half_sy,
        slab_top_z=slab_top_z,
        min_depth_m=float(cfg.min_depth_m),
        max_depth_m=float(cfg.max_depth_m),
    )

    rgb_dist = np.linalg.norm(item_rgb - empty_rgb, axis=-1)
    rgb_fg = rgb_dist >= float(cfg.rgb_diff_threshold)
    depth_fg = (
        np.isfinite(item_depth)
        & np.isfinite(empty_depth)
        & ((empty_depth - item_depth) >= float(cfg.depth_diff_threshold_m))
    )
    raw_fg = in_belt_roi & (rgb_fg | depth_fg)
    fg_mask = _clean_foreground_mask(raw_fg, int(cfg.morph_kernel_px))

    comp_mask = _select_cluster_anchored_component(
        fg_mask,
        pts,
        leveling=leveling,
        conveyor_belt=conveyor_belt,
        T_cam_world=t_cam_world,
        intrinsics=item_intr,
        min_silhouette_pixels=int(cfg.min_silhouette_pixels),
    )
    if comp_mask is None:
        return SilhouetteCompletionResult(
            completed_pts_leveled=pts,
            completed_cols=cols,
            summary=SilhouetteCompletionSummary(used=False),
        )

    grid_step = (
        float(cfg.footprint_grid_step_m)
        if float(cfg.footprint_grid_step_m) > 0.0
        else min(0.5 * float(voxel_size_m), 0.0025)
    )
    carved_xy = _carve_parallax_free_footprint(
        comp_mask,
        pts,
        intrinsics=item_intr,
        cam_origin_lvl=cam_origin_lvl,
        r_lvl_cam=r_lvl_cam,
        leveling=leveling,
        conveyor_belt=conveyor_belt,
        T_cam_world=t_cam_world,
        half_sx=half_sx,
        half_sy=half_sy,
        target_height_m=target_height_m,
        grid_step_m=grid_step,
        voxel_size_m=float(voxel_size_m),
    )
    if len(carved_xy) == 0:
        return SilhouetteCompletionResult(
            completed_pts_leveled=pts,
            completed_cols=cols,
            summary=SilhouetteCompletionSummary(
                used=True,
                silhouette_pixel_count=int(np.sum(comp_mask)),
                completed_column_count=0,
                target_height_m=target_height_m,
            ),
        )

    tree = cKDTree(pts[:, :2])
    col_radius = max(grid_step * 1.5, 0.75 * float(voxel_size_m))
    neighbors_list = tree.query_ball_point(carved_xy, r=col_radius)
    collapse_limit = float(cfg.collapse_ratio) * target_height_m

    missing_indices: List[int] = []
    for idx, nbrs in enumerate(neighbors_list):
        if not nbrs:
            missing_indices.append(idx)
        else:
            col_max_z = float(np.max(pts[nbrs, 2]))
            if col_max_z < collapse_limit:
                missing_indices.append(idx)

    if not missing_indices:
        return SilhouetteCompletionResult(
            completed_pts_leveled=pts,
            completed_cols=cols,
            summary=SilhouetteCompletionSummary(
                used=True,
                silhouette_pixel_count=int(np.sum(comp_mask)),
                completed_column_count=0,
                target_height_m=target_height_m,
            ),
        )

    missing_xy = carved_xy[missing_indices]
    top_pts = np.column_stack(
        [missing_xy, np.full(len(missing_xy), target_height_m, dtype=np.float64)]
    )
    u_top, v_top, in_top = _project_leveled_to_image(
        top_pts,
        leveling=leveling,
        conveyor_belt=conveyor_belt,
        T_cam_world=t_cam_world,
        intrinsics=item_intr,
        width=width,
        height=height,
    )
    mean_cluster_rgb = np.clip(np.mean(cols, axis=0), 0.0, 1.0)
    col_rgb = np.tile(mean_cluster_rgb[None, :], (len(missing_xy), 1))
    valid_sample = np.zeros(len(missing_xy), dtype=bool)
    valid_sample[in_top] = comp_mask[v_top[in_top], u_top[in_top]]
    col_rgb[valid_sample] = np.clip(
        item_rgb[v_top[valid_sample], u_top[valid_sample]] / 255.0, 0.0, 1.0
    )

    z_step = max(grid_step, 0.5 * float(voxel_size_m))
    if target_height_m <= z_step + 1e-6:
        z_levels = np.array([target_height_m], dtype=np.float64)
    else:
        z_levels = np.arange(z_step, target_height_m, z_step, dtype=np.float64)
        if len(z_levels) == 0 or (target_height_m - float(z_levels[-1])) > 1e-6:
            z_levels = np.append(z_levels, target_height_m)

    n_cols = len(missing_xy)
    n_z = len(z_levels)
    lifted_xy = np.repeat(missing_xy, n_z, axis=0)
    lifted_z = np.tile(z_levels, n_cols)
    lifted_pts = np.column_stack([lifted_xy, lifted_z])
    lifted_cols = np.repeat(col_rgb, n_z, axis=0)

    return SilhouetteCompletionResult(
        completed_pts_leveled=np.vstack([pts, lifted_pts]),
        completed_cols=np.vstack([cols, lifted_cols]),
        summary=SilhouetteCompletionSummary(
            used=True,
            silhouette_pixel_count=int(np.sum(comp_mask)),
            completed_column_count=n_cols,
            target_height_m=target_height_m,
        ),
    )

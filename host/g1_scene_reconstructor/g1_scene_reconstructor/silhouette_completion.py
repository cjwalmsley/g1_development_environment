"""Empty-belt RGB-D silhouette completion for single-view item captures."""

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from g1_scene_reconstructor.belt_plane import BeltLevelingTransform
from g1_scene_reconstructor.geometry import summarize_xy_columns, transform_points
from g1_scene_reconstructor.obstacle_mesh import normalize_point_colors
from g1_scene_reconstructor.types import (
    CameraIntrinsics,
    ConveyorBeltBox,
    RawCapture,
    RgbdFrame,
    SilhouetteCompletionConfig,
    SilhouetteCompletionSummary,
    SilhouetteRgbdContext,
)

_LUMA_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float64)


@dataclass
class SilhouetteCompletionResult:
    """Completed leveled item cloud and RGB-D silhouette diagnostics."""

    completed_pts_leveled: np.ndarray
    completed_cols: np.ndarray
    summary: SilhouetteCompletionSummary


@dataclass(frozen=True)
class _SilhouetteCameraContext:
    """Shared camera, belt-slab, and leveled-frame projection context."""

    leveling: BeltLevelingTransform
    conveyor_belt: ConveyorBeltBox
    T_cam_world: np.ndarray
    intrinsics: CameraIntrinsics
    width: int
    height: int
    cam_origin_lvl: np.ndarray
    r_lvl_cam: np.ndarray
    half_sx: float
    half_sy: float

    @classmethod
    def from_world_camera(
        cls,
        *,
        leveling: BeltLevelingTransform,
        conveyor_belt: ConveyorBeltBox,
        T_world_cam: np.ndarray,
        intrinsics: CameraIntrinsics,
        width: int,
        height: int,
        belt_xy_margin_m: float,
    ) -> "_SilhouetteCameraContext":
        cam_origin_bt = conveyor_belt.world_to_belt_top(T_world_cam[:3, 3])
        cam_origin_lvl = leveling.to_leveled(cam_origin_bt)
        r_bt_cam = conveyor_belt.T_world_belt[:3, :3].T @ T_world_cam[:3, :3]
        r_lvl_cam = leveling.rotate_vectors_to_leveled(r_bt_cam.T).T
        sx, sy, _ = conveyor_belt.size_xyz
        return cls(
            leveling=leveling,
            conveyor_belt=conveyor_belt,
            T_cam_world=np.linalg.inv(T_world_cam),
            intrinsics=intrinsics,
            width=int(width),
            height=int(height),
            cam_origin_lvl=cam_origin_lvl,
            r_lvl_cam=r_lvl_cam,
            half_sx=0.5 * float(sx) + float(belt_xy_margin_m),
            half_sy=0.5 * float(sy) + float(belt_xy_margin_m),
        )

    def project_leveled_to_image(
        self, pts_leveled: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project leveled canonical belt_top points into pixel coordinates."""
        pts_bt = self.leveling.from_leveled(pts_leveled)
        pts_world = self.conveyor_belt.belt_top_to_world(pts_bt)
        pts_cam = transform_points(pts_world, self.T_cam_world, dtype=np.float64)
        z_cam = pts_cam[:, 2]
        positive = z_cam > 1e-4
        u = np.full((len(pts_cam),), -1, dtype=np.int64)
        v = np.full((len(pts_cam),), -1, dtype=np.int64)
        u[positive] = np.rint(
            self.intrinsics.fx * (pts_cam[positive, 0] / z_cam[positive])
            + self.intrinsics.cx
        ).astype(np.int64)
        v[positive] = np.rint(
            self.intrinsics.fy * (pts_cam[positive, 1] / z_cam[positive])
            + self.intrinsics.cy
        ).astype(np.int64)
        in_bounds = (
            positive & (u >= 0) & (u < self.width) & (v >= 0) & (v < self.height)
        )
        return u, v, in_bounds

    def pixel_rays_leveled(self, px: np.ndarray, py: np.ndarray) -> np.ndarray:
        """Back-project pixel coordinates to unnormalized ray directions in leveled."""
        dirs_cam = np.stack(
            [
                (px.astype(np.float64) - float(self.intrinsics.cx))
                / float(self.intrinsics.fx),
                (py.astype(np.float64) - float(self.intrinsics.cy))
                / float(self.intrinsics.fy),
                np.ones(px.shape, dtype=np.float64),
            ],
            axis=-1,
        )
        return np.asarray(dirs_cam @ self.r_lvl_cam.T, dtype=np.float64)

    def intersect_rays_with_plane(
        self, dirs_lvl: np.ndarray, z_plane: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Intersect leveled rays with z_plane; return (downward, t_hit, hit_xy)."""
        dz = dirs_lvl[..., 2]
        downward = dz < -1e-6
        safe_dz = np.where(downward, dz, -1.0)
        t_hit = (float(z_plane) - float(self.cam_origin_lvl[2])) / safe_dz
        hit_xy = self.cam_origin_lvl[:2] + t_hit[..., None] * dirs_lvl[..., :2]
        return downward, t_hit, hit_xy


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


def _validate_empty_belt_alignment(
    item_rgb_shape: Tuple[int, ...],
    empty_rgb_shape: Tuple[int, ...],
    item_intr: CameraIntrinsics,
    empty_intr: CameraIntrinsics,
    item_t_pelvis_cam: np.ndarray,
    empty_t_pelvis_cam: np.ndarray,
    cfg: SilhouetteCompletionConfig,
) -> None:
    """Validate that empty-belt and item captures share resolution, intrinsics, pose."""
    if item_rgb_shape != empty_rgb_shape:
        raise ValueError(
            "Item and empty-belt RGB-D captures must share the same image resolution: "
            f"item={item_rgb_shape} vs empty={empty_rgb_shape}"
        )

    intr_mismatch = (
        (item_intr.width, item_intr.height) != (empty_intr.width, empty_intr.height)
        or not np.allclose(
            [item_intr.fx, item_intr.fy, item_intr.cx, item_intr.cy],
            [empty_intr.fx, empty_intr.fy, empty_intr.cx, empty_intr.cy],
            rtol=1e-4,
            atol=1e-3,
        )
        or item_intr.distortion_model != empty_intr.distortion_model
        or len(item_intr.D) != len(empty_intr.D)
        or not np.allclose(item_intr.D, empty_intr.D, rtol=1e-4, atol=1e-4)
    )
    if intr_mismatch:
        raise ValueError(
            "Item and empty-belt captures have mismatched color_intrinsics for "
            "pixel-wise silhouette subtraction: "
            f"item=({item_intr.width}x{item_intr.height}, "
            f"fx={item_intr.fx:.3f}, fy={item_intr.fy:.3f}, "
            f"cx={item_intr.cx:.3f}, cy={item_intr.cy:.3f}, "
            f"model={item_intr.distortion_model}) vs "
            f"empty=({empty_intr.width}x{empty_intr.height}, "
            f"fx={empty_intr.fx:.3f}, fy={empty_intr.fy:.3f}, "
            f"cx={empty_intr.cx:.3f}, cy={empty_intr.cy:.3f}, "
            f"model={empty_intr.distortion_model})"
        )

    t_item = np.asarray(item_t_pelvis_cam, dtype=np.float64)
    t_empty = np.asarray(empty_t_pelvis_cam, dtype=np.float64)
    if (
        t_item.shape != (4, 4)
        or t_empty.shape != (4, 4)
        or not np.all(np.isfinite(t_item))
        or not np.all(np.isfinite(t_empty))
    ):
        raise ValueError(
            "Item and empty-belt captures must have finite 4x4 T_pelvis_camera "
            "transforms"
        )

    trans_diff_m = float(np.linalg.norm(t_item[:3, 3] - t_empty[:3, 3]))
    r_rel = t_item[:3, :3].T @ t_empty[:3, :3]
    cos_theta = float(np.clip(0.5 * (np.trace(r_rel) - 1.0), -1.0, 1.0))
    rot_diff_deg = math.degrees(math.acos(cos_theta))
    if trans_diff_m > float(cfg.max_camera_translation_diff_m) or rot_diff_deg > float(
        cfg.max_camera_rotation_diff_deg
    ):
        raise ValueError(
            "Item and empty-belt T_pelvis_camera poses differ too much for "
            "pixel-wise silhouette subtraction: "
            f"translation_diff={trans_diff_m:.4f} m "
            f"(max={float(cfg.max_camera_translation_diff_m):.4f} m), "
            f"rotation_diff={rot_diff_deg:.2f} deg "
            f"(max={float(cfg.max_camera_rotation_diff_deg):.2f} deg)"
        )


def _compute_belt_slab_roi_mask(
    ctx: _SilhouetteCameraContext,
    *,
    slab_top_z: float,
    min_depth_m: float,
    max_depth_m: float,
) -> np.ndarray:
    """Compute image mask of camera rays intersecting the belt XY slab."""
    u_grid, v_grid = np.meshgrid(
        np.arange(ctx.width, dtype=np.float64),
        np.arange(ctx.height, dtype=np.float64),
    )
    dirs_lvl = ctx.pixel_rays_leveled(u_grid, v_grid)
    roi_mask = np.zeros((ctx.height, ctx.width), dtype=bool)
    max_slab_z = max(0.0, min(float(slab_top_z), float(ctx.cam_origin_lvl[2]) - 0.05))
    for z_plane in (0.0, 0.5 * max_slab_z, max_slab_z):
        downward, t_hit, hit_xy = ctx.intersect_rays_with_plane(dirs_lvl, z_plane)
        plane_ok = (
            downward
            & (t_hit >= float(min_depth_m))
            & (t_hit <= float(max_depth_m))
            & (np.abs(hit_xy[..., 0]) <= ctx.half_sx)
            & (np.abs(hit_xy[..., 1]) <= ctx.half_sy)
        )
        roi_mask |= plane_ok
    return roi_mask


def _detect_cast_shadow_mask(
    item_rgb: np.ndarray,
    empty_rgb: np.ndarray,
    item_depth: np.ndarray,
    empty_depth: np.ndarray,
    cfg: SilhouetteCompletionConfig,
) -> np.ndarray:
    """Detect belt-level pixels exhibiting neutral multiplicative darkening."""
    item_lum = np.tensordot(item_rgb, _LUMA_WEIGHTS, axes=([-1], [0]))
    empty_lum = np.tensordot(empty_rgb, _LUMA_WEIGHTS, axes=([-1], [0]))
    lum_ratio = item_lum / np.maximum(empty_lum, 1e-6)

    item_norm = np.linalg.norm(item_rgb, axis=-1)
    empty_norm = np.linalg.norm(empty_rgb, axis=-1)
    denom = np.maximum(item_norm * empty_norm, 1e-6)
    cos_angle = np.clip(np.sum(item_rgb * empty_rgb, axis=-1) / denom, -1.0, 1.0)
    chroma_deg = np.degrees(np.arccos(cos_angle))

    at_belt_depth = (
        np.isfinite(item_depth)
        & np.isfinite(empty_depth)
        & ((empty_depth - item_depth) < float(cfg.depth_diff_threshold_m))
    )
    return np.asarray(
        at_belt_depth
        & (empty_lum > 10.0)
        & (lum_ratio >= float(cfg.shadow_min_lum_ratio))
        & (lum_ratio < 1.0)
        & (chroma_deg <= float(cfg.shadow_max_chroma_deg)),
        dtype=bool,
    )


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
    ctx: _SilhouetteCameraContext,
    min_silhouette_pixels: int,
) -> Optional[np.ndarray]:
    """Pick the foreground component overlapping the 3D segmented item cluster."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        fg_mask.astype(np.uint8), connectivity=8
    )
    if num_labels <= 1:
        return None

    u, v, in_bounds = ctx.project_leveled_to_image(leveled_cluster_pts)
    if not np.any(in_bounds):
        return None

    overlap_counts: dict[int, int] = {}
    for ui, vi in zip(u[in_bounds], v[in_bounds]):
        v0, v1 = max(0, int(vi) - 1), min(ctx.height, int(vi) + 2)
        u0, u1 = max(0, int(ui) - 1), min(ctx.width, int(ui) + 2)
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
    ctx: _SilhouetteCameraContext,
    *,
    target_height_m: float,
    grid_step_m: float,
    voxel_size_m: float,
) -> np.ndarray:
    """Carve parallax-free 2D footprint on belt plane via multi-height projection."""
    py, px = np.nonzero(comp_mask)
    dirs_lvl = ctx.pixel_rays_leveled(px, py)

    xy_samples: List[np.ndarray] = [leveled_cluster_pts[:, :2]]
    for z_plane in (0.0, target_height_m):
        downward, t_hit, hit_xy = ctx.intersect_rays_with_plane(dirs_lvl, z_plane)
        valid_hit = downward & (t_hit > 0.05)
        if np.any(valid_hit):
            xy_samples.append(hit_xy[valid_hit])

    all_xy = np.vstack(xy_samples)
    pad = max(2.0 * voxel_size_m, 0.01)
    x_min = max(-ctx.half_sx, float(np.min(all_xy[:, 0])) - pad)
    x_max = min(ctx.half_sx, float(np.max(all_xy[:, 0])) + pad)
    y_min = max(-ctx.half_sy, float(np.min(all_xy[:, 1])) - pad)
    y_max = min(ctx.half_sy, float(np.max(all_xy[:, 1])) + pad)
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
        u, v, in_bounds = ctx.project_leveled_to_image(pts_lvl)
        step_ok = np.zeros(len(cand_xy), dtype=bool)
        step_ok[in_bounds] = comp_mask[v[in_bounds], u[in_bounds]]
        inside &= step_ok

    carved_grid = np.asarray(
        ndimage.binary_fill_holes(inside.reshape(nx, ny)), dtype=bool
    )
    return np.asarray(cand_xy[carved_grid.ravel()], dtype=np.float64)


def complete_item_silhouette_from_rgbd(
    rgbd_context: SilhouetteRgbdContext,
    *,
    conveyor_belt: ConveyorBeltBox,
    leveling: BeltLevelingTransform,
    leveled_cluster_pts: np.ndarray,
    cluster_cols: np.ndarray,
    voxel_size_m: float,
    belt_xy_margin_m: float = 0.0,
    max_height_above_belt_m: float = 0.50,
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
        rgbd_context.item_capture, cfg, "item"
    )
    empty_rgb, empty_depth, empty_t_pelvis_cam, empty_intr = (
        _build_median_rgbd_composite(rgbd_context.empty_belt_capture, cfg, "empty_belt")
    )
    _validate_empty_belt_alignment(
        item_rgb.shape[:2],
        empty_rgb.shape[:2],
        item_intr,
        empty_intr,
        item_t_pelvis_cam,
        empty_t_pelvis_cam,
        cfg,
    )

    t_wp = np.asarray(rgbd_context.T_world_pelvis, dtype=np.float64)
    t_icp = (
        np.eye(4, dtype=np.float64)
        if rgbd_context.rgbd_icp_transform is None
        else np.asarray(rgbd_context.rgbd_icp_transform, dtype=np.float64)
    )
    t_world_cam = t_wp @ t_icp @ item_t_pelvis_cam

    col_max_z, _ = summarize_xy_columns(pts, cell_size_m=max(1e-3, float(voxel_size_m)))
    target_height_m = float(np.percentile(col_max_z, float(cfg.height_percentile)))
    if not math.isfinite(target_height_m) or target_height_m <= 1e-4:
        return SilhouetteCompletionResult(
            completed_pts_leveled=pts,
            completed_cols=cols,
            summary=SilhouetteCompletionSummary(used=False),
        )

    height, width = item_rgb.shape[:2]
    ctx = _SilhouetteCameraContext.from_world_camera(
        leveling=leveling,
        conveyor_belt=conveyor_belt,
        T_world_cam=t_world_cam,
        intrinsics=item_intr,
        width=width,
        height=height,
        belt_xy_margin_m=float(belt_xy_margin_m),
    )
    slab_top_z = min(float(max_height_above_belt_m), max(0.25, 2.0 * target_height_m))
    in_belt_roi = _compute_belt_slab_roi_mask(
        ctx,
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
    if cfg.suppress_cast_shadows:
        rgb_fg = rgb_fg & ~_detect_cast_shadow_mask(
            item_rgb, empty_rgb, item_depth, empty_depth, cfg
        )
    raw_fg = in_belt_roi & (rgb_fg | depth_fg)
    fg_mask = _clean_foreground_mask(raw_fg, int(cfg.morph_kernel_px))

    comp_mask = _select_cluster_anchored_component(
        fg_mask,
        pts,
        ctx,
        int(cfg.min_silhouette_pixels),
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
        ctx,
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
        if not nbrs or float(np.max(pts[nbrs, 2])) < collapse_limit:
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
    u_top, v_top, in_top = ctx.project_leveled_to_image(top_pts)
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

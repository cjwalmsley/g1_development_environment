"""Robust local conveyor belt-plane fitting and canonical leveling helpers."""

from dataclasses import dataclass
import math
from typing import Optional, Tuple

import numpy as np
import open3d as o3d

from g1_scene_reconstructor.geometry import (
    refine_plane_huber_irls,
    refine_plane_svd,
    rotation_align_normal_to_z,
    seed_open3d,
)
from g1_scene_reconstructor.types import LocalBeltPlaneConfig, LocalBeltPlaneSummary


@dataclass(frozen=True)
class BeltPlane:
    """Belt surface plane expressed in canonical belt_top coordinates."""

    normal: np.ndarray
    d: float
    inlier_count: int
    tilt_deg: float
    is_fitted: bool

    @classmethod
    def global_flat(cls) -> "BeltPlane":
        """Return the canonical flat belt_top Z=0 plane."""
        return cls(
            normal=np.array([0.0, 0.0, 1.0], dtype=np.float64),
            d=0.0,
            inlier_count=0,
            tilt_deg=0.0,
            is_fitted=False,
        )

    def signed_heights(self, points_belt_top: np.ndarray) -> np.ndarray:
        """Return signed orthogonal heights above this plane."""
        return np.asarray(points_belt_top @ self.normal + self.d, dtype=np.float64)

    def summary(self) -> LocalBeltPlaneSummary:
        """Return public diagnostic summary of this belt plane."""
        return LocalBeltPlaneSummary(
            used=self.is_fitted,
            tilt_deg=float(self.tilt_deg),
            inlier_count=int(self.inlier_count),
        )


def compute_xy_spans(points_xy: np.ndarray) -> Tuple[float, float]:
    """Return (minor, major) principal-axis spans (meters) of 2D XY points."""
    pts = np.asarray(points_xy, dtype=np.float64)
    if len(pts) < 3:
        return 0.0, 0.0
    centered = pts - np.mean(pts, axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    spans = np.ptp(centered @ vt.T, axis=0)
    return float(np.min(spans)), float(np.max(spans))


def xy_bbox_mask(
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


def fit_robust_belt_plane(
    candidate_pts: np.ndarray,
    plane_cfg: LocalBeltPlaneConfig,
    *,
    reject_if_points_below: bool = False,
    min_below_points: int = 0,
    belt_z_margin_m: float = 0.0,
    belt_size_xy: Optional[Tuple[float, float]] = None,
) -> Optional[BeltPlane]:
    """Fit a near-horizontal belt plane with RANSAC + Huber IRLS refinement."""
    pts = np.asarray(candidate_pts, dtype=np.float64)
    min_inliers = max(3, int(plane_cfg.min_inliers))
    if len(pts) < min_inliers:
        return None
    if compute_xy_spans(pts[:, :2])[0] < float(plane_cfg.min_xy_span_m):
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

        normal, d = refine_plane_huber_irls(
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
        minor_span, major_span = compute_xy_spans(pts[final_inliers, :2])
        if minor_span < min_span:
            return None

        if reject_if_points_below:
            inlier_mean_z = float(np.mean(pts[final_inliers, 2]))
            crop_thr = max(float(belt_z_margin_m), dist_thr)
            below_thr = max(0.010, 1.5 * dist_thr)
            required = max(1, int(min_below_points))
            n_below = int(np.sum(residuals < -below_thr))
            n_above = int(np.sum(residuals > below_thr))
            n_above_crop = int(np.sum(residuals > crop_thr))
            plane_shifted = abs(float(d)) > 2.0 * dist_thr
            if (
                n_below >= required
                and n_above < required
                and (
                    inlier_mean_z > crop_thr
                    or plane_shifted
                    or n_below > 0.5 * inlier_count
                )
            ):
                return None
            if (
                belt_size_xy is not None
                and n_above_crop < required
                and inlier_mean_z > 0.5 * dist_thr
                and major_span
                < 0.5 * max(float(belt_size_xy[0]), float(belt_size_xy[1]))
            ):
                return None

        return BeltPlane(
            normal=normal,
            d=d,
            inlier_count=inlier_count,
            tilt_deg=tilt_deg,
            is_fitted=True,
        )
    return None


def fit_local_plane_around_cluster(
    belt_xy_pts: np.ndarray,
    xy_min: np.ndarray,
    xy_max: np.ndarray,
    outer_mask: np.ndarray,
    coarse_plane: BeltPlane,
    plane_cfg: LocalBeltPlaneConfig,
) -> Optional[BeltPlane]:
    """Fit a local belt plane to belt-surface points surrounding a cluster."""
    in_inner = xy_bbox_mask(
        belt_xy_pts, xy_min, xy_max, float(plane_cfg.item_exclude_margin_m)
    )
    coarse_h = coarse_plane.signed_heights(belt_xy_pts)
    in_band = np.abs(coarse_h) <= float(plane_cfg.z_band_m)
    surrounding_pts = belt_xy_pts[outer_mask & (~in_inner) & in_band]
    return fit_robust_belt_plane(surrounding_pts, plane_cfg)


@dataclass(frozen=True)
class BeltLevelingTransform:
    """Invertible rigid leveling transform from local belt plane to canonical Z=0."""

    is_fitted: bool
    base_pivot: np.ndarray
    target_pivot: np.ndarray
    r_align: np.ndarray

    def to_leveled(self, points_belt_top: np.ndarray) -> np.ndarray:
        """Transform belt_top points onto the leveled canonical Z=0 plane."""
        pts = np.asarray(points_belt_top, dtype=np.float64)
        if not self.is_fitted or len(pts) == 0:
            return pts
        return np.asarray(
            (pts - self.base_pivot) @ self.r_align.T + self.target_pivot,
            dtype=np.float64,
        )

    def from_leveled(self, points_leveled: np.ndarray) -> np.ndarray:
        """Inverse transform from leveled canonical Z=0 plane back to belt_top."""
        pts = np.asarray(points_leveled, dtype=np.float64)
        if not self.is_fitted or len(pts) == 0:
            return pts
        return np.asarray(
            (pts - self.target_pivot) @ self.r_align + self.base_pivot,
            dtype=np.float64,
        )

    def rotate_vectors_to_leveled(self, vectors_belt_top: np.ndarray) -> np.ndarray:
        """Rotate direction vectors from belt_top frame into leveled frame."""
        vecs = np.asarray(vectors_belt_top, dtype=np.float64)
        if not self.is_fitted or len(vecs) == 0:
            return vecs
        return np.asarray(vecs @ self.r_align.T, dtype=np.float64)


def compute_belt_leveling_transform(
    cluster_pts: np.ndarray, plane: BeltPlane
) -> BeltLevelingTransform:
    """Compute rigid leveling transform from local belt plane to canonical Z=0."""
    zeros = np.zeros(3, dtype=np.float64)
    eye = np.eye(3, dtype=np.float64)
    if not plane.is_fitted or len(cluster_pts) == 0:
        return BeltLevelingTransform(
            is_fitted=False,
            base_pivot=zeros,
            target_pivot=zeros,
            r_align=eye,
        )
    centroid = np.mean(np.asarray(cluster_pts, dtype=np.float64), axis=0)
    h_centroid = float(np.dot(plane.normal, centroid) + plane.d)
    base_pivot = np.asarray(centroid - h_centroid * plane.normal, dtype=np.float64)
    r_align = rotation_align_normal_to_z(plane.normal)
    target_pivot = np.array([base_pivot[0], base_pivot[1], 0.0], dtype=np.float64)
    return BeltLevelingTransform(
        is_fitted=True,
        base_pivot=base_pivot,
        target_pivot=target_pivot,
        r_align=r_align,
    )


def level_points_to_canonical_belt_top(
    cluster_pts: np.ndarray, plane: BeltPlane
) -> np.ndarray:
    """Rigidly level cluster points from the fitted local plane onto canonical Z=0."""
    return compute_belt_leveling_transform(cluster_pts, plane).to_leveled(cluster_pts)

"""Shared SE(3) point-transform, 2D bounding geometry, and Open3D plane helpers."""

from typing import Optional, Tuple

import numpy as np
import open3d as o3d
from scipy.spatial import ConvexHull


def minimum_area_rect_2d(
    points_xy: np.ndarray,
) -> Tuple[np.ndarray, float, float, np.ndarray]:
    """Compute exact minimum-area 2D bounding box via rotating calipers on hull."""
    pts = np.asarray(points_xy, dtype=np.float64)
    if len(pts) < 3:
        raise ValueError("Need at least 3 points for 2D oriented box fitting")

    hull = ConvexHull(pts)
    hull_pts = pts[hull.vertices]
    n_hull = len(hull_pts)

    best_area = float("inf")
    best_center = np.zeros(2, dtype=np.float64)
    best_extent_u = 0.0
    best_extent_v = 0.0
    best_u = np.array([1.0, 0.0], dtype=np.float64)

    for idx in range(n_hull):
        edge = hull_pts[(idx + 1) % n_hull] - hull_pts[idx]
        edge_len = float(np.linalg.norm(edge))
        if edge_len <= 1e-12:
            continue
        u = edge / edge_len
        v = np.array([-u[1], u[0]], dtype=np.float64)

        proj_u = hull_pts @ u
        proj_v = hull_pts @ v
        u_min, u_max = float(np.min(proj_u)), float(np.max(proj_u))
        v_min, v_max = float(np.min(proj_v)), float(np.max(proj_v))
        extent_u = u_max - u_min
        extent_v = v_max - v_min
        area = extent_u * extent_v
        if area < best_area:
            best_area = area
            best_center = 0.5 * (u_min + u_max) * u + 0.5 * (v_min + v_max) * v
            best_extent_u = extent_u
            best_extent_v = extent_v
            best_u = u

    if best_extent_u >= best_extent_v:
        length_x, width_y = best_extent_u, best_extent_v
        major = best_u
    else:
        length_x, width_y = best_extent_v, best_extent_u
        major = np.array([-best_u[1], best_u[0]], dtype=np.float64)

    # Deterministic 180-deg sign convention: point along +Y when lateral, else +X.
    if abs(major[1]) >= abs(major[0]):
        if major[1] < 0.0:
            major = -major
    elif major[0] < 0.0:
        major = -major

    return best_center, float(length_x), float(width_y), major


def seed_open3d(seed: int) -> None:
    """Seed Open3D's global RNG when supported by the installed version."""
    random_mod = getattr(o3d.utility, "random", None)
    if random_mod is not None and hasattr(random_mod, "seed"):
        random_mod.seed(int(seed))


def transform_points(
    points: np.ndarray,
    matrix_4x4: np.ndarray,
    *,
    dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Apply a 4x4 SE(3) transform to an (N, 3) array of points."""
    if len(points) == 0:
        return np.empty((0, 3), dtype=dtype)
    pts64 = np.asarray(points, dtype=np.float64)
    transformed = pts64 @ matrix_4x4[:3, :3].T + matrix_4x4[:3, 3]
    return np.asarray(transformed, dtype=dtype)


def refine_plane_svd(
    inlier_points: np.ndarray,
    up_hint: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Refine plane normal and offset d (n.p + d = 0) via SVD on inliers."""
    pts = np.asarray(inlier_points, dtype=np.float64)
    centroid = np.mean(pts, axis=0)
    _, _, vt = np.linalg.svd(pts - centroid, full_matrices=False)
    normal = np.asarray(vt[-1], dtype=np.float64)
    normal = normal / float(np.linalg.norm(normal))
    if float(np.dot(normal, up_hint)) < 0.0:
        normal = -normal
    d = -float(np.dot(normal, centroid))
    return normal, d


def refine_plane_huber_irls(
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


def rotation_align_normal_to_z(normal: np.ndarray) -> np.ndarray:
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


def summarize_xy_columns(
    points_xyz: np.ndarray,
    colors: Optional[np.ndarray] = None,
    *,
    cell_size_m: Optional[float] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Aggregate per-XY-column max Z and optional mean RGB across 2D grid bins."""
    pts = np.asarray(points_xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected (N, 3) points for XY summary, got {pts.shape}")
    if len(pts) == 0:
        empty_cols = np.empty((0, 3), dtype=np.float64) if colors is not None else None
        return np.empty((0,), dtype=np.float64), empty_cols

    if cell_size_m is None:
        min_span = float(np.min(np.ptp(pts[:, :2], axis=0)))
        cell = max(1e-4, min(0.005, 0.05 * min_span)) if min_span > 1e-6 else 0.005
    else:
        cell = max(1e-5, float(cell_size_m))

    origin_xy = np.min(pts[:, :2], axis=0)
    ij = np.floor((pts[:, :2] - origin_xy) / cell).astype(np.int64)
    _, inv, counts = np.unique(ij, axis=0, return_inverse=True, return_counts=True)

    col_max_z = np.full(len(counts), -np.inf, dtype=np.float64)
    np.maximum.at(col_max_z, inv, pts[:, 2])

    col_mean_rgb: Optional[np.ndarray] = None
    if colors is not None:
        cols_arr = np.asarray(colors, dtype=np.float64)
        if cols_arr.shape != (len(pts), 3):
            raise ValueError(
                f"Expected colors with shape {(len(pts), 3)}, got {cols_arr.shape}"
            )
        col_rgb_sum = np.zeros((len(counts), 3), dtype=np.float64)
        np.add.at(col_rgb_sum, inv, cols_arr)
        col_mean_rgb = col_rgb_sum / counts[:, None]

    return col_max_z, col_mean_rgb

"""Shared SE(3) point-transform and Open3D plane helpers."""

from typing import Tuple

import numpy as np
import open3d as o3d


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

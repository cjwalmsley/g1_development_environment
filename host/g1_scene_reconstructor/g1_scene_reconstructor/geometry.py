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

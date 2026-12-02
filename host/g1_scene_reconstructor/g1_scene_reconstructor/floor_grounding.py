"""Gravity-aligned floor plane fitting and world->pelvis grounding."""

import math
from typing import Dict, Optional, Tuple

import numpy as np
import open3d as o3d

from g1_scene_reconstructor.kinematics import compute_ankle_sole_points_pelvis
from g1_scene_reconstructor.types import FloorConfig, FloorModel, RawCapture


def _seed_open3d(seed: int) -> None:
    random_mod = getattr(o3d.utility, "random", None)
    if random_mod is not None and hasattr(random_mod, "seed"):
        random_mod.seed(int(seed))


def _resolve_up_prior(
    capture: RawCapture, require_imu_validation: bool
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Return (up_prior_pelvis, up_imu_pelvis).

    extract_capture stores gravity_direction_pelvis pointing downward (~[0, 0, -1]),
    so upward world +Z in pelvis frame is -gravity_direction_pelvis.
    """
    g_dir = capture.gravity_direction_pelvis
    if g_dir is not None:
        norm = float(np.linalg.norm(g_dir))
        if norm > 1e-9:
            up_imu = np.asarray(-g_dir / norm, dtype=np.float64)
            return up_imu, up_imu

    if require_imu_validation:
        raise ValueError(
            "IMU gravity_direction_pelvis is required for floor grounding validation"
        )
    return np.array([0.0, 0.0, 1.0], dtype=np.float64), None


def _select_low_z_candidates(
    points_pelvis: np.ndarray,
    up_prior: np.ndarray,
    soles: Dict[str, np.ndarray],
    low_z_margin_m: float,
) -> np.ndarray:
    """Select candidate floor points around expected ankle sole height."""
    pts = np.asarray(points_pelvis, dtype=np.float64)
    proj = pts @ up_prior
    if soles:
        expected_h = float(
            np.mean([float(np.dot(pos, up_prior)) for pos in soles.values()])
        )
        mask = np.abs(proj - expected_h) <= float(low_z_margin_m)
        if np.sum(mask) >= 3:
            return np.asarray(pts[mask], dtype=np.float64)

    p05 = float(np.percentile(proj, 5.0))
    mask = (proj >= p05 - 0.05) & (proj <= p05 + float(low_z_margin_m))
    return np.asarray(pts[mask], dtype=np.float64)


def _refine_plane_svd(
    inlier_pts: np.ndarray, up_prior: np.ndarray
) -> Tuple[np.ndarray, float]:
    """Refine plane normal and offset d (n.p + d = 0) via SVD on inliers."""
    centroid = np.mean(inlier_pts, axis=0)
    centered = inlier_pts - centroid
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    normal = np.asarray(vt[-1], dtype=np.float64)
    normal = normal / float(np.linalg.norm(normal))
    if float(np.dot(normal, up_prior)) < 0.0:
        normal = -normal
    d = -float(np.dot(normal, centroid))
    return normal, d


def _build_world_pelvis_transform(
    normal_pelvis: np.ndarray, d_pelvis: float
) -> np.ndarray:
    """Construct T_world_pelvis with Z=0 floor beneath pelvis and +X forward."""
    z_axis = np.asarray(normal_pelvis, dtype=np.float64)
    z_axis = z_axis / float(np.linalg.norm(z_axis))

    forward = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x_proj = forward - float(np.dot(forward, z_axis)) * z_axis
    x_norm = float(np.linalg.norm(x_proj))
    if x_norm < 1e-6:
        fallback = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        x_proj = fallback - float(np.dot(fallback, z_axis)) * z_axis
        x_norm = float(np.linalg.norm(x_proj))
    x_axis = x_proj / x_norm
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / float(np.linalg.norm(y_axis))

    t_world_pelvis = np.eye(4, dtype=np.float64)
    t_world_pelvis[0, :3] = x_axis
    t_world_pelvis[1, :3] = y_axis
    t_world_pelvis[2, :3] = z_axis
    t_world_pelvis[2, 3] = float(d_pelvis)
    return t_world_pelvis


def fit_floor_and_ground_pelvis(
    lidar_points_pelvis: np.ndarray,
    capture: RawCapture,
    link_transforms: Dict[str, np.ndarray],
    config: Optional[FloorConfig] = None,
) -> FloorModel:
    """Fit Z=0 floor plane via RANSAC, validate IMU/ankles, return T_world_pelvis."""
    cfg = config or FloorConfig()
    if len(lidar_points_pelvis) < cfg.ransac_n:
        raise ValueError("Insufficient LiDAR points to fit floor plane")

    up_prior, up_imu = _resolve_up_prior(capture, cfg.require_imu_validation)

    soles = compute_ankle_sole_points_pelvis(
        link_transforms, sole_offset_z=cfg.ankle_sole_offset_z_m
    )
    if not soles and capture.kinematic_transforms:
        soles = compute_ankle_sole_points_pelvis(
            capture.kinematic_transforms, sole_offset_z=cfg.ankle_sole_offset_z_m
        )

    candidates = _select_low_z_candidates(
        lidar_points_pelvis, up_prior, soles, cfg.low_z_margin_m
    )
    if len(candidates) < cfg.ransac_n:
        raise ValueError(
            f"Insufficient low-Z floor candidates ({len(candidates)} < {cfg.ransac_n})"
        )

    _seed_open3d(cfg.seed)
    low_pcd = o3d.geometry.PointCloud()
    low_pcd.points = o3d.utility.Vector3dVector(candidates)
    _, inliers = low_pcd.segment_plane(
        distance_threshold=float(cfg.ransac_distance_threshold_m),
        ransac_n=int(cfg.ransac_n),
        num_iterations=int(cfg.ransac_iterations),
    )
    if len(inliers) < cfg.ransac_n:
        raise ValueError("Floor RANSAC failed to find a valid plane")

    inlier_pts = candidates[np.asarray(inliers, dtype=np.int64)]
    normal, d = _refine_plane_svd(inlier_pts, up_prior)

    imu_angle_deg: Optional[float] = None
    if up_imu is not None:
        cos_ang = float(np.clip(np.dot(normal, up_imu), -1.0, 1.0))
        imu_angle_deg = math.degrees(math.acos(cos_ang))
        if imu_angle_deg > float(cfg.max_gravity_deviation_deg):
            raise ValueError(
                f"Fitted floor normal deviates {imu_angle_deg:.2f} deg from "
                f"IMU gravity (max allowed {cfg.max_gravity_deviation_deg:.2f} deg)"
            )

    mean_sole_err: Optional[float] = None
    if soles:
        sole_errors = [abs(float(np.dot(normal, pos) + d)) for pos in soles.values()]
        mean_sole_err = float(np.mean(sole_errors))
        if mean_sole_err > float(cfg.max_ankle_sole_error_m):
            raise ValueError(
                f"Fitted floor deviates {mean_sole_err:.3f} m from URDF ankle soles "
                f"(max allowed {cfg.max_ankle_sole_error_m:.3f} m)"
            )

    t_world_pelvis = _build_world_pelvis_transform(normal, d)
    return FloorModel(
        T_world_pelvis=t_world_pelvis,
        plane_normal_pelvis=normal,
        plane_d_pelvis=d,
        pelvis_height_m=float(t_world_pelvis[2, 3]),
        inlier_count=int(len(inliers)),
        imu_gravity_angle_deg=imu_angle_deg,
        mean_ankle_sole_error_m=mean_sole_err,
    )

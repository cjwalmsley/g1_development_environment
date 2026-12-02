"""Conveyor belt top-surface plane detection and oriented bounding box fitting."""

import math
from typing import Optional, Tuple

import numpy as np
import open3d as o3d
from scipy.spatial import ConvexHull

from g1_scene_reconstructor.types import ConveyorBeltBox, ConveyorFitConfig, RoiBounds


def _seed_open3d(seed: int) -> None:
    random_mod = getattr(o3d.utility, "random", None)
    if random_mod is not None and hasattr(random_mod, "seed"):
        random_mod.seed(int(seed))


def _crop_to_roi(points_world: np.ndarray, roi: RoiBounds) -> np.ndarray:
    pts = np.asarray(points_world, dtype=np.float64)
    if len(pts) == 0:
        return np.empty((0, 3), dtype=np.float64)
    mask = (
        (pts[:, 0] >= roi.x_min)
        & (pts[:, 0] <= roi.x_max)
        & (pts[:, 1] >= roi.y_min)
        & (pts[:, 1] <= roi.y_max)
        & (pts[:, 2] >= roi.z_min)
        & (pts[:, 2] <= roi.z_max)
    )
    return np.asarray(pts[mask], dtype=np.float64)


def _minimum_area_rect_2d(
    points_xy: np.ndarray,
) -> Tuple[np.ndarray, float, float, np.ndarray]:
    """Compute exact minimum-area 2D bounding box via rotating calipers on hull."""
    if len(points_xy) < 3:
        raise ValueError("Need at least 3 points for 2D oriented box fitting")

    hull = ConvexHull(points_xy)
    hull_pts = points_xy[hull.vertices]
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


def fit_conveyor_belt(
    points_world: np.ndarray,
    roi: Optional[RoiBounds] = None,
    config: Optional[ConveyorFitConfig] = None,
) -> ConveyorBeltBox:
    """Detect dominant horizontal belt surface inside ROI as an oriented box."""
    active_roi = roi or RoiBounds()
    cfg = config or ConveyorFitConfig()

    roi_pts = _crop_to_roi(points_world, active_roi)
    if len(roi_pts) < max(cfg.ransac_n, cfg.dbscan_min_points):
        raise ValueError(
            f"Insufficient points inside workspace ROI ({len(roi_pts)} points)"
        )

    _seed_open3d(cfg.seed)
    min_nz = math.cos(math.radians(float(cfg.max_tilt_deg)))

    remaining = roi_pts
    belt_plane_pts: Optional[np.ndarray] = None

    for _ in range(int(cfg.max_plane_attempts)):
        if len(remaining) < cfg.ransac_n:
            break
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(remaining)
        model, inliers = pcd.segment_plane(
            distance_threshold=float(cfg.ransac_distance_threshold_m),
            ransac_n=int(cfg.ransac_n),
            num_iterations=int(cfg.ransac_iterations),
        )
        if len(inliers) < cfg.dbscan_min_points:
            break
        normal = np.asarray(model[:3], dtype=np.float64)
        norm = float(np.linalg.norm(normal))
        if norm > 1e-12:
            normal = normal / norm
        inlier_idx = np.asarray(inliers, dtype=np.int64)
        if abs(float(normal[2])) >= min_nz:
            # Refine horizontal plane via SVD on inliers and re-gate tight residuals
            # so adjacent raised side-rails (>=10 mm above belt) are excluded.
            raw_inliers = remaining[inlier_idx]
            centroid = np.mean(raw_inliers, axis=0)
            _, _, vt = np.linalg.svd(raw_inliers - centroid, full_matrices=False)
            refined_normal = np.asarray(vt[-1], dtype=np.float64)
            refined_normal /= float(np.linalg.norm(refined_normal))
            if refined_normal[2] < 0.0:
                refined_normal = -refined_normal
            dists = np.abs((remaining - centroid) @ refined_normal)
            tight_mask = dists <= float(cfg.ransac_distance_threshold_m)
            belt_plane_pts = remaining[tight_mask]
            break
        keep_mask = np.ones((len(remaining),), dtype=bool)
        keep_mask[inlier_idx] = False
        remaining = remaining[keep_mask]

    if belt_plane_pts is None or len(belt_plane_pts) < cfg.dbscan_min_points:
        raise ValueError("No dominant horizontal conveyor belt plane found inside ROI")

    # Keep the largest contiguous DBSCAN cluster on the horizontal plane.
    plane_pcd = o3d.geometry.PointCloud()
    plane_pcd.points = o3d.utility.Vector3dVector(belt_plane_pts)
    labels = np.asarray(
        plane_pcd.cluster_dbscan(
            eps=float(cfg.dbscan_eps_m),
            min_points=int(cfg.dbscan_min_points),
            print_progress=False,
        ),
        dtype=np.int64,
    )
    valid_labels = labels[labels >= 0]
    if len(valid_labels) == 0:
        raise ValueError("DBSCAN found no contiguous conveyor belt cluster")

    unique_labels, counts = np.unique(valid_labels, return_counts=True)
    best_label = int(unique_labels[int(np.argmax(counts))])
    belt_cluster = belt_plane_pts[labels == best_label]

    center_xy, length_x, width_y, major_xy = _minimum_area_rect_2d(belt_cluster[:, :2])
    top_z_world = float(np.median(belt_cluster[:, 2]))
    thickness = float(cfg.belt_thickness_m)

    x_axis = np.array([major_xy[0], major_xy[1], 0.0], dtype=np.float64)
    x_axis = x_axis / float(np.linalg.norm(x_axis))
    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / float(np.linalg.norm(y_axis))

    t_world_belt = np.eye(4, dtype=np.float64)
    t_world_belt[:3, 0] = x_axis
    t_world_belt[:3, 1] = y_axis
    t_world_belt[:3, 2] = z_axis
    t_world_belt[:3, 3] = np.array(
        [center_xy[0], center_xy[1], top_z_world - 0.5 * thickness], dtype=np.float64
    )

    return ConveyorBeltBox(
        T_world_belt=t_world_belt,
        size_xyz=(float(length_x), float(width_y), thickness),
        top_z_world=top_z_world,
        belt_travel_axis=[float(x_axis[0]), float(x_axis[1]), float(x_axis[2])],
        belt_speed_mps=float(cfg.default_belt_speed_mps),
        inlier_count=int(len(belt_cluster)),
    )

"""Multi-sensor fusion (Mid-360 LiDAR + D435i RGB-D) in pelvis frame."""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from g1_scene_reconstructor.geometry import transform_points
from g1_scene_reconstructor.self_filter import (
    compute_self_exclusion_mask,
    filter_g1_self_returns,
)
from g1_scene_reconstructor.types import (
    CameraIntrinsics,
    FusedCloud,
    FusionConfig,
    IcpResult,
    RawCapture,
    RgbdFrame,
    SelfFilterConfig,
)


def _voxel_and_sor(
    points: np.ndarray,
    colors: Optional[np.ndarray],
    voxel_size_m: float,
    nb_neighbors: int,
    std_ratio: float,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Apply voxel downsampling and statistical outlier removal."""
    if len(points) == 0:
        empty_col = np.empty((0, 3), dtype=np.float64) if colors is not None else None
        return np.empty((0, 3), dtype=np.float32), empty_col

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    if colors is not None and len(colors) == len(points):
        pcd.colors = o3d.utility.Vector3dVector(
            np.clip(np.asarray(colors, dtype=np.float64), 0.0, 1.0)
        )

    if voxel_size_m > 0.0 and len(points) > 1:
        pcd = pcd.voxel_down_sample(float(voxel_size_m))

    if nb_neighbors > 0 and len(pcd.points) > nb_neighbors:
        pcd, _ = pcd.remove_statistical_outlier(
            nb_neighbors=int(nb_neighbors), std_ratio=float(std_ratio)
        )

    out_pts = np.asarray(pcd.points, dtype=np.float32)
    out_cols: Optional[np.ndarray] = None
    if colors is not None:
        out_cols = (
            np.asarray(pcd.colors, dtype=np.float64)
            if pcd.has_colors()
            else np.empty((len(out_pts), 3), dtype=np.float64)
        )
    return out_pts, out_cols


def backproject_rgbd_frame(
    frame: RgbdFrame,
    intrinsics: CameraIntrinsics,
    min_depth_m: float = 0.20,
    max_depth_m: float = 2.50,
) -> Tuple[np.ndarray, np.ndarray]:
    """Back-project a synchronized RGB-D frame into pelvis coordinates."""
    depth = np.asarray(frame.depth_m, dtype=np.float32)
    rgb = np.asarray(frame.rgb, dtype=np.uint8)
    valid = np.isfinite(depth) & (depth >= min_depth_m) & (depth <= max_depth_m)
    v_idx, u_idx = np.nonzero(valid)
    if len(v_idx) == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.float64)

    z = depth[v_idx, u_idx].astype(np.float64)
    x = (u_idx.astype(np.float64) - intrinsics.cx) * z / intrinsics.fx
    y = (v_idx.astype(np.float64) - intrinsics.cy) * z / intrinsics.fy
    pts_cam = np.column_stack((x, y, z))
    pts_pelvis = transform_points(pts_cam, frame.T_pelvis_camera, dtype=np.float32)
    cols = rgb[v_idx, u_idx].astype(np.float64) / 255.0
    return pts_pelvis, cols


def _alignment_score(
    fitness: float, inlier_rmse: float, max_correspondence_m: float
) -> float:
    """Truncated correspondence MSE score (lower is better)."""
    return fitness * (inlier_rmse**2) + (1.0 - fitness) * (max_correspondence_m**2)


def run_bounded_point_to_plane_icp(
    source_pcd: o3d.geometry.PointCloud,
    target_pcd: o3d.geometry.PointCloud,
    config: FusionConfig,
) -> IcpResult:
    """Run point-to-plane ICP (D435i -> Mid-360) clamped around source centroid."""
    if len(source_pcd.points) < 20 or len(target_pcd.points) < 20:
        return IcpResult(np.eye(4, dtype=np.float64), 0.0, 0.0, False, False)

    target = o3d.geometry.PointCloud(target_pcd)
    normal_radius = max(0.05, float(config.voxel_size_m) * 4.0)
    if not target.has_normals():
        target.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=normal_radius, max_nn=30)
        )

    max_corr = float(config.icp_max_correspondence_m)
    reg = o3d.pipelines.registration.registration_icp(
        source_pcd,
        target,
        max_corr,
        np.eye(4, dtype=np.float64),
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
    )

    raw_fitness = float(reg.fitness)
    raw_rmse = float(reg.inlier_rmse)
    if raw_fitness < float(config.icp_min_fitness):
        return IcpResult(
            np.eye(4, dtype=np.float64), raw_fitness, raw_rmse, False, False
        )

    src_pts = np.asarray(source_pcd.points, dtype=np.float64)
    centroid = np.mean(src_pts, axis=0)
    raw_tf = np.asarray(reg.transformation, dtype=np.float64)
    rot_mat = raw_tf[:3, :3].copy()
    raw_trans = raw_tf[:3, 3].copy()
    centroid_trans = rot_mat @ centroid + raw_trans - centroid

    clamped = False
    max_trans = max(0.0, float(config.icp_max_translation_m))
    trans_norm = float(np.linalg.norm(centroid_trans))
    if trans_norm > max_trans and trans_norm > 1e-12:
        centroid_trans = centroid_trans * (max_trans / trans_norm)
        clamped = True

    rot = Rotation.from_matrix(rot_mat)
    rotvec = rot.as_rotvec()
    angle = float(np.linalg.norm(rotvec))
    max_angle = max(0.0, math.radians(float(config.icp_max_rotation_deg)))
    if angle > max_angle and angle > 1e-12:
        rotvec = rotvec * (max_angle / angle)
        rot_mat = Rotation.from_rotvec(rotvec).as_matrix()
        clamped = True

    if not clamped:
        return IcpResult(raw_tf, raw_fitness, raw_rmse, False, True)

    bounded_tf = np.eye(4, dtype=np.float64)
    bounded_tf[:3, :3] = rot_mat
    bounded_tf[:3, 3] = centroid + centroid_trans - rot_mat @ centroid

    baseline_eval = o3d.pipelines.registration.evaluate_registration(
        source_pcd, target, max_corr, np.eye(4, dtype=np.float64)
    )
    post_eval = o3d.pipelines.registration.evaluate_registration(
        source_pcd, target, max_corr, bounded_tf
    )
    post_fitness = float(post_eval.fitness)
    post_rmse = float(post_eval.inlier_rmse)
    base_score = _alignment_score(
        float(baseline_eval.fitness), float(baseline_eval.inlier_rmse), max_corr
    )
    post_score = _alignment_score(post_fitness, post_rmse, max_corr)
    if post_fitness < float(config.icp_min_fitness) or post_score > base_score:
        return IcpResult(
            np.eye(4, dtype=np.float64), post_fitness, post_rmse, True, False
        )
    return IcpResult(bounded_tf, post_fitness, post_rmse, True, True)


def transfer_rgb_to_lidar(
    lidar_points: np.ndarray,
    rgbd_points: np.ndarray,
    rgbd_colors: np.ndarray,
    radius_m: float = 0.04,
    default_rgb: Tuple[float, float, float] = (0.65, 0.65, 0.65),
) -> np.ndarray:
    """Assign RGB colors from nearest D435i points to nearby LiDAR geometry."""
    n_lidar = len(lidar_points)
    out_colors = np.tile(np.asarray(default_rgb, dtype=np.float64), (n_lidar, 1))
    if n_lidar == 0 or len(rgbd_points) == 0 or len(rgbd_colors) == 0:
        return out_colors

    tree = cKDTree(np.asarray(rgbd_points, dtype=np.float64))
    dists, indices = tree.query(
        np.asarray(lidar_points, dtype=np.float64),
        distance_upper_bound=float(radius_m),
    )
    valid = np.isfinite(dists) & (indices < len(rgbd_colors))
    out_colors[valid] = rgbd_colors[indices[valid]]
    return out_colors


def fuse_sensors(
    capture: RawCapture,
    link_transforms: Dict[str, np.ndarray],
    self_filter_config: Optional[SelfFilterConfig] = None,
    fusion_config: Optional[FusionConfig] = None,
) -> FusedCloud:
    """Filter self-returns, denoise, align, and fuse Mid-360 and D435i clouds."""
    sf_cfg = self_filter_config or SelfFilterConfig()
    cfg = fusion_config or FusionConfig()

    # 1. LiDAR self-filtering + voxel downsample + statistical denoising.
    lidar_raw = capture.lidar_points_pelvis
    lidar_sf, lidar_keep = filter_g1_self_returns(lidar_raw, link_transforms, sf_cfg)
    removed_lidar_self = int(len(lidar_raw) - int(np.sum(lidar_keep)))
    lidar_clean, _ = _voxel_and_sor(
        lidar_sf,
        None,
        cfg.voxel_size_m,
        cfg.lidar_sor_nb_neighbors,
        cfg.lidar_sor_std_ratio,
    )

    # 2. D435i RGB-D back-projection + self-filtering + voxel downsample + SOR.
    rgbd_pts_chunks: List[np.ndarray] = []
    rgbd_col_chunks: List[np.ndarray] = []
    if capture.color_intrinsics is not None and capture.rgbd_frames:
        stride = max(1, int(cfg.rgbd_stride))
        for frame in capture.rgbd_frames[::stride]:
            pts_f, cols_f = backproject_rgbd_frame(
                frame,
                capture.color_intrinsics,
                min_depth_m=cfg.rgbd_min_depth_m,
                max_depth_m=cfg.rgbd_max_depth_m,
            )
            if len(pts_f) > 0:
                rgbd_pts_chunks.append(pts_f)
                rgbd_col_chunks.append(cols_f)

    if rgbd_pts_chunks:
        rgbd_raw_pts = np.concatenate(rgbd_pts_chunks, axis=0)
        rgbd_raw_cols = np.concatenate(rgbd_col_chunks, axis=0)
        rgbd_keep = compute_self_exclusion_mask(rgbd_raw_pts, link_transforms, sf_cfg)
        removed_rgbd_self = int(len(rgbd_raw_pts) - int(np.sum(rgbd_keep)))
        rgbd_clean, rgbd_clean_cols = _voxel_and_sor(
            rgbd_raw_pts[rgbd_keep],
            rgbd_raw_cols[rgbd_keep],
            cfg.voxel_size_m,
            cfg.rgbd_sor_nb_neighbors,
            cfg.rgbd_sor_std_ratio,
        )
        assert rgbd_clean_cols is not None
    else:
        removed_rgbd_self = 0
        rgbd_clean = np.empty((0, 3), dtype=np.float32)
        rgbd_clean_cols = np.empty((0, 3), dtype=np.float64)

    # 3. Optional bounded point-to-plane ICP (D435i -> Mid-360).
    icp_res = IcpResult(np.eye(4, dtype=np.float64), 0.0, 0.0, False, False)
    if cfg.enable_icp and len(rgbd_clean) >= 20 and len(lidar_clean) >= 20:
        src_pcd = o3d.geometry.PointCloud()
        src_pcd.points = o3d.utility.Vector3dVector(rgbd_clean.astype(np.float64))
        tgt_pcd = o3d.geometry.PointCloud()
        tgt_pcd.points = o3d.utility.Vector3dVector(lidar_clean.astype(np.float64))
        icp_res = run_bounded_point_to_plane_icp(src_pcd, tgt_pcd, cfg)
        if icp_res.applied:
            rgbd_clean = transform_points(
                rgbd_clean, icp_res.transform, dtype=np.float32
            )

    # 4. Transfer D435i RGB onto nearby LiDAR points and merge.
    lidar_colors = transfer_rgb_to_lidar(
        lidar_clean,
        rgbd_clean,
        rgbd_clean_cols,
        radius_m=cfg.color_transfer_radius_m,
        default_rgb=cfg.default_lidar_rgb,
    )

    if len(lidar_clean) > 0 and len(rgbd_clean) > 0:
        fused_pts = np.concatenate([lidar_clean, rgbd_clean], axis=0)
        fused_cols = np.concatenate([lidar_colors, rgbd_clean_cols], axis=0)
    elif len(lidar_clean) > 0:
        fused_pts = lidar_clean
        fused_cols = lidar_colors
    else:
        fused_pts = rgbd_clean
        fused_cols = rgbd_clean_cols

    return FusedCloud(
        lidar_points_pelvis=lidar_clean,
        lidar_colors=lidar_colors,
        rgbd_points_pelvis=rgbd_clean,
        rgbd_colors=rgbd_clean_cols,
        fused_points_pelvis=fused_pts,
        fused_colors=fused_cols,
        icp_applied=icp_res.applied,
        icp_fitness=icp_res.fitness,
        icp_inlier_rmse=icp_res.inlier_rmse,
        icp_transform=icp_res.transform,
        icp_clamped=icp_res.clamped,
        removed_lidar_self_count=removed_lidar_self,
        removed_rgbd_self_count=removed_rgbd_self,
    )

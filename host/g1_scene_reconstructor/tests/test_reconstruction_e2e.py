"""End-to-end host tests for G1 workstation reconstruction."""

from pathlib import Path
import shutil

import numpy as np
import pytest
from scipy.spatial import cKDTree

from tests.fixtures import create_synthetic_raw_capture


def test_load_raw_capture_and_self_filter_removes_shoulder_returns(tmp_path: Path):
    """Self-filtering removes G1 shoulder/torso/arm returns and keeps environment."""
    from g1_scene_reconstructor.io import load_raw_capture
    from g1_scene_reconstructor.kinematics import compute_g1_link_transforms
    from g1_scene_reconstructor.self_filter import filter_g1_self_returns
    from g1_scene_reconstructor.types import SelfFilterConfig

    capture_dir, gt = create_synthetic_raw_capture(
        tmp_path / "raw_capture", include_self_returns=True, include_obstacles=True
    )
    capture = load_raw_capture(capture_dir)

    assert capture.schema_version == 1
    assert capture.root_frame == "pelvis"
    assert len(capture.lidar_points_pelvis) > 0
    assert len(capture.rgbd_frames) == 1
    assert capture.color_intrinsics is not None

    link_tfs = compute_g1_link_transforms(capture.positions_by_name)
    assert "left_shoulder_roll_link" in link_tfs
    assert "right_shoulder_roll_link" in link_tfs
    assert "left_ankle_roll_link" in link_tfs

    filtered, keep_mask = filter_g1_self_returns(
        capture.lidar_points_pelvis, link_tfs, SelfFilterConfig()
    )

    assert len(filtered) < len(capture.lidar_points_pelvis)
    # No shoulder self-return points should remain within 5 mm in the filtered cloud.
    tree = cKDTree(filtered)
    shoulder_dists, _ = tree.query(gt.shoulder_self_return_points_pelvis)
    assert np.all(shoulder_dists > 0.005)
    torso_arm_dists, _ = tree.query(gt.torso_arm_self_return_points_pelvis)
    assert np.all(torso_arm_dists > 0.005)

    # Belt and floor points (in pelvis frame) must remain intact.
    t_pelvis_world = np.linalg.inv(gt.T_world_pelvis)
    belt_pelvis = (
        gt.belt_points_world @ t_pelvis_world[:3, :3].T + t_pelvis_world[:3, 3]
    )
    belt_dists, _ = tree.query(belt_pelvis)
    assert np.all(belt_dists < 0.005)

    floor_pelvis = (
        gt.floor_points_world @ t_pelvis_world[:3, :3].T + t_pelvis_world[:3, 3]
    )
    floor_dists, _ = tree.query(floor_pelvis)
    assert np.mean(floor_dists < 0.01) > 0.95


def test_sensor_fusion_transfers_rgb_and_denoise(tmp_path: Path):
    """Fusion accumulates LiDAR + D435i in pelvis and transfers RGB to LiDAR."""
    from g1_scene_reconstructor.fusion import fuse_sensors
    from g1_scene_reconstructor.io import load_raw_capture
    from g1_scene_reconstructor.kinematics import compute_g1_link_transforms
    from g1_scene_reconstructor.types import FusionConfig, SelfFilterConfig

    capture_dir, gt = create_synthetic_raw_capture(
        tmp_path / "raw_capture",
        belt_rgb=(30, 140, 220),
        include_self_returns=True,
        include_obstacles=True,
    )
    capture = load_raw_capture(capture_dir)
    link_tfs = compute_g1_link_transforms(capture.positions_by_name)

    fused = fuse_sensors(
        capture, link_tfs, SelfFilterConfig(), FusionConfig(enable_icp=False)
    )

    assert fused.removed_lidar_self_count >= len(gt.shoulder_self_return_points_pelvis)
    assert len(fused.lidar_points_pelvis) > 500
    assert len(fused.rgbd_points_pelvis) > 500
    assert len(fused.fused_points_pelvis) == (
        len(fused.lidar_points_pelvis) + len(fused.rgbd_points_pelvis)
    )
    assert fused.icp_applied is False

    # Belt LiDAR points should receive the D435i belt RGB color.
    t_pelvis_world = np.linalg.inv(gt.T_world_pelvis)
    belt_center_pelvis = (
        t_pelvis_world[:3, :3] @ gt.belt_center_world + t_pelvis_world[:3, 3]
    )
    lidar_tree = cKDTree(fused.lidar_points_pelvis)
    _, idx_center = lidar_tree.query(belt_center_pelvis)
    expected_rgb = np.array(gt.belt_rgb, dtype=np.float64) / 255.0
    assert np.allclose(fused.lidar_colors[idx_center], expected_rgb, atol=0.05)

    # Far floor LiDAR points behind/beside robot keep neutral default color.
    far_floor_world = np.array([-0.8, -1.0, 0.0], dtype=np.float64)
    far_floor_pelvis = t_pelvis_world[:3, :3] @ far_floor_world + t_pelvis_world[:3, 3]
    _, idx_floor = lidar_tree.query(far_floor_pelvis)
    assert np.allclose(
        fused.lidar_colors[idx_floor], np.array([0.65, 0.65, 0.65]), atol=0.02
    )


def test_sensor_fusion_bounded_icp_aligns_and_clamps_drift(tmp_path: Path):
    """Bounded point-to-plane ICP improves small offsets and clamps large drift."""
    from g1_scene_reconstructor.fusion import (
        fuse_sensors,
        run_bounded_point_to_plane_icp,
    )
    from g1_scene_reconstructor.io import load_raw_capture
    from g1_scene_reconstructor.kinematics import compute_g1_link_transforms
    from g1_scene_reconstructor.types import FusionConfig, SelfFilterConfig

    capture_dir, _ = create_synthetic_raw_capture(
        tmp_path / "raw_capture_perturbed",
        rgbd_perturbation_xyz=(0.015, -0.012, 0.010),
        rgbd_perturbation_rpy_deg=(0.4, -0.5, 0.8),
        include_self_returns=True,
        include_obstacles=True,
    )
    capture = load_raw_capture(capture_dir)
    link_tfs = compute_g1_link_transforms(capture.positions_by_name)

    fused_no_icp = fuse_sensors(
        capture, link_tfs, SelfFilterConfig(), FusionConfig(enable_icp=False)
    )
    fused_icp = fuse_sensors(
        capture, link_tfs, SelfFilterConfig(), FusionConfig(enable_icp=True)
    )

    assert fused_icp.icp_applied is True
    assert fused_icp.icp_fitness >= 0.15

    # Mean NN distance from RGB-D points to LiDAR points should improve after ICP.
    lidar_tree = cKDTree(fused_icp.lidar_points_pelvis)
    dists_before, _ = lidar_tree.query(fused_no_icp.rgbd_points_pelvis)
    dists_after, _ = lidar_tree.query(fused_icp.rgbd_points_pelvis)
    assert np.median(dists_after) < np.median(dists_before)
    assert np.median(dists_after) < 0.015

    # Verify explicit clamping when a large translation/rotation offset is applied.
    import open3d as o3d
    from scipy.spatial.transform import Rotation

    src = o3d.geometry.PointCloud()
    pts_src = fused_no_icp.rgbd_points_pelvis.copy()
    pts_src[:, 0] += 0.18  # Larger than 0.03 m clamp
    src.points = o3d.utility.Vector3dVector(pts_src.astype(np.float64))
    tgt = o3d.geometry.PointCloud()
    tgt.points = o3d.utility.Vector3dVector(
        fused_no_icp.lidar_points_pelvis.astype(np.float64)
    )
    tgt.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30))
    cfg = FusionConfig(
        icp_max_correspondence_m=0.25,
        icp_max_translation_m=0.03,
        icp_max_rotation_deg=2.0,
    )
    icp_res = run_bounded_point_to_plane_icp(src, tgt, cfg)
    centroid = np.mean(pts_src.astype(np.float64), axis=0)
    centroid_trans = (
        icp_res.transform[:3, :3] @ centroid + icp_res.transform[:3, 3] - centroid
    )
    rot_deg = float(
        np.degrees(Rotation.from_matrix(icp_res.transform[:3, :3]).magnitude())
    )
    assert float(np.linalg.norm(centroid_trans)) <= 0.03 + 1e-6
    assert rot_deg <= 2.0 + 1e-6
    assert icp_res.clamped is True
    assert icp_res.applied is True

    post_eval = o3d.pipelines.registration.evaluate_registration(
        src, tgt, cfg.icp_max_correspondence_m, icp_res.transform
    )
    assert abs(icp_res.fitness - float(post_eval.fitness)) < 1e-9
    assert abs(icp_res.inlier_rmse - float(post_eval.inlier_rmse)) < 1e-9


def test_bounded_icp_pure_rotation_about_centroid_is_not_falsely_clamped():
    """Pure 3 deg rotation far from pelvis origin is not clamped on translation."""
    import open3d as o3d
    from scipy.spatial.transform import Rotation

    from g1_scene_reconstructor.fusion import run_bounded_point_to_plane_icp
    from g1_scene_reconstructor.types import FusionConfig

    xx, yy = np.meshgrid(np.linspace(0.9, 1.5, 25), np.linspace(-0.3, 0.3, 25))
    top = np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, 0.8)])
    wz, wy = np.meshgrid(np.linspace(0.6, 0.8, 12), np.linspace(-0.3, 0.3, 25))
    front = np.column_stack([np.full(wz.size, 0.9), wy.ravel(), wz.ravel()])
    sx, sz = np.meshgrid(np.linspace(0.9, 1.5, 25), np.linspace(0.6, 0.8, 12))
    side = np.column_stack([sx.ravel(), np.full(sx.size, -0.3), sz.ravel()])
    tgt_pts = np.vstack([top, front, side])

    centroid = np.mean(tgt_pts, axis=0)
    rot_3 = Rotation.from_euler("z", 3.0, degrees=True).as_matrix()
    src_pts = (tgt_pts - centroid) @ rot_3.T + centroid

    src = o3d.geometry.PointCloud()
    src.points = o3d.utility.Vector3dVector(src_pts)
    tgt = o3d.geometry.PointCloud()
    tgt.points = o3d.utility.Vector3dVector(tgt_pts)

    res = run_bounded_point_to_plane_icp(
        src,
        tgt,
        FusionConfig(
            icp_max_correspondence_m=0.08,
            icp_max_translation_m=0.03,
            icp_max_rotation_deg=5.0,
        ),
    )
    assert res.applied is True
    assert res.clamped is False
    # Origin translation exceeds 0.03 m due to ~1.2 m lever arm, yet alignment holds.
    assert float(np.linalg.norm(res.transform[:3, 3])) > 0.04
    assert res.inlier_rmse < 1e-4


def test_bounded_icp_rejects_low_fitness_or_worsened_clamped_transform():
    """Post-clamp evaluation rejects transforms with low fitness or worse score."""
    import open3d as o3d
    from scipy.spatial.transform import Rotation

    from g1_scene_reconstructor.fusion import run_bounded_point_to_plane_icp
    from g1_scene_reconstructor.types import FusionConfig

    # Case 1: Post-clamp fitness drops below icp_min_fitness.
    xs = np.linspace(0.0, 0.4, 41)
    ys = np.linspace(-0.15, 0.15, 16)
    xxs, yys = np.meshgrid(xs, ys)
    p_floor = np.column_stack([xxs.ravel(), yys.ravel(), np.zeros(xxs.size)])
    z_end, y_end = np.meshgrid(np.linspace(0.0, 0.15, 16), ys)
    p_end = np.column_stack([np.full(z_end.size, 0.4), y_end.ravel(), z_end.ravel()])
    tgt_pts = np.vstack([p_floor, p_end])
    src_pts = tgt_pts + np.array([0.22, 0.0, 0.0])

    tgt = o3d.geometry.PointCloud()
    tgt.points = o3d.utility.Vector3dVector(tgt_pts)
    src = o3d.geometry.PointCloud()
    src.points = o3d.utility.Vector3dVector(src_pts)

    res_low_fit = run_bounded_point_to_plane_icp(
        src,
        tgt,
        FusionConfig(
            icp_max_correspondence_m=0.12,
            icp_max_translation_m=0.005,
            icp_max_rotation_deg=1.0,
            icp_min_fitness=0.70,
        ),
    )
    assert res_low_fit.clamped is True
    assert res_low_fit.applied is False
    assert res_low_fit.fitness < 0.70
    assert np.allclose(res_low_fit.transform, np.eye(4))

    # Case 2: Post-clamp alignment score worsens relative to identity.
    wx, wy = np.meshgrid(np.linspace(-0.5, 0.5, 20), np.linspace(-0.5, 0.5, 20))
    plane_z = np.column_stack([wx.ravel(), wy.ravel(), np.zeros(wx.size)])
    wall_x = np.column_stack([np.full(wx.size, 0.5), wy.ravel(), wx.ravel() + 0.5])
    tgt_w = np.vstack([plane_z, wall_x])
    r_big = Rotation.from_euler("xyz", [6.0, 0.0, 0.0], degrees=True).as_matrix()
    src_w = (tgt_w @ r_big.T) + np.array([0.08, 0.0, 0.0])

    tw_pcd = o3d.geometry.PointCloud()
    tw_pcd.points = o3d.utility.Vector3dVector(tgt_w)
    sw_pcd = o3d.geometry.PointCloud()
    sw_pcd.points = o3d.utility.Vector3dVector(src_w)

    res_worsen = run_bounded_point_to_plane_icp(
        sw_pcd,
        tw_pcd,
        FusionConfig(
            icp_max_correspondence_m=0.20,
            icp_max_translation_m=0.01,
            icp_max_rotation_deg=0.1,
            icp_min_fitness=0.50,
        ),
    )
    assert res_worsen.clamped is True
    assert res_worsen.applied is False
    assert np.allclose(res_worsen.transform, np.eye(4))


def test_floor_grounding_recovers_T_world_pelvis_on_tilted_stance(tmp_path: Path):
    """Floor RANSAC + ankle/IMU validation recovers T_world_pelvis accurately."""
    from scipy.spatial.transform import Rotation

    from g1_scene_reconstructor.floor_grounding import fit_floor_and_ground_pelvis
    from g1_scene_reconstructor.fusion import fuse_sensors
    from g1_scene_reconstructor.io import load_raw_capture
    from g1_scene_reconstructor.kinematics import compute_g1_link_transforms
    from g1_scene_reconstructor.types import FloorConfig, FusionConfig, SelfFilterConfig

    capture_dir, gt = create_synthetic_raw_capture(
        tmp_path / "raw_capture_tilted",
        pelvis_pitch_deg=3.0,
        pelvis_roll_deg=-2.0,
    )
    capture = load_raw_capture(capture_dir)
    link_tfs = compute_g1_link_transforms(capture.positions_by_name)
    fused = fuse_sensors(
        capture, link_tfs, SelfFilterConfig(), FusionConfig(enable_icp=False)
    )

    floor = fit_floor_and_ground_pelvis(
        fused.lidar_points_pelvis, capture, link_tfs, FloorConfig()
    )

    assert np.allclose(floor.T_world_pelvis[:2, 3], [0.0, 0.0], atol=1e-9)
    assert abs(floor.T_world_pelvis[2, 3] - gt.T_world_pelvis[2, 3]) < 0.010

    rot_err_rad = Rotation.from_matrix(
        floor.T_world_pelvis[:3, :3].T @ gt.T_world_pelvis[:3, :3]
    ).magnitude()
    assert np.degrees(rot_err_rad) < 0.5

    # Grounded floor points must lie on Z = 0.
    t_pelvis_gt = np.linalg.inv(gt.T_world_pelvis)
    floor_pelvis = gt.floor_points_world @ t_pelvis_gt[:3, :3].T + t_pelvis_gt[:3, 3]
    floor_world = (
        floor_pelvis @ floor.T_world_pelvis[:3, :3].T + floor.T_world_pelvis[:3, 3]
    )
    assert abs(float(np.mean(floor_world[:, 2]))) < 0.005
    assert float(np.std(floor_world[:, 2])) < 0.005
    assert floor.imu_gravity_angle_deg is not None
    assert floor.imu_gravity_angle_deg < 1.0
    assert floor.mean_ankle_sole_error_m is not None
    assert floor.mean_ankle_sole_error_m < 0.01


def test_floor_grounding_rejects_inconsistent_imu_gravity(tmp_path: Path):
    """Floor grounding fails fast if fitted floor disagrees with IMU gravity."""
    import pytest

    from g1_scene_reconstructor.floor_grounding import fit_floor_and_ground_pelvis
    from g1_scene_reconstructor.fusion import fuse_sensors
    from g1_scene_reconstructor.io import load_raw_capture
    from g1_scene_reconstructor.kinematics import compute_g1_link_transforms
    from g1_scene_reconstructor.types import FloorConfig, FusionConfig, SelfFilterConfig

    capture_dir, _ = create_synthetic_raw_capture(
        tmp_path / "raw_capture_bad_imu",
        imu_gravity_override=(0.0, 0.7071, -0.7071),
    )
    capture = load_raw_capture(capture_dir)
    link_tfs = compute_g1_link_transforms(capture.positions_by_name)
    fused = fuse_sensors(
        capture, link_tfs, SelfFilterConfig(), FusionConfig(enable_icp=False)
    )

    with pytest.raises(ValueError, match="IMU gravity"):
        fit_floor_and_ground_pelvis(
            fused.lidar_points_pelvis, capture, link_tfs, FloorConfig()
        )


def test_floor_grounding_rejects_inverted_imu_gravity(tmp_path: Path):
    """Exact 180-deg inverted IMU gravity fails validation instead of flipping world."""
    import pytest

    from g1_scene_reconstructor.floor_grounding import fit_floor_and_ground_pelvis
    from g1_scene_reconstructor.fusion import fuse_sensors
    from g1_scene_reconstructor.io import load_raw_capture
    from g1_scene_reconstructor.kinematics import compute_g1_link_transforms
    from g1_scene_reconstructor.types import FloorConfig, FusionConfig, SelfFilterConfig

    capture_dir, _ = create_synthetic_raw_capture(
        tmp_path / "raw_capture_inverted_imu",
        imu_gravity_override=(0.0, 0.0, 1.0),
    )
    capture = load_raw_capture(capture_dir)
    link_tfs = compute_g1_link_transforms(capture.positions_by_name)
    fused = fuse_sensors(
        capture, link_tfs, SelfFilterConfig(), FusionConfig(enable_icp=False)
    )

    with pytest.raises(ValueError, match="IMU gravity"):
        fit_floor_and_ground_pelvis(
            fused.lidar_points_pelvis, capture, link_tfs, FloorConfig()
        )

    # Even without ankle soles and with overhead ceiling points, inverted IMU must fail.
    capture.kinematic_transforms = {}
    cx, cy = np.meshgrid(np.linspace(-0.8, 1.2, 15), np.linspace(-0.8, 0.8, 15))
    ceiling_pts = np.column_stack(
        [cx.ravel(), cy.ravel(), np.full(cx.size, 2.0)]
    ).astype(np.float32)
    lidar_with_ceiling = np.vstack([fused.lidar_points_pelvis, ceiling_pts])

    with pytest.raises(ValueError, match="IMU gravity"):
        fit_floor_and_ground_pelvis(lidar_with_ceiling, capture, {}, FloorConfig())


def test_conveyor_belt_fitting_recovers_oriented_box(tmp_path: Path):
    """Belt fitting isolates the horizontal belt inside ROI and recovers OBB."""
    from g1_scene_reconstructor.conveyor_fit import fit_conveyor_belt
    from g1_scene_reconstructor.floor_grounding import fit_floor_and_ground_pelvis
    from g1_scene_reconstructor.fusion import fuse_sensors
    from g1_scene_reconstructor.io import load_raw_capture
    from g1_scene_reconstructor.kinematics import compute_g1_link_transforms
    from g1_scene_reconstructor.types import (
        ConveyorFitConfig,
        FloorConfig,
        FusionConfig,
        RoiBounds,
        SelfFilterConfig,
    )

    capture_dir, gt = create_synthetic_raw_capture(
        tmp_path / "raw_capture_belt",
        belt_center_xy=(0.65, 0.05),
        belt_top_z=0.82,
        belt_length=1.20,
        belt_width=0.45,
        belt_yaw_deg=78.0,
        include_self_returns=True,
        include_obstacles=True,
    )
    capture = load_raw_capture(capture_dir)
    link_tfs = compute_g1_link_transforms(capture.positions_by_name)
    fused = fuse_sensors(
        capture, link_tfs, SelfFilterConfig(), FusionConfig(enable_icp=False)
    )
    floor = fit_floor_and_ground_pelvis(
        fused.lidar_points_pelvis, capture, link_tfs, FloorConfig()
    )
    pts_world = (
        fused.fused_points_pelvis @ floor.T_world_pelvis[:3, :3].T
        + floor.T_world_pelvis[:3, 3]
    )

    belt = fit_conveyor_belt(pts_world, RoiBounds(), ConveyorFitConfig())

    expected_center_z = gt.belt_top_z_world - ConveyorFitConfig().belt_thickness_m / 2.0
    assert np.linalg.norm(belt.T_world_belt[:2, 3] - gt.belt_center_world[:2]) < 0.020
    assert abs(belt.T_world_belt[2, 3] - expected_center_z) < 0.010
    assert abs(belt.top_z_world - gt.belt_top_z_world) < 0.010
    assert abs(belt.size_xyz[0] - gt.belt_length_x) < 0.030
    assert abs(belt.size_xyz[1] - gt.belt_width_y) < 0.030

    # Major axis direction matches ground-truth yaw modulo 180 deg.
    gt_dir = np.array([np.cos(gt.belt_yaw_rad), np.sin(gt.belt_yaw_rad), 0.0])
    cos_ang = abs(float(np.dot(belt.T_world_belt[:3, 0], gt_dir)))
    yaw_err_deg = np.degrees(np.arccos(np.clip(cos_ang, 0.0, 1.0)))
    assert yaw_err_deg < 2.0


def test_reconstruct_scene_end_to_end_and_scene_meta_roundtrip(tmp_path: Path):
    """reconstruct_scene emits scene_meta.yaml + fused_world.ply accurately."""
    import open3d as o3d
    import yaml

    from g1_scene_reconstructor.io import load_scene_meta
    from g1_scene_reconstructor.pipeline import reconstruct_scene
    from g1_scene_reconstructor.types import ReconstructionConfig

    capture_dir, gt = create_synthetic_raw_capture(
        tmp_path / "raw_capture",
        pelvis_pitch_deg=2.5,
        pelvis_roll_deg=-1.5,
        belt_center_xy=(0.65, 0.05),
        belt_top_z=0.82,
        belt_length=1.20,
        belt_width=0.45,
        belt_yaw_deg=78.0,
        rgbd_perturbation_xyz=(0.012, -0.010, 0.008),
        include_self_returns=True,
        include_obstacles=True,
    )
    scene_dir = tmp_path / "scenes" / "lab_cell"

    res = reconstruct_scene(
        capture_dir, scene_dir, ReconstructionConfig(), scene_name="lab_cell"
    )

    assert res.scene_meta_path.is_file()
    assert res.fused_cloud_path.is_file()
    assert res.scene_meta.scene_name == "lab_cell"

    # Shoulder self-returns must be absent from saved world cloud.
    saved_pcd = o3d.io.read_point_cloud(res.fused_cloud_path)
    saved_pts = np.asarray(saved_pcd.points, dtype=np.float64)
    assert len(saved_pts) > 500
    shoulder_world = (
        gt.shoulder_self_return_points_pelvis @ gt.T_world_pelvis[:3, :3].T
        + gt.T_world_pelvis[:3, 3]
    )
    dists, _ = cKDTree(saved_pts).query(shoulder_world)
    assert np.all(dists > 0.01)

    # Round-trip scene_meta.yaml and test editable conveyor fields.
    loaded = load_scene_meta(res.scene_meta_path)
    assert abs(loaded.T_world_pelvis[2, 3] - gt.T_world_pelvis[2, 3]) < 0.010
    assert abs(loaded.conveyor_belt.top_z_world - gt.belt_top_z_world) < 0.010
    assert (
        np.linalg.norm(
            loaded.conveyor_belt.T_world_belt[:2, 3] - gt.belt_center_world[:2]
        )
        < 0.020
    )
    assert "left_shoulder_pitch_joint" in loaded.standing_joints
    assert loaded.camera_intrinsics is not None
    assert loaded.camera_intrinsics.width == 848
    assert loaded.camera_intrinsics.height == 480

    # Editing belt_travel_axis, belt_speed_mps, and T_world_belt takes effect.
    with open(res.scene_meta_path, "r", encoding="utf-8") as handle:
        raw_yaml = yaml.safe_load(handle)
    raw_yaml["conveyor_belt"]["belt_travel_axis"] = [0.0, -1.0, 0.0]
    raw_yaml["conveyor_belt"]["belt_speed_mps"] = 0.25
    raw_yaml["conveyor_belt"]["T_world_belt"][0][3] = 0.70
    raw_yaml["conveyor_belt"]["T_world_belt"][1][3] = 0.02
    raw_yaml["conveyor_belt"]["T_world_belt"][2][3] = 0.80
    with open(res.scene_meta_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(raw_yaml, handle, sort_keys=False)

    edited = load_scene_meta(res.scene_meta_path)
    assert edited.conveyor_belt.belt_travel_axis == [0.0, -1.0, 0.0]
    assert edited.conveyor_belt.belt_speed_mps == 0.25
    assert np.allclose(edited.conveyor_belt.T_world_belt[:3, 3], [0.70, 0.02, 0.80])


def test_reconstruct_scene_cli_and_preview_geometries(tmp_path: Path):
    """reconstruct-scene and preview-scene CLIs run end-to-end with Open3D preview."""
    import open3d as o3d

    from g1_scene_reconstructor.cli import preview_scene_main, reconstruct_scene_main
    from g1_scene_reconstructor.io import load_scene_meta
    from g1_scene_reconstructor.preview import build_preview_geometries

    capture_dir, gt = create_synthetic_raw_capture(
        tmp_path / "raw_capture_cli",
        belt_center_xy=(0.65, 0.05),
        belt_top_z=0.82,
        belt_length=1.20,
        belt_width=0.45,
        belt_yaw_deg=78.0,
    )
    scene_dir = tmp_path / "scene_cli"

    rc = reconstruct_scene_main(
        [
            "--capture",
            str(capture_dir),
            "--output",
            str(scene_dir),
            "--scene-name",
            "cli_cell",
            "--roi",
            "0.2",
            "1.9",
            "-1.0",
            "1.0",
            "0.5",
            "1.2",
            "--belt-speed",
            "0.18",
            "--no-icp",
        ]
    )
    assert rc == 0

    meta = load_scene_meta(scene_dir / "scene_meta.yaml")
    assert meta.scene_name == "cli_cell"
    assert meta.workspace_roi.x_min == 0.2
    assert meta.workspace_roi.z_max == 1.2
    assert meta.conveyor_belt.belt_speed_mps == 0.18
    assert abs(meta.T_world_pelvis[2, 3] - gt.T_world_pelvis[2, 3]) < 0.010
    assert isinstance(meta.artifacts.get("static_obstacles_visual_mesh"), str)
    assert isinstance(meta.artifacts.get("static_obstacles_collision_meshes_obj"), list)
    assert isinstance(meta.artifacts.get("static_obstacles_collision_meshes_stl"), list)

    geoms = build_preview_geometries(scene_dir, show_roi=True, show_skeleton=True)
    assert isinstance(geoms.fused_cloud, o3d.geometry.PointCloud)
    assert len(geoms.fused_cloud.points) > 500
    assert isinstance(geoms.floor_plane, o3d.geometry.TriangleMesh)
    assert len(geoms.floor_plane.triangles) > 0
    assert abs(float(np.asarray(geoms.floor_plane.vertices)[:, 2].mean())) < 0.01
    assert isinstance(geoms.conveyor_belt_box, o3d.geometry.OrientedBoundingBox)
    assert np.allclose(
        geoms.conveyor_belt_box.center, meta.conveyor_belt.T_world_belt[:3, 3]
    )
    assert isinstance(geoms.belt_travel_arrow, o3d.geometry.TriangleMesh)
    assert isinstance(geoms.obstacle_mesh, o3d.geometry.TriangleMesh)
    assert len(geoms.obstacle_mesh.triangles) > 0
    assert geoms.roi_box is not None
    assert geoms.robot_skeleton is not None
    assert len(geoms.as_list()) >= 8

    assert preview_scene_main(["--scene", str(scene_dir), "--headless"]) == 0


def test_synthetic_fixture_and_pipeline_work_without_urdf_asset(
    tmp_path: Path, monkeypatch
):
    """Fixture and pipeline fall back cleanly to BUILTIN_G1_JOINTS without URDF XML."""
    import open3d as o3d

    from g1_scene_reconstructor import kinematics
    from g1_scene_reconstructor.pipeline import reconstruct_scene
    from g1_scene_reconstructor.types import ReconstructionConfig
    import tests.fixtures as fixtures

    monkeypatch.setattr(fixtures, "DEFAULT_URDF_PATH", tmp_path / "nonexistent.urdf")
    monkeypatch.setattr(kinematics, "_find_default_urdf", lambda: None)

    capture_dir, gt = fixtures.create_synthetic_raw_capture(
        tmp_path / "raw_no_urdf",
        belt_center_xy=(0.65, 0.05),
        belt_top_z=0.82,
        belt_length=1.20,
        belt_width=0.45,
        belt_yaw_deg=78.0,
        include_self_returns=True,
        include_obstacles=True,
    )
    scene_dir = tmp_path / "scene_no_urdf"
    res = reconstruct_scene(
        capture_dir, scene_dir, ReconstructionConfig(), scene_name="no_urdf_cell"
    )

    assert abs(res.scene_meta.T_world_pelvis[2, 3] - gt.T_world_pelvis[2, 3]) < 0.010
    assert abs(res.floor_model.pelvis_height_m - gt.T_world_pelvis[2, 3]) < 0.010
    assert abs(res.scene_meta.conveyor_belt.top_z_world - gt.belt_top_z_world) < 0.010
    assert (
        np.linalg.norm(
            res.scene_meta.conveyor_belt.T_world_belt[:2, 3] - gt.belt_center_world[:2]
        )
        < 0.020
    )
    assert res.fused_cloud.removed_lidar_self_count >= len(
        gt.shoulder_self_return_points_pelvis
    )

    saved_pcd = o3d.io.read_point_cloud(res.fused_cloud_path)
    saved_pts = np.asarray(saved_pcd.points, dtype=np.float64)
    shoulder_world = (
        gt.shoulder_self_return_points_pelvis @ gt.T_world_pelvis[:3, :3].T
        + gt.T_world_pelvis[:3, 3]
    )
    dists, _ = cKDTree(saved_pts).query(shoulder_world)
    assert np.all(dists > 0.01)


def test_load_raw_capture_raises_on_stale_extra_rgbd_frames(tmp_path: Path):
    """Fail fast when rgbd/frame_*.npz exceeds rgbd_summary.frame_count."""
    from g1_scene_reconstructor.io import load_raw_capture

    capture_dir, _ = create_synthetic_raw_capture(tmp_path / "raw_capture")
    shutil.copy2(
        capture_dir / "rgbd" / "frame_0000.npz",
        capture_dir / "rgbd" / "frame_0001.npz",
    )

    with pytest.raises(ValueError, match="frame_count"):
        load_raw_capture(capture_dir)


def test_load_raw_capture_raises_on_missing_rgbd_frames(tmp_path: Path):
    """Fail fast when rgbd/frame_*.npz has fewer files than rgbd_summary.frame_count."""
    from g1_scene_reconstructor.io import load_raw_capture

    capture_dir, _ = create_synthetic_raw_capture(tmp_path / "raw_capture")
    (capture_dir / "rgbd" / "frame_0000.npz").unlink()

    with pytest.raises(ValueError, match="frame_count"):
        load_raw_capture(capture_dir)

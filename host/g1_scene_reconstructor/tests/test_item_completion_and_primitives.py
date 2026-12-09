"""Tests for item silhouette completion and optional primitive shape fitting (#16)."""

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation


def test_shared_minimum_area_rect_2d_and_belt_leveling_round_trip():
    """minimum_area_rect_2d and BeltLevelingTransform round-trip accurately."""
    from g1_scene_reconstructor.belt_plane import (
        BeltPlane,
        compute_belt_leveling_transform,
    )
    from g1_scene_reconstructor.geometry import minimum_area_rect_2d

    # Rotated 0.20 x 0.08 rectangle rotated by +30 deg.
    yaw_rad = np.deg2rad(30.0)
    rot_2d = np.array(
        [
            [np.cos(yaw_rad), -np.sin(yaw_rad)],
            [np.sin(yaw_rad), np.cos(yaw_rad)],
        ],
        dtype=np.float64,
    )
    corners = np.array(
        [
            [-0.10, -0.04],
            [0.10, -0.04],
            [0.10, 0.04],
            [-0.10, 0.04],
        ],
        dtype=np.float64,
    )
    center_gt = np.array([0.05, -0.03], dtype=np.float64)
    pts_xy = corners @ rot_2d.T + center_gt

    center, length_x, width_y, major = minimum_area_rect_2d(pts_xy)
    assert np.allclose(center, center_gt, atol=1e-6)
    assert length_x == pytest.approx(0.20, abs=1e-6)
    assert width_y == pytest.approx(0.08, abs=1e-6)
    assert abs(float(np.dot(major, rot_2d[:, 0]))) == pytest.approx(1.0, abs=1e-6)

    # BeltLevelingTransform round-trip on a tilted belt plane.
    tilt_rot = Rotation.from_euler("xy", [3.0, -4.0], degrees=True).as_matrix()
    normal = tilt_rot[:, 2]
    point_on_plane = np.array([0.1, -0.2, 0.015], dtype=np.float64)
    d = -float(np.dot(normal, point_on_plane))
    plane = BeltPlane(
        normal=normal,
        d=d,
        inlier_count=100,
        tilt_deg=5.0,
        is_fitted=True,
    )
    pts_bt = (
        np.array(
            [
                [-0.05, 0.02, 0.03],
                [0.04, -0.01, 0.06],
                [0.00, 0.00, 0.01],
            ],
            dtype=np.float64,
        )
        @ tilt_rot.T
        + point_on_plane
    )
    leveling = compute_belt_leveling_transform(pts_bt, plane)
    leveled = leveling.to_leveled(pts_bt)
    assert np.allclose(leveled[:, 2], [0.03, 0.06, 0.01], atol=1e-6)
    restored = leveling.from_leveled(leveled)
    assert np.allclose(restored, pts_bt, atol=1e-9)

    vecs = np.array([[1.0, 0.0, 0.0], normal], dtype=np.float64)
    vecs_lvl = leveling.rotate_vectors_to_leveled(vecs)
    assert np.allclose(vecs_lvl[1], [0.0, 0.0, 1.0], atol=1e-9)

    # Unfitted global flat plane is identity.
    flat_lvl = compute_belt_leveling_transform(pts_bt, BeltPlane.global_flat())
    assert flat_lvl.is_fitted is False
    assert np.allclose(flat_lvl.to_leveled(pts_bt), pts_bt)
    assert np.allclose(flat_lvl.from_leveled(pts_bt), pts_bt)


def test_primitive_and_silhouette_configs_validate():
    """PrimitiveFitConfig and SilhouetteCompletionConfig validate bounds."""
    from g1_scene_reconstructor.types import (
        VALID_PRIMITIVE_SHAPES,
        ItemReconstructionConfig,
        PrimitiveFitConfig,
        SilhouetteCompletionConfig,
        parse_primitive_shape,
    )

    assert VALID_PRIMITIVE_SHAPES == ("freeform", "cylinder", "box")
    for shape_name in VALID_PRIMITIVE_SHAPES:
        assert parse_primitive_shape(shape_name) == shape_name
    with pytest.raises(ValueError, match="primitive_fit"):
        parse_primitive_shape("sphere")

    default_cfg = ItemReconstructionConfig()
    assert default_cfg.primitive_fit.shape == "freeform"
    assert default_cfg.silhouette.suppress_cast_shadows is True
    assert default_cfg.silhouette.shadow_min_lum_ratio == pytest.approx(0.20)
    assert default_cfg.silhouette.shadow_max_chroma_deg == pytest.approx(10.0)
    default_cfg.primitive_fit.validate()
    default_cfg.silhouette.validate()

    for bad_prim in (
        PrimitiveFitConfig(shape="sphere"),  # type: ignore[arg-type]
        PrimitiveFitConfig(shape=""),  # type: ignore[arg-type]
        PrimitiveFitConfig(cylinder_sections=7),
        PrimitiveFitConfig(height_percentile=0.0),
        PrimitiveFitConfig(height_percentile=101.0),
        PrimitiveFitConfig(height_percentile=float("nan")),
    ):
        with pytest.raises(ValueError, match="primitive_fit"):
            bad_prim.validate()

    for bad_sil in (
        SilhouetteCompletionConfig(rgb_diff_threshold=0.0),
        SilhouetteCompletionConfig(rgb_diff_threshold=-5.0),
        SilhouetteCompletionConfig(depth_diff_threshold_m=0.0),
        SilhouetteCompletionConfig(min_depth_m=0.0),
        SilhouetteCompletionConfig(max_depth_m=0.15, min_depth_m=0.20),
        SilhouetteCompletionConfig(max_frames=0),
        SilhouetteCompletionConfig(morph_kernel_px=-1),
        SilhouetteCompletionConfig(morph_kernel_px=4),
        SilhouetteCompletionConfig(min_silhouette_pixels=0),
        SilhouetteCompletionConfig(height_percentile=0.0),
        SilhouetteCompletionConfig(height_percentile=101.0),
        SilhouetteCompletionConfig(collapse_ratio=0.0),
        SilhouetteCompletionConfig(collapse_ratio=1.2),
        SilhouetteCompletionConfig(footprint_grid_step_m=-0.001),
        SilhouetteCompletionConfig(max_camera_translation_diff_m=-0.01),
        SilhouetteCompletionConfig(max_camera_translation_diff_m=float("nan")),
        SilhouetteCompletionConfig(max_camera_rotation_diff_deg=-1.0),
        SilhouetteCompletionConfig(max_camera_rotation_diff_deg=181.0),
        SilhouetteCompletionConfig(max_camera_rotation_diff_deg=float("nan")),
        SilhouetteCompletionConfig(shadow_min_lum_ratio=-0.1),
        SilhouetteCompletionConfig(shadow_min_lum_ratio=1.0),
        SilhouetteCompletionConfig(shadow_min_lum_ratio=1.2),
        SilhouetteCompletionConfig(shadow_min_lum_ratio=float("nan")),
        SilhouetteCompletionConfig(shadow_max_chroma_deg=-1.0),
        SilhouetteCompletionConfig(shadow_max_chroma_deg=91.0),
        SilhouetteCompletionConfig(shadow_max_chroma_deg=float("nan")),
    ):
        with pytest.raises(ValueError, match="silhouette"):
            bad_sil.validate()


def test_fit_item_primitive_cylinder_and_box():
    """fit_item_primitive fits analytic cylinder and oriented box with minimal hulls."""
    import trimesh

    from g1_scene_reconstructor.obstacle_mesh import o3d_mesh_to_trimesh
    from g1_scene_reconstructor.primitive_fit import (
        FittedItemPrimitive,
        fit_item_primitive,
    )
    from g1_scene_reconstructor.types import PrimitiveFitConfig

    # 1. Filled circular cylinder (radius=0.05m, height=0.045m, center=(0.04, -0.02)).
    r_gt = 0.050
    h_gt = 0.045
    c_gt = np.array([0.04, -0.02], dtype=np.float64)
    xs = np.linspace(c_gt[0] - r_gt, c_gt[0] + r_gt, 35)
    ys = np.linspace(c_gt[1] - r_gt, c_gt[1] + r_gt, 35)
    zs = np.linspace(0.015, h_gt, 8)
    gx, gy, gz = np.meshgrid(xs, ys, zs)
    cyl_pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    in_disk = np.hypot(cyl_pts[:, 0] - c_gt[0], cyl_pts[:, 1] - c_gt[1]) <= r_gt
    cyl_pts = cyl_pts[in_disk]
    cyl_rgb = np.array([0.92, 0.80, 0.18], dtype=np.float64)
    cyl_cols = np.tile(cyl_rgb, (len(cyl_pts), 1))

    fitted_cyl = fit_item_primitive(
        cyl_pts, cyl_cols, PrimitiveFitConfig(shape="cylinder")
    )
    assert isinstance(fitted_cyl, FittedItemPrimitive)
    assert fitted_cyl.summary.shape == "cylinder"
    assert fitted_cyl.summary.radius_m == pytest.approx(r_gt, abs=0.003)
    assert fitted_cyl.summary.height_m == pytest.approx(h_gt, abs=0.003)
    assert fitted_cyl.summary.yaw_deg == pytest.approx(0.0, abs=1e-6)
    assert fitted_cyl.yaw_rad_belt_top == pytest.approx(0.0, abs=1e-6)
    assert np.allclose(fitted_cyl.local_origin_belt_top[:2], c_gt, atol=0.003)
    assert fitted_cyl.local_origin_belt_top[2] == pytest.approx(0.5 * h_gt, abs=0.002)
    assert fitted_cyl.size_xyz[0] == pytest.approx(2.0 * r_gt, abs=0.006)
    assert fitted_cyl.size_xyz[1] == pytest.approx(2.0 * r_gt, abs=0.006)
    assert fitted_cyl.size_xyz[2] == pytest.approx(h_gt, abs=0.003)

    cyl_tm = o3d_mesh_to_trimesh(fitted_cyl.visual_mesh)
    assert cyl_tm.is_watertight
    assert float(cyl_tm.volume) == pytest.approx(np.pi * (r_gt**2) * h_gt, rel=0.15)
    assert np.allclose(
        np.mean(np.asarray(fitted_cyl.visual_mesh.vertex_colors), axis=0),
        cyl_rgb,
        atol=0.01,
    )
    assert len(fitted_cyl.collision_hulls) == 1
    assert fitted_cyl.collision_hulls[0].is_watertight
    assert fitted_cyl.collision_hulls[0].is_convex

    # 2. Oriented rectangular box (0.16 x 0.08 x 0.06 m, rotated +32 deg around Z).
    box_gt = (0.16, 0.08, 0.06)
    yaw_gt_deg = 32.0
    rot_box = Rotation.from_euler("z", yaw_gt_deg, degrees=True).as_matrix()[:2, :2]
    bx = np.linspace(-0.5 * box_gt[0], 0.5 * box_gt[0], 24)
    by = np.linspace(-0.5 * box_gt[1], 0.5 * box_gt[1], 14)
    bz = np.linspace(0.015, box_gt[2], 10)
    gbx, gby, gbz = np.meshgrid(bx, by, bz)
    box_local_xy = np.column_stack([gbx.ravel(), gby.ravel()])
    box_rot_xy = box_local_xy @ rot_box.T + np.array([-0.05, 0.03], dtype=np.float64)
    box_pts = np.column_stack([box_rot_xy, gbz.ravel()])
    box_rgb = np.array([0.20, 0.60, 0.85], dtype=np.float64)
    box_cols = np.tile(box_rgb, (len(box_pts), 1))

    fitted_box = fit_item_primitive(box_pts, box_cols, PrimitiveFitConfig(shape="box"))
    assert fitted_box.summary.shape == "box"
    assert fitted_box.summary.radius_m is None
    assert fitted_box.summary.height_m == pytest.approx(box_gt[2], abs=0.003)
    assert np.allclose(fitted_box.local_origin_belt_top[:2], [-0.05, 0.03], atol=0.003)
    assert np.allclose(fitted_box.size_xyz, box_gt, atol=0.004)
    yaw_err = abs((fitted_box.summary.yaw_deg - yaw_gt_deg + 90.0) % 180.0 - 90.0)
    assert yaw_err < 1.5

    box_tm = o3d_mesh_to_trimesh(fitted_box.visual_mesh)
    assert box_tm.is_watertight
    assert isinstance(box_tm, trimesh.Trimesh)
    assert float(box_tm.volume) == pytest.approx(
        box_gt[0] * box_gt[1] * box_gt[2], rel=0.10
    )
    assert len(fitted_box.collision_hulls) == 1
    assert fitted_box.collision_hulls[0].is_watertight
    assert fitted_box.collision_hulls[0].is_convex
    assert len(fitted_box.collision_hulls[0].faces) == 12

    # 3. Error handling for freeform/invalid shapes and degenerate point sets.
    with pytest.raises(ValueError):
        fit_item_primitive(cyl_pts, cyl_cols, PrimitiveFitConfig(shape="freeform"))
    with pytest.raises(ValueError):
        fit_item_primitive(cyl_pts[:2], cyl_cols[:2], PrimitiveFitConfig(shape="box"))
    flat_pts = np.column_stack([cyl_pts[:, :2], np.zeros(len(cyl_pts))])
    with pytest.raises(ValueError):
        fit_item_primitive(flat_pts, cyl_cols, PrimitiveFitConfig(shape="cylinder"))


def test_complete_item_silhouette_from_rgbd_dropout_collapse_and_tilted_belt(
    tmp_path: Path,
):
    """Empty-belt RGB-D silhouette completion recovers missing/collapsed columns."""
    from dataclasses import replace

    from g1_scene_reconstructor.belt_plane import (
        BeltPlane,
        compute_belt_leveling_transform,
    )
    from g1_scene_reconstructor.fusion import fuse_sensors
    from g1_scene_reconstructor.geometry import transform_points
    from g1_scene_reconstructor.io import load_raw_capture
    from g1_scene_reconstructor.item_segmentation import (
        _crop_and_rank_clusters,
        _filter_points_in_belt_xy,
    )
    from g1_scene_reconstructor.kinematics import compute_g1_link_transforms
    from g1_scene_reconstructor.silhouette_completion import (
        SilhouetteCompletionResult,
        complete_item_silhouette_from_rgbd,
    )
    from g1_scene_reconstructor.types import (
        ItemReconstructionConfig,
        SilhouetteRgbdContext,
    )
    from tests.fixtures import (
        SyntheticBeltSpec,
        create_synthetic_item_raw_capture,
        create_synthetic_raw_capture,
    )

    belt_rot = Rotation.from_euler("z", 78.0, degrees=True).as_matrix()
    belt = SyntheticBeltSpec(
        center_world=np.array([0.65, 0.05, 0.82], dtype=np.float64),
        length=1.20,
        width=0.45,
        top_z=0.82,
        rotation=belt_rot,
    ).to_conveyor_belt_box()

    empty_dir, gt = create_synthetic_raw_capture(
        tmp_path / "empty_belt",
        pelvis_pitch_deg=2.0,
        pelvis_roll_deg=-1.5,
        belt_center_xy=(0.65, 0.05),
        belt_top_z=0.82,
        belt_length=1.20,
        belt_width=0.45,
        belt_yaw_deg=78.0,
        belt_tilt_pitch_deg=-5.0,
        belt_tilt_roll_deg=0.0,
    )
    empty_cap = load_raw_capture(empty_dir)

    cyl_size = (0.10, 0.10, 0.045)
    for mode in ("interior_dropout", "depth_collapse", "partial_depth_collapse"):
        item_dir, _ = create_synthetic_item_raw_capture(
            tmp_path / f"item_{mode}",
            item_name=f"sponge_{mode}",
            item_size_xyz=cyl_size,
            item_offset_belt_xy=(-0.12, -0.02),
            item_rgb=(245, 220, 40),
            item_shape="cylinder",
            item_depth_dropout_mode=mode,
            extra_belt_rgb_patch=True,
            pelvis_pitch_deg=2.0,
            pelvis_roll_deg=-1.5,
            belt_center_xy=(0.65, 0.05),
            belt_top_z=0.82,
            belt_length=1.20,
            belt_width=0.45,
            belt_yaw_deg=78.0,
            belt_tilt_pitch_deg=-5.0,
            belt_tilt_roll_deg=0.0,
        )
        item_cap = load_raw_capture(item_dir)

        cfg = ItemReconstructionConfig()
        link_tfs = compute_g1_link_transforms(item_cap.positions_by_name)
        fused = fuse_sensors(
            item_cap,
            link_tfs,
            self_filter_config=cfg.self_filter,
            fusion_config=cfg.fusion,
        )
        pts_world = transform_points(
            fused.fused_points_pelvis, gt.T_world_pelvis, dtype=np.float64
        )
        belt_xy_pts, belt_xy_cols = _filter_points_in_belt_xy(
            pts_world, fused.fused_colors, belt, cfg
        )

        # Tilted -5 deg plane in belt_top frame.
        tilt_rot = Rotation.from_euler("y", -5.0, degrees=True).as_matrix()
        plane = BeltPlane(
            normal=tilt_rot[:, 2],
            d=0.0,
            inlier_count=200,
            tilt_deg=5.0,
            is_fitted=True,
        )
        _, ranked, _ = _crop_and_rank_clusters(belt_xy_pts, belt_xy_cols, plane, cfg)
        cluster_bt, cluster_cols = ranked[0]
        leveling = compute_belt_leveling_transform(cluster_bt, plane)
        leveled_pts = leveling.to_leveled(cluster_bt)
        expected_xy = (np.array([-0.12, -0.02, 0.0], dtype=np.float64) @ tilt_rot.T)[:2]

        raw_span_x = float(np.ptp(leveled_pts[:, 0]))
        if mode == "partial_depth_collapse":
            # Partial depth collapse leaves points above belt_z_margin_m (< collapse).
            assert raw_span_x > 0.085
            collapsed_half = leveled_pts[leveled_pts[:, 0] > expected_xy[0] + 0.015]
            assert len(collapsed_half) > 10
            assert float(np.min(collapsed_half[:, 2])) > cfg.belt_z_margin_m
            assert float(np.max(collapsed_half[:, 2])) < (
                cfg.silhouette.collapse_ratio * cyl_size[2]
            )
        else:
            # Before completion, missing half shrinks X span well below 10 cm.
            assert raw_span_x < 0.07

        res = complete_item_silhouette_from_rgbd(
            SilhouetteRgbdContext(
                item_capture=item_cap,
                empty_belt_capture=empty_cap,
                T_world_pelvis=gt.T_world_pelvis,
                rgbd_icp_transform=fused.icp_transform if fused.icp_applied else None,
            ),
            conveyor_belt=belt,
            leveling=leveling,
            leveled_cluster_pts=leveled_pts,
            cluster_cols=cluster_cols,
            voxel_size_m=cfg.voxel_size_m,
            belt_xy_margin_m=cfg.belt_xy_margin_m,
            max_height_above_belt_m=cfg.max_height_above_belt_m,
            config=cfg.silhouette,
        )
        assert isinstance(res, SilhouetteCompletionResult)
        assert res.summary.used is True
        assert (
            res.summary.silhouette_pixel_count >= cfg.silhouette.min_silhouette_pixels
        )
        assert res.summary.completed_column_count > 100
        assert res.summary.target_height_m == pytest.approx(0.045, abs=0.005)

        comp_spans = np.ptp(res.completed_pts_leveled[:, :2], axis=0)
        assert comp_spans[0] == pytest.approx(0.10, abs=0.015)
        assert comp_spans[1] == pytest.approx(0.10, abs=0.015)
        comp_center = np.mean(res.completed_pts_leveled[:, :2], axis=0)
        assert np.linalg.norm(comp_center - expected_xy) < 0.015
        if mode == "partial_depth_collapse":
            lifted_half = res.completed_pts_leveled[
                res.completed_pts_leveled[:, 0] > expected_xy[0] + 0.015
            ]
            assert float(np.max(lifted_half[:, 2])) > 0.040

    # Also verify validation errors on bad/misaligned captures.
    no_frames_cap = replace(empty_cap, rgbd_frames=[])
    with pytest.raises(ValueError, match="rgbd_frames"):
        complete_item_silhouette_from_rgbd(
            SilhouetteRgbdContext(
                item_capture=item_cap,
                empty_belt_capture=no_frames_cap,
                T_world_pelvis=gt.T_world_pelvis,
            ),
            conveyor_belt=belt,
            leveling=leveling,
            leveled_cluster_pts=leveled_pts,
            cluster_cols=cluster_cols,
            voxel_size_m=cfg.voxel_size_m,
        )
    no_intr_cap = replace(item_cap, color_intrinsics=None)
    with pytest.raises(ValueError, match="color_intrinsics"):
        complete_item_silhouette_from_rgbd(
            SilhouetteRgbdContext(
                item_capture=no_intr_cap,
                empty_belt_capture=empty_cap,
                T_world_pelvis=gt.T_world_pelvis,
            ),
            conveyor_belt=belt,
            leveling=leveling,
            leveled_cluster_pts=leveled_pts,
            cluster_cols=cluster_cols,
            voxel_size_m=cfg.voxel_size_m,
        )
    bad_frame = replace(
        empty_cap.rgbd_frames[0],
        rgb=empty_cap.rgbd_frames[0].rgb[:100, :100],
    )
    mismatched_cap = replace(empty_cap, rgbd_frames=[bad_frame])
    with pytest.raises(ValueError, match="resolution"):
        complete_item_silhouette_from_rgbd(
            SilhouetteRgbdContext(
                item_capture=item_cap,
                empty_belt_capture=mismatched_cap,
                T_world_pelvis=gt.T_world_pelvis,
            ),
            conveyor_belt=belt,
            leveling=leveling,
            leveled_cluster_pts=leveled_pts,
            cluster_cols=cluster_cols,
            voxel_size_m=cfg.voxel_size_m,
        )

    assert empty_cap.color_intrinsics is not None
    shifted_intr = replace(
        empty_cap.color_intrinsics, fx=empty_cap.color_intrinsics.fx + 25.0
    )
    with pytest.raises(ValueError, match="color_intrinsics"):
        complete_item_silhouette_from_rgbd(
            SilhouetteRgbdContext(
                item_capture=item_cap,
                empty_belt_capture=replace(empty_cap, color_intrinsics=shifted_intr),
                T_world_pelvis=gt.T_world_pelvis,
            ),
            conveyor_belt=belt,
            leveling=leveling,
            leveled_cluster_pts=leveled_pts,
            cluster_cols=cluster_cols,
            voxel_size_m=cfg.voxel_size_m,
        )

    shifted_tf = np.array(empty_cap.rgbd_frames[0].T_pelvis_camera, copy=True)
    shifted_tf[0, 3] += 0.05
    shifted_pose_cap = replace(
        empty_cap,
        rgbd_frames=[replace(empty_cap.rgbd_frames[0], T_pelvis_camera=shifted_tf)],
    )
    with pytest.raises(ValueError, match="T_pelvis_camera"):
        complete_item_silhouette_from_rgbd(
            SilhouetteRgbdContext(
                item_capture=item_cap,
                empty_belt_capture=shifted_pose_cap,
                T_world_pelvis=gt.T_world_pelvis,
            ),
            conveyor_belt=belt,
            leveling=leveling,
            leveled_cluster_pts=leveled_pts,
            cluster_cols=cluster_cols,
            voxel_size_m=cfg.voxel_size_m,
        )

    rotated_tf = np.array(empty_cap.rgbd_frames[0].T_pelvis_camera, copy=True)
    rotated_tf[:3, :3] = (
        rotated_tf[:3, :3] @ Rotation.from_euler("z", 5.0, degrees=True).as_matrix()
    )
    rotated_pose_cap = replace(
        empty_cap,
        rgbd_frames=[replace(empty_cap.rgbd_frames[0], T_pelvis_camera=rotated_tf)],
    )
    with pytest.raises(ValueError, match="T_pelvis_camera"):
        complete_item_silhouette_from_rgbd(
            SilhouetteRgbdContext(
                item_capture=item_cap,
                empty_belt_capture=rotated_pose_cap,
                T_world_pelvis=gt.T_world_pelvis,
            ),
            conveyor_belt=belt,
            leveling=leveling,
            leveled_cluster_pts=leveled_pts,
            cluster_cols=cluster_cols,
            voxel_size_m=cfg.voxel_size_m,
        )

    jitter_tf = np.array(empty_cap.rgbd_frames[0].T_pelvis_camera, copy=True)
    jitter_tf[0, 3] += 0.005
    jitter_tf[:3, :3] = (
        jitter_tf[:3, :3] @ Rotation.from_euler("z", 0.5, degrees=True).as_matrix()
    )
    jitter_pose_cap = replace(
        empty_cap,
        rgbd_frames=[replace(empty_cap.rgbd_frames[0], T_pelvis_camera=jitter_tf)],
    )
    jitter_res = complete_item_silhouette_from_rgbd(
        SilhouetteRgbdContext(
            item_capture=item_cap,
            empty_belt_capture=jitter_pose_cap,
            T_world_pelvis=gt.T_world_pelvis,
            rgbd_icp_transform=fused.icp_transform if fused.icp_applied else None,
        ),
        conveyor_belt=belt,
        leveling=leveling,
        leveled_cluster_pts=leveled_pts,
        cluster_cols=cluster_cols,
        voxel_size_m=cfg.voxel_size_m,
        belt_xy_margin_m=cfg.belt_xy_margin_m,
        max_height_above_belt_m=cfg.max_height_above_belt_m,
        config=cfg.silhouette,
    )
    assert jitter_res.summary.used is True


def test_complete_item_silhouette_suppresses_cast_shadow_on_belt(tmp_path: Path):
    """Belt-level neutral cast shadows are excluded without dropping item pixels."""
    from g1_scene_reconstructor.belt_plane import (
        BeltPlane,
        compute_belt_leveling_transform,
    )
    from g1_scene_reconstructor.fusion import fuse_sensors
    from g1_scene_reconstructor.geometry import transform_points
    from g1_scene_reconstructor.io import load_raw_capture
    from g1_scene_reconstructor.item_segmentation import (
        _crop_and_rank_clusters,
        _filter_points_in_belt_xy,
    )
    from g1_scene_reconstructor.kinematics import compute_g1_link_transforms
    from g1_scene_reconstructor.silhouette_completion import (
        complete_item_silhouette_from_rgbd,
    )
    from g1_scene_reconstructor.types import (
        ItemReconstructionConfig,
        SilhouetteCompletionConfig,
        SilhouetteRgbdContext,
    )
    from tests.fixtures import (
        SyntheticBeltSpec,
        create_synthetic_item_raw_capture,
        create_synthetic_raw_capture,
    )

    belt_rot = Rotation.from_euler("z", 78.0, degrees=True).as_matrix()
    belt = SyntheticBeltSpec(
        center_world=np.array([0.65, 0.05, 0.82], dtype=np.float64),
        length=1.20,
        width=0.45,
        top_z=0.82,
        rotation=belt_rot,
    ).to_conveyor_belt_box()

    empty_dir, gt = create_synthetic_raw_capture(
        tmp_path / "empty_belt_grey",
        pelvis_pitch_deg=2.0,
        pelvis_roll_deg=-1.5,
        belt_center_xy=(0.65, 0.05),
        belt_top_z=0.82,
        belt_length=1.20,
        belt_width=0.45,
        belt_yaw_deg=78.0,
        belt_rgb=(105, 109, 109),
        dense_belt_rgbd=True,
    )
    empty_cap = load_raw_capture(empty_dir)

    item_rgb = (245, 220, 40)
    item_dir, _ = create_synthetic_item_raw_capture(
        tmp_path / "item_with_shadow",
        item_name="sponge_shadow",
        item_size_xyz=(0.10, 0.10, 0.045),
        item_offset_belt_xy=(-0.05, -0.01),
        item_rgb=item_rgb,
        item_shape="cylinder",
        item_depth_dropout_mode="interior_dropout",
        cast_shadow_offset_belt_xy=(-0.05, 0.045),
        cast_shadow_size_xy=(0.09, 0.08),
        cast_shadow_rgb=(55, 56, 51),
        pelvis_pitch_deg=2.0,
        pelvis_roll_deg=-1.5,
        belt_center_xy=(0.65, 0.05),
        belt_top_z=0.82,
        belt_length=1.20,
        belt_width=0.45,
        belt_yaw_deg=78.0,
        belt_rgb=(105, 109, 109),
        dense_belt_rgbd=True,
    )
    item_cap = load_raw_capture(item_dir)

    cfg = ItemReconstructionConfig()
    link_tfs = compute_g1_link_transforms(item_cap.positions_by_name)
    fused = fuse_sensors(
        item_cap,
        link_tfs,
        self_filter_config=cfg.self_filter,
        fusion_config=cfg.fusion,
    )
    pts_world = transform_points(
        fused.fused_points_pelvis, gt.T_world_pelvis, dtype=np.float64
    )
    belt_xy_pts, belt_xy_cols = _filter_points_in_belt_xy(
        pts_world, fused.fused_colors, belt, cfg
    )
    _, ranked, _ = _crop_and_rank_clusters(
        belt_xy_pts, belt_xy_cols, BeltPlane.global_flat(), cfg
    )
    cluster_bt, cluster_cols = ranked[0]
    leveling = compute_belt_leveling_transform(cluster_bt, BeltPlane.global_flat())
    leveled_pts = leveling.to_leveled(cluster_bt)
    rgbd_ctx = SilhouetteRgbdContext(
        item_capture=item_cap,
        empty_belt_capture=empty_cap,
        T_world_pelvis=gt.T_world_pelvis,
        rgbd_icp_transform=fused.icp_transform if fused.icp_applied else None,
    )

    unsuppressed = complete_item_silhouette_from_rgbd(
        rgbd_ctx,
        conveyor_belt=belt,
        leveling=leveling,
        leveled_cluster_pts=leveled_pts,
        cluster_cols=cluster_cols,
        voxel_size_m=cfg.voxel_size_m,
        belt_xy_margin_m=cfg.belt_xy_margin_m,
        max_height_above_belt_m=cfg.max_height_above_belt_m,
        config=SilhouetteCompletionConfig(suppress_cast_shadows=False),
    )
    assert float(np.ptp(unsuppressed.completed_pts_leveled[:, 1])) > 0.125

    res = complete_item_silhouette_from_rgbd(
        rgbd_ctx,
        conveyor_belt=belt,
        leveling=leveling,
        leveled_cluster_pts=leveled_pts,
        cluster_cols=cluster_cols,
        voxel_size_m=cfg.voxel_size_m,
        belt_xy_margin_m=cfg.belt_xy_margin_m,
        max_height_above_belt_m=cfg.max_height_above_belt_m,
        config=cfg.silhouette,
    )
    assert res.summary.used is True
    assert res.summary.completed_column_count > 100
    comp_spans = np.ptp(res.completed_pts_leveled[:, :2], axis=0)
    assert comp_spans[0] == pytest.approx(0.10, abs=0.015)
    assert comp_spans[1] == pytest.approx(0.10, abs=0.015)
    comp_center = np.mean(res.completed_pts_leveled[:, :2], axis=0)
    assert np.linalg.norm(comp_center - np.array([-0.05, -0.01])) < 0.015
    assert np.allclose(
        np.mean(res.completed_cols, axis=0),
        np.array(item_rgb, dtype=np.float64) / 255.0,
        atol=0.12,
    )


def test_complete_item_silhouette_preserves_dark_raised_and_depth_dropped_item(
    tmp_path: Path,
):
    """Shadow-colored dark objects still complete via depth_fg and dropout NaNs."""
    from g1_scene_reconstructor.belt_plane import (
        BeltPlane,
        compute_belt_leveling_transform,
    )
    from g1_scene_reconstructor.fusion import fuse_sensors
    from g1_scene_reconstructor.geometry import transform_points
    from g1_scene_reconstructor.io import load_raw_capture
    from g1_scene_reconstructor.item_segmentation import (
        _crop_and_rank_clusters,
        _filter_points_in_belt_xy,
    )
    from g1_scene_reconstructor.kinematics import compute_g1_link_transforms
    from g1_scene_reconstructor.silhouette_completion import (
        complete_item_silhouette_from_rgbd,
    )
    from g1_scene_reconstructor.types import (
        ItemReconstructionConfig,
        SilhouetteRgbdContext,
    )
    from tests.fixtures import (
        SyntheticBeltSpec,
        create_synthetic_item_raw_capture,
        create_synthetic_raw_capture,
    )

    belt_rot = Rotation.from_euler("z", 78.0, degrees=True).as_matrix()
    belt = SyntheticBeltSpec(
        center_world=np.array([0.65, 0.05, 0.82], dtype=np.float64),
        length=1.20,
        width=0.45,
        top_z=0.82,
        rotation=belt_rot,
    ).to_conveyor_belt_box()

    empty_dir, gt = create_synthetic_raw_capture(
        tmp_path / "empty_belt_grey",
        pelvis_pitch_deg=2.0,
        pelvis_roll_deg=-1.5,
        belt_center_xy=(0.65, 0.05),
        belt_top_z=0.82,
        belt_length=1.20,
        belt_width=0.45,
        belt_yaw_deg=78.0,
        belt_rgb=(105, 109, 109),
        dense_belt_rgbd=True,
    )
    empty_cap = load_raw_capture(empty_dir)

    item_dir, _ = create_synthetic_item_raw_capture(
        tmp_path / "dark_raised_item",
        item_name="dark_puck",
        item_size_xyz=(0.10, 0.10, 0.045),
        item_offset_belt_xy=(-0.05, -0.01),
        item_rgb=(55, 56, 51),
        item_shape="cylinder",
        item_depth_dropout_mode="interior_dropout",
        pelvis_pitch_deg=2.0,
        pelvis_roll_deg=-1.5,
        belt_center_xy=(0.65, 0.05),
        belt_top_z=0.82,
        belt_length=1.20,
        belt_width=0.45,
        belt_yaw_deg=78.0,
        belt_rgb=(105, 109, 109),
        dense_belt_rgbd=True,
    )
    item_cap = load_raw_capture(item_dir)

    cfg = ItemReconstructionConfig()
    link_tfs = compute_g1_link_transforms(item_cap.positions_by_name)
    fused = fuse_sensors(
        item_cap,
        link_tfs,
        self_filter_config=cfg.self_filter,
        fusion_config=cfg.fusion,
    )
    pts_world = transform_points(
        fused.fused_points_pelvis, gt.T_world_pelvis, dtype=np.float64
    )
    belt_xy_pts, belt_xy_cols = _filter_points_in_belt_xy(
        pts_world, fused.fused_colors, belt, cfg
    )
    _, ranked, _ = _crop_and_rank_clusters(
        belt_xy_pts, belt_xy_cols, BeltPlane.global_flat(), cfg
    )
    cluster_bt, cluster_cols = ranked[0]
    leveling = compute_belt_leveling_transform(cluster_bt, BeltPlane.global_flat())
    leveled_pts = leveling.to_leveled(cluster_bt)

    res = complete_item_silhouette_from_rgbd(
        SilhouetteRgbdContext(
            item_capture=item_cap,
            empty_belt_capture=empty_cap,
            T_world_pelvis=gt.T_world_pelvis,
            rgbd_icp_transform=fused.icp_transform if fused.icp_applied else None,
        ),
        conveyor_belt=belt,
        leveling=leveling,
        leveled_cluster_pts=leveled_pts,
        cluster_cols=cluster_cols,
        voxel_size_m=cfg.voxel_size_m,
        belt_xy_margin_m=cfg.belt_xy_margin_m,
        max_height_above_belt_m=cfg.max_height_above_belt_m,
        config=cfg.silhouette,
    )
    assert res.summary.used is True
    assert res.summary.completed_column_count > 100
    comp_spans = np.ptp(res.completed_pts_leveled[:, :2], axis=0)
    assert comp_spans[0] == pytest.approx(0.10, abs=0.015)
    assert comp_spans[1] == pytest.approx(0.10, abs=0.015)
    comp_center = np.mean(res.completed_pts_leveled[:, :2], axis=0)
    assert np.linalg.norm(comp_center - np.array([-0.05, -0.01])) < 0.015


def test_primitive_fit_unbiased_height_and_color_with_vertical_column_stacks():
    """Tall stacked completion columns must not bias primitive height or RGB."""
    from g1_scene_reconstructor.primitive_fit import fit_item_primitive
    from g1_scene_reconstructor.types import PrimitiveFitConfig

    # 1. Tall two-tone cylinder (h = 0.16 m): left half single top layer (red),
    # right half densely stacked with 64 vertical points per column (green).
    r_gt = 0.050
    h_gt = 0.160
    xs = np.linspace(-r_gt, r_gt, 29)
    ys = np.linspace(-r_gt, r_gt, 29)
    gx, gy = np.meshgrid(xs, ys)
    disk_xy = np.column_stack([gx.ravel(), gy.ravel()])
    disk_xy = disk_xy[np.hypot(disk_xy[:, 0], disk_xy[:, 1]) <= r_gt]

    left_xy = disk_xy[disk_xy[:, 0] <= 0.0]
    right_xy = disk_xy[disk_xy[:, 0] > 0.0]
    left_pts = np.column_stack([left_xy, np.full(len(left_xy), h_gt)])
    left_cols = np.tile(np.array([0.90, 0.10, 0.10]), (len(left_pts), 1))

    z_stack = np.linspace(0.0025, h_gt, 64)
    right_pts = np.column_stack(
        [np.repeat(right_xy, len(z_stack), axis=0), np.tile(z_stack, len(right_xy))]
    )
    right_cols = np.tile(np.array([0.10, 0.90, 0.10]), (len(right_pts), 1))

    cyl_pts = np.vstack([left_pts, right_pts])
    cyl_cols = np.vstack([left_cols, right_cols])
    fitted_cyl = fit_item_primitive(
        cyl_pts, cyl_cols, PrimitiveFitConfig(shape="cylinder")
    )
    assert fitted_cyl.summary.height_m == pytest.approx(h_gt, abs=0.002)
    mean_cyl_rgb = np.mean(np.asarray(fitted_cyl.visual_mesh.vertex_colors), axis=0)
    assert np.allclose(mean_cyl_rgb, [0.50, 0.50, 0.10], atol=0.05)

    # 2. Tall two-tone oriented box (0.14 x 0.08 x 0.15 m).
    box_h = 0.150
    bx = np.linspace(-0.07, 0.07, 29)
    by = np.linspace(-0.04, 0.04, 17)
    gbx, gby = np.meshgrid(bx, by)
    box_xy = np.column_stack([gbx.ravel(), gby.ravel()])
    b_left = box_xy[box_xy[:, 0] <= 0.0]
    b_right = box_xy[box_xy[:, 0] > 0.0]
    b_left_pts = np.column_stack([b_left, np.full(len(b_left), box_h)])
    b_left_cols = np.tile(np.array([0.90, 0.10, 0.10]), (len(b_left_pts), 1))

    bz_stack = np.linspace(0.0025, box_h, 60)
    b_right_pts = np.column_stack(
        [np.repeat(b_right, len(bz_stack), axis=0), np.tile(bz_stack, len(b_right))]
    )
    b_right_cols = np.tile(np.array([0.10, 0.90, 0.10]), (len(b_right_pts), 1))

    fitted_box = fit_item_primitive(
        np.vstack([b_left_pts, b_right_pts]),
        np.vstack([b_left_cols, b_right_cols]),
        PrimitiveFitConfig(shape="box"),
    )
    assert fitted_box.summary.height_m == pytest.approx(box_h, abs=0.002)
    mean_box_rgb = np.mean(np.asarray(fitted_box.visual_mesh.vertex_colors), axis=0)
    assert np.allclose(mean_box_rgb, [0.50, 0.50, 0.10], atol=0.05)


def test_reconstruct_item_cli_completion_primitives_composition_and_exports(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    """CLI completion, primitive fitting, composition, and MuJoCo/MoveIt exports."""
    import mujoco
    import trimesh
    import yaml

    from g1_scene_reconstructor import (
        PrimitiveFitConfig,
        SilhouetteCompletionConfig,
        reconstruct_item,
    )
    from g1_scene_reconstructor.cli import export_scene_main, reconstruct_item_main
    from g1_scene_reconstructor.io import load_scene_meta
    from g1_scene_reconstructor.mujoco_runner import MujocoSceneRunner
    from g1_scene_reconstructor.pipeline import reconstruct_scene
    from g1_scene_reconstructor.types import ReconstructionConfig
    from tests.fixtures import (
        create_synthetic_item_raw_capture,
        create_synthetic_raw_capture,
    )

    # 1. Build static scene + empty-belt reference capture.
    empty_dir, _ = create_synthetic_raw_capture(
        tmp_path / "raw_empty",
        pelvis_pitch_deg=2.0,
        pelvis_roll_deg=-1.5,
        belt_center_xy=(0.65, 0.05),
        belt_top_z=0.82,
        belt_length=1.20,
        belt_width=0.45,
        belt_yaw_deg=78.0,
        include_self_returns=True,
        include_obstacles=True,
        volumetric_obstacles=True,
    )
    scene_dir = tmp_path / "scene_e2e"
    reconstruct_scene(
        empty_dir,
        scene_dir,
        ReconstructionConfig(),
        scene_name="e2e_cell",
    )

    # 2. Circular sponge (10 cm diameter, 4.5 cm tall) with interior depth dropout.
    cyl_size = (0.10, 0.10, 0.045)
    cyl_cap, cyl_gt = create_synthetic_item_raw_capture(
        tmp_path / "raw_cyl_dropout",
        item_name="sponge_cyl",
        item_size_xyz=cyl_size,
        item_offset_belt_xy=(-0.05, -0.01),
        item_rgb=(245, 220, 40),
        item_shape="cylinder",
        item_depth_dropout_mode="interior_dropout",
        extra_belt_rgb_patch=True,
        pelvis_pitch_deg=2.0,
        pelvis_roll_deg=-1.5,
        belt_center_xy=(0.65, 0.05),
        belt_top_z=0.82,
        belt_length=1.20,
        belt_width=0.45,
        belt_yaw_deg=78.0,
    )

    # Baseline (default freeform without empty-belt capture) is backward compatible
    # and loses the missing chunk.
    baseline_res = reconstruct_item(cyl_cap, scene_dir, item_name="cyl_baseline")
    assert baseline_res.silhouette_completion.used is False
    assert baseline_res.primitive_fit.shape == "freeform"
    assert min(baseline_res.entry.size_xyz[:2]) < 0.085

    # CLI with --empty-belt-capture recovers full circular footprint in freeform mode.
    capsys.readouterr()
    rc = reconstruct_item_main(
        [
            "--capture",
            str(cyl_cap),
            "--scene",
            str(scene_dir),
            "--item-name",
            "cyl_completed_freeform",
            "--empty-belt-capture",
            str(empty_dir),
        ]
    )
    assert rc == 0
    freeform_out = capsys.readouterr().out
    assert "silhouette_completion: used=True" in freeform_out
    assert "primitive_fit: shape=freeform" in freeform_out

    # CLI composition: --empty-belt-capture + --shape-fit cylinder.
    rc = reconstruct_item_main(
        [
            "--capture",
            str(cyl_cap),
            "--scene",
            str(scene_dir),
            "--item-name",
            "cyl_completed_fit",
            "--empty-belt-capture",
            str(empty_dir),
            "--shape-fit",
            "cylinder",
        ]
    )
    assert rc == 0
    cyl_fit_out = capsys.readouterr().out
    assert "silhouette_completion: used=True" in cyl_fit_out
    assert "primitive_fit: shape=cylinder" in cyl_fit_out

    # 3. Oriented box rotated 32 deg on belt, fitted with --shape-fit box.
    box_size = (0.16, 0.08, 0.06)
    box_cap, box_gt = create_synthetic_item_raw_capture(
        tmp_path / "raw_rot_box",
        item_name="rot_box",
        item_size_xyz=box_size,
        item_offset_belt_xy=(0.08, 0.02),
        item_rgb=(45, 165, 220),
        item_shape="box",
        item_yaw_deg=32.0,
        pelvis_pitch_deg=2.0,
        pelvis_roll_deg=-1.5,
        belt_center_xy=(0.65, 0.05),
        belt_top_z=0.82,
        belt_length=1.20,
        belt_width=0.45,
        belt_yaw_deg=78.0,
    )
    rc = reconstruct_item_main(
        [
            "--capture",
            str(box_cap),
            "--scene",
            str(scene_dir),
            "--shape-fit",
            "box",
        ]
    )
    assert rc == 0

    meta = load_scene_meta(scene_dir / "scene_meta.yaml")

    # Verify completed freeform cylinder.
    e_free = meta.items["cyl_completed_freeform"]
    assert np.allclose(e_free.size_xyz, cyl_size, atol=0.015)
    tm_free = trimesh.load(str(scene_dir / e_free.visual_mesh), force="mesh")
    assert isinstance(tm_free, trimesh.Trimesh) and tm_free.is_watertight

    # Verify composed completed + cylinder fit.
    e_cyl = meta.items["cyl_completed_fit"]
    assert np.allclose(e_cyl.size_xyz, cyl_size, atol=0.015)
    assert len(e_cyl.collision_meshes_stl) == 1
    tm_cyl = trimesh.load(str(scene_dir / e_cyl.visual_mesh), force="mesh")
    assert isinstance(tm_cyl, trimesh.Trimesh) and tm_cyl.is_watertight
    expected_cyl_rgb = np.array(cyl_gt.item_rgb, dtype=np.float64) / 255.0
    assert np.allclose(e_cyl.color_rgba[:3], expected_cyl_rgb, atol=0.10)
    cyl_pos = np.asarray(e_cyl.resting_pose.position, dtype=np.float64)
    assert np.linalg.norm(cyl_pos[:2] - cyl_gt.item_center_world[:2]) < 0.015
    assert (
        abs(
            float(cyl_pos[2])
            - 0.5 * float(e_cyl.size_xyz[2])
            - meta.conveyor_belt.top_z_world
        )
        < 0.002
    )

    # Verify rotated box pose, extents, yaw, and minimal hull.
    e_box = meta.items["rot_box"]
    assert np.allclose(e_box.size_xyz, box_size, atol=0.012)
    assert len(e_box.collision_meshes_stl) == 1
    box_hull = trimesh.load(
        str(scene_dir / e_box.collision_meshes_stl[0]), force="mesh"
    )
    assert (
        isinstance(box_hull, trimesh.Trimesh)
        and box_hull.is_watertight
        and box_hull.is_convex
    )
    assert len(box_hull.faces) == 12
    box_pos = np.asarray(e_box.resting_pose.position, dtype=np.float64)
    assert np.linalg.norm(box_pos[:2] - box_gt.item_center_world[:2]) < 0.015
    assert (
        abs(
            float(box_pos[2])
            - 0.5 * float(e_box.size_xyz[2])
            - meta.conveyor_belt.top_z_world
        )
        < 0.002
    )
    box_rot_est = Rotation.from_quat(e_box.resting_pose.orientation_xyzw).as_matrix()
    # Account for 180-deg symmetry of box major axis around Z.
    rel_rot = box_rot_est.T @ box_gt.item_rotation_world
    rel_z_err = min(
        Rotation.from_matrix(rel_rot).magnitude(),
        Rotation.from_matrix(
            rel_rot @ Rotation.from_euler("z", 180.0, degrees=True).as_matrix()
        ).magnitude(),
    )
    assert np.rad2deg(rel_z_err) < 3.0

    # 4. CLI argument validation & invalid paths.
    with pytest.raises(SystemExit) as exc_info:
        reconstruct_item_main(
            [
                "--capture",
                str(cyl_cap),
                "--scene",
                str(scene_dir),
                "--shape-fit",
                "sphere",
            ]
        )
    assert exc_info.value.code == 2

    with pytest.raises(FileNotFoundError):
        reconstruct_item_main(
            [
                "--capture",
                str(cyl_cap),
                "--scene",
                str(scene_dir),
                "--empty-belt-capture",
                str(tmp_path / "does_not_exist"),
            ]
        )

    # Also verify Python API config defaults & passing configs directly.
    assert PrimitiveFitConfig().shape == "freeform"
    assert SilhouetteCompletionConfig().max_frames >= 1

    # 5. Downstream MuJoCo and MoveIt 2 exports work without schema regressions.
    assert (
        export_scene_main(
            [
                "--scene",
                str(scene_dir),
                "--target",
                "all",
                "--items",
                "cyl_completed_fit",
                "rot_box",
            ]
        )
        == 0
    )
    with open(scene_dir / "moveit" / "scene.yaml", "r", encoding="utf-8") as handle:
        moveit_yaml = yaml.safe_load(handle)
    assert moveit_yaml["schema_version"] == 1
    exported_ids = {item["id"] for item in moveit_yaml["items"]}
    assert exported_ids == {"cyl_completed_fit", "rot_box"}

    with MujocoSceneRunner(scene_dir) as runner:
        model = runner.model
        data = runner.data
        cyl_bid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "item_cyl_completed_fit"
        )
        box_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "item_rot_box")
        assert cyl_bid >= 0 and box_bid >= 0
        cyl_z0 = float(data.xpos[cyl_bid][2])
        box_z0 = float(data.xpos[box_bid][2])

        runner.step_duration(0.5)
        assert np.all(np.isfinite(data.qpos))
        assert abs(float(data.xpos[cyl_bid][2]) - cyl_z0) < 0.005
        assert abs(float(data.xpos[box_bid][2]) - box_z0) < 0.005


def test_reconstruct_item_with_cast_shadow_preserves_freeform_and_cylinder_geometry(
    tmp_path: Path,
):
    """reconstruct_item suppresses cast shadows in freeform and cylinder modes."""
    from g1_scene_reconstructor import (
        ItemReconstructionConfig,
        PrimitiveFitConfig,
        reconstruct_item,
    )
    from g1_scene_reconstructor.pipeline import reconstruct_scene
    from g1_scene_reconstructor.types import ReconstructionConfig
    from tests.fixtures import (
        create_synthetic_item_raw_capture,
        create_synthetic_raw_capture,
    )

    empty_dir, _ = create_synthetic_raw_capture(
        tmp_path / "empty_belt_grey",
        pelvis_pitch_deg=2.0,
        pelvis_roll_deg=-1.5,
        belt_center_xy=(0.65, 0.05),
        belt_top_z=0.82,
        belt_length=1.20,
        belt_width=0.45,
        belt_yaw_deg=78.0,
        belt_rgb=(105, 109, 109),
        dense_belt_rgbd=True,
        include_self_returns=True,
        include_obstacles=True,
        volumetric_obstacles=True,
    )
    scene_dir = tmp_path / "scene_shadow"
    reconstruct_scene(
        empty_dir,
        scene_dir,
        ReconstructionConfig(),
        scene_name="shadow_cell",
    )

    item_rgb = (245, 220, 40)
    cyl_size = (0.10, 0.10, 0.045)
    item_dir, item_gt = create_synthetic_item_raw_capture(
        tmp_path / "item_with_shadow",
        item_name="sponge_shadow",
        item_size_xyz=cyl_size,
        item_offset_belt_xy=(-0.05, -0.01),
        item_rgb=item_rgb,
        item_shape="cylinder",
        item_depth_dropout_mode="interior_dropout",
        cast_shadow_offset_belt_xy=(-0.05, 0.045),
        cast_shadow_size_xy=(0.09, 0.08),
        cast_shadow_rgb=(55, 56, 51),
        pelvis_pitch_deg=2.0,
        pelvis_roll_deg=-1.5,
        belt_center_xy=(0.65, 0.05),
        belt_top_z=0.82,
        belt_length=1.20,
        belt_width=0.45,
        belt_yaw_deg=78.0,
        belt_rgb=(105, 109, 109),
        dense_belt_rgbd=True,
    )
    expected_rgb = np.array(item_rgb, dtype=np.float64) / 255.0

    free_res = reconstruct_item(
        item_dir,
        scene_dir,
        item_name="sponge_shadow_freeform",
        config=ItemReconstructionConfig(
            primitive_fit=PrimitiveFitConfig(shape="freeform")
        ),
        empty_belt_capture_dir=empty_dir,
    )
    assert free_res.silhouette_completion.used is True
    assert np.allclose(free_res.entry.size_xyz, cyl_size, atol=0.015)
    assert np.allclose(free_res.entry.color_rgba[:3], expected_rgb, atol=0.12)

    cyl_res = reconstruct_item(
        item_dir,
        scene_dir,
        item_name="sponge_shadow_cyl",
        config=ItemReconstructionConfig(
            primitive_fit=PrimitiveFitConfig(shape="cylinder")
        ),
        empty_belt_capture_dir=empty_dir,
    )
    assert cyl_res.silhouette_completion.used is True
    assert cyl_res.primitive_fit.shape == "cylinder"
    assert np.allclose(cyl_res.entry.size_xyz[:2], cyl_size[:2], atol=0.012)
    assert (
        np.linalg.norm(
            np.asarray(cyl_res.entry.resting_pose.position[:2], dtype=np.float64)
            - item_gt.item_center_world[:2]
        )
        < 0.012
    )
    assert np.allclose(cyl_res.entry.color_rgba[:3], expected_rgb, atol=0.12)

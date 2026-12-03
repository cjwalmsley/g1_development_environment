"""Stateless end-to-end scene reconstruction pipeline."""

from pathlib import Path
from typing import Optional

import numpy as np

from g1_scene_reconstructor.conveyor_fit import fit_conveyor_belt
from g1_scene_reconstructor.floor_grounding import fit_floor_and_ground_pelvis
from g1_scene_reconstructor.fusion import fuse_sensors
from g1_scene_reconstructor.geometry import transform_points
from g1_scene_reconstructor.io import (
    load_raw_capture,
    save_point_cloud_ply,
    save_scene_meta,
)
from g1_scene_reconstructor.kinematics import compute_g1_link_transforms
from g1_scene_reconstructor.obstacle_mesh import reconstruct_static_obstacles
from g1_scene_reconstructor.types import (
    ObstacleCloud,
    ReconstructionConfig,
    ReconstructionResult,
    SceneMeta,
    StaticObstacleMeshResult,
)

SCENE_META_SCHEMA_VERSION = 1


def reconstruct_scene(
    capture_dir: Path | str,
    output_dir: Path | str,
    config: Optional[ReconstructionConfig] = None,
    scene_name: Optional[str] = None,
) -> ReconstructionResult:
    """Reconstruct grounded world cloud, fitted floor, and conveyor box."""
    cfg = config or ReconstructionConfig()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    capture = load_raw_capture(capture_dir)
    resolved_scene_name = (
        scene_name or capture.scene_name or out_dir.name or "captured_scene"
    )

    link_transforms = compute_g1_link_transforms(
        capture.positions_by_name, urdf_path=cfg.self_filter.urdf_path
    )
    fused = fuse_sensors(
        capture,
        link_transforms,
        self_filter_config=cfg.self_filter,
        fusion_config=cfg.fusion,
    )
    floor_model = fit_floor_and_ground_pelvis(
        fused.lidar_points_pelvis,
        capture,
        link_transforms,
        config=cfg.floor,
    )

    t_wp = floor_model.T_world_pelvis
    fused_pts_world = transform_points(
        fused.fused_points_pelvis, t_wp, dtype=np.float32
    )

    belt_box = fit_conveyor_belt(
        fused_pts_world, roi=cfg.workspace_roi, config=cfg.conveyor
    )

    fused_cloud_path = save_point_cloud_ply(
        fused_pts_world, fused.fused_colors, out_dir / "fused_world.ply"
    )
    floor_dict = floor_model.to_dict()
    raw_floor_z = floor_dict.get("z_height", 0.0)
    floor_z = float(raw_floor_z) if isinstance(raw_floor_z, (int, float)) else 0.0

    if cfg.obstacles.enabled:
        obstacle_meshes = reconstruct_static_obstacles(
            fused_pts_world,
            fused.fused_colors,
            belt_box,
            out_dir,
            floor_z=floor_z,
            config=cfg.obstacles,
        )
    else:
        obstacle_meshes = StaticObstacleMeshResult(
            obstacle_cloud=ObstacleCloud(
                points_world=np.empty((0, 3), dtype=np.float32),
                colors=np.empty((0, 3), dtype=np.float64),
                removed_floor_count=0,
                removed_belt_count=0,
                removed_out_of_range_count=0,
            ),
            visual_mesh_path=None,
            collision_obj_paths=[],
            collision_stl_paths=[],
            cluster_count=0,
            raw_visual_triangle_count=0,
            visual_triangle_count=0,
            collision_hull_count=0,
        )

    vis_rel: Optional[str] = (
        obstacle_meshes.visual_mesh_path.relative_to(out_dir).as_posix()
        if obstacle_meshes.visual_mesh_path is not None
        else None
    )
    col_obj_rels = [
        path.relative_to(out_dir).as_posix()
        for path in obstacle_meshes.collision_obj_paths
    ]
    col_stl_rels = [
        path.relative_to(out_dir).as_posix()
        for path in obstacle_meshes.collision_stl_paths
    ]

    scene_meta = SceneMeta(
        schema_version=SCENE_META_SCHEMA_VERSION,
        scene_name=resolved_scene_name,
        T_world_pelvis=t_wp,
        floor=floor_dict,
        workspace_roi=cfg.workspace_roi,
        conveyor_belt=belt_box,
        standing_joints=dict(capture.positions_by_name),
        camera_intrinsics=capture.color_intrinsics,
        artifacts={
            "fused_cloud": fused_cloud_path.name,
            "static_obstacles_visual_mesh": vis_rel,
            "static_obstacles_collision_meshes_obj": col_obj_rels,
            "static_obstacles_collision_meshes_stl": col_stl_rels,
        },
        items={},
        diagnostics={
            "removed_lidar_self_count": fused.removed_lidar_self_count,
            "removed_rgbd_self_count": fused.removed_rgbd_self_count,
            "icp_applied": fused.icp_applied,
            "icp_fitness": fused.icp_fitness,
            "icp_inlier_rmse": fused.icp_inlier_rmse,
            "icp_clamped": fused.icp_clamped,
            "lidar_point_count": int(len(fused.lidar_points_pelvis)),
            "rgbd_point_count": int(len(fused.rgbd_points_pelvis)),
            "fused_point_count": int(len(fused_pts_world)),
            "removed_floor_point_count": (
                obstacle_meshes.obstacle_cloud.removed_floor_count
            ),
            "removed_belt_point_count": (
                obstacle_meshes.obstacle_cloud.removed_belt_count
            ),
            "removed_out_of_range_point_count": (
                obstacle_meshes.obstacle_cloud.removed_out_of_range_count
            ),
            "obstacle_point_count": int(
                len(obstacle_meshes.obstacle_cloud.points_world)
            ),
            "obstacle_cluster_count": obstacle_meshes.cluster_count,
            "obstacle_visual_raw_triangle_count": (
                obstacle_meshes.raw_visual_triangle_count
            ),
            "obstacle_visual_triangle_count": obstacle_meshes.visual_triangle_count,
            "obstacle_collision_hull_count": obstacle_meshes.collision_hull_count,
        },
    )
    scene_meta_path = save_scene_meta(scene_meta, out_dir / "scene_meta.yaml")

    return ReconstructionResult(
        scene_dir=out_dir,
        scene_meta_path=scene_meta_path,
        fused_cloud_path=fused_cloud_path,
        scene_meta=scene_meta,
        fused_cloud=fused,
        floor_model=floor_model,
        fused_points_world=fused_pts_world,
        fused_colors=fused.fused_colors,
        obstacle_meshes=obstacle_meshes,
    )

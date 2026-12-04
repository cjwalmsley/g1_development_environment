"""Offline host scene reconstruction modules for the Unitree G1 workstation."""

from g1_scene_reconstructor.conveyor_fit import fit_conveyor_belt
from g1_scene_reconstructor.floor_grounding import fit_floor_and_ground_pelvis
from g1_scene_reconstructor.fusion import (
    backproject_rgbd_frame,
    fuse_sensors,
    run_bounded_point_to_plane_icp,
    transfer_rgb_to_lidar,
)
from g1_scene_reconstructor.io import (
    cleanup_obstacle_mesh_outputs,
    load_raw_capture,
    load_scene_meta,
    resolve_obstacle_asset_paths,
    save_obstacle_collision_hulls,
    save_obstacle_visual_obj,
    save_point_cloud_ply,
    save_scene_meta,
)
from g1_scene_reconstructor.kinematics import (
    compute_ankle_sole_points_pelvis,
    compute_g1_link_transforms,
)
from g1_scene_reconstructor.moveit_export import export_moveit_scene
from g1_scene_reconstructor.mujoco_export import export_mujoco_scene
from g1_scene_reconstructor.mujoco_robot import (
    D435_CAMERA_NAME,
    LOWER_BODY_LEG_JOINTS,
    derive_upper_body_g1_xml,
    find_default_g1_mjcf,
)
from g1_scene_reconstructor.mujoco_runner import (
    BeltDriveState,
    MujocoSceneRunner,
    RgbdRenderFrame,
    run_mujoco_scene,
)
from g1_scene_reconstructor.obstacle_mesh import (
    ObstacleSurfaceMeshes,
    decompose_mesh_coacd,
    reconstruct_obstacle_surface_meshes,
    reconstruct_static_obstacles,
    subtract_fitted_primitives,
)
from g1_scene_reconstructor.pipeline import reconstruct_scene
from g1_scene_reconstructor.preview import (
    PreviewGeometries,
    build_preview_geometries,
    preview_scene,
)
from g1_scene_reconstructor.self_filter import (
    build_g1_exclusion_volumes,
    compute_self_exclusion_mask,
    filter_g1_self_returns,
)
from g1_scene_reconstructor.types import (
    CameraIntrinsics,
    ConveyorBeltBox,
    ConveyorFitConfig,
    FloorConfig,
    FloorModel,
    FusedCloud,
    FusionConfig,
    IcpResult,
    MoveItExportConfig,
    MoveItExportResult,
    MujocoExportConfig,
    MujocoExportResult,
    ObstacleCloud,
    ObstacleMeshConfig,
    RawCapture,
    ReconstructionConfig,
    ReconstructionResult,
    RgbdFrame,
    RoiBounds,
    SceneMeta,
    SelfFilterConfig,
    StaticObstacleMeshResult,
)

__version__ = "0.1.0"

__all__ = [
    "BeltDriveState",
    "CameraIntrinsics",
    "ConveyorBeltBox",
    "ConveyorFitConfig",
    "D435_CAMERA_NAME",
    "FloorConfig",
    "FloorModel",
    "FusedCloud",
    "FusionConfig",
    "IcpResult",
    "LOWER_BODY_LEG_JOINTS",
    "MoveItExportConfig",
    "MoveItExportResult",
    "MujocoExportConfig",
    "MujocoExportResult",
    "MujocoSceneRunner",
    "ObstacleCloud",
    "ObstacleMeshConfig",
    "ObstacleSurfaceMeshes",
    "PreviewGeometries",
    "RawCapture",
    "ReconstructionConfig",
    "ReconstructionResult",
    "RgbdFrame",
    "RgbdRenderFrame",
    "RoiBounds",
    "SceneMeta",
    "SelfFilterConfig",
    "StaticObstacleMeshResult",
    "__version__",
    "backproject_rgbd_frame",
    "build_g1_exclusion_volumes",
    "build_preview_geometries",
    "cleanup_obstacle_mesh_outputs",
    "compute_ankle_sole_points_pelvis",
    "compute_g1_link_transforms",
    "compute_self_exclusion_mask",
    "decompose_mesh_coacd",
    "derive_upper_body_g1_xml",
    "export_moveit_scene",
    "export_mujoco_scene",
    "filter_g1_self_returns",
    "find_default_g1_mjcf",
    "fit_conveyor_belt",
    "fit_floor_and_ground_pelvis",
    "fuse_sensors",
    "load_raw_capture",
    "load_scene_meta",
    "preview_scene",
    "reconstruct_obstacle_surface_meshes",
    "reconstruct_scene",
    "reconstruct_static_obstacles",
    "resolve_obstacle_asset_paths",
    "run_bounded_point_to_plane_icp",
    "run_mujoco_scene",
    "save_obstacle_collision_hulls",
    "save_obstacle_visual_obj",
    "save_point_cloud_ply",
    "save_scene_meta",
    "subtract_fitted_primitives",
    "transfer_rgb_to_lidar",
]

"""Shared dataclasses and configuration contracts for host scene reconstruction."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np


@dataclass
class CameraIntrinsics:
    """Pinhole camera intrinsics matching metadata.yaml."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    frame_id: str = "d435_color_optical_frame"
    distortion_model: str = "plumb_bob"
    D: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0])

    def to_dict(self) -> Dict[str, object]:
        """Serialize intrinsics to a plain YAML-friendly dict."""
        return {
            "width": int(self.width),
            "height": int(self.height),
            "fx": float(self.fx),
            "fy": float(self.fy),
            "cx": float(self.cx),
            "cy": float(self.cy),
            "K": [
                float(self.fx),
                0.0,
                float(self.cx),
                0.0,
                float(self.fy),
                float(self.cy),
                0.0,
                0.0,
                1.0,
            ],
            "D": [float(v) for v in self.D],
            "distortion_model": str(self.distortion_model),
            "frame_id": str(self.frame_id),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CameraIntrinsics":
        """Construct CameraIntrinsics from a parsed YAML dictionary."""
        raw_d = data.get("D", [0.0, 0.0, 0.0, 0.0, 0.0])
        d_list = [float(v) for v in raw_d] if isinstance(raw_d, list) else []
        return cls(
            width=int(data["width"]),
            height=int(data["height"]),
            fx=float(data["fx"]),
            fy=float(data["fy"]),
            cx=float(data["cx"]),
            cy=float(data["cy"]),
            frame_id=str(data.get("frame_id", "d435_color_optical_frame")),
            distortion_model=str(data.get("distortion_model", "plumb_bob")),
            D=d_list,
        )


@dataclass
class RgbdFrame:
    """Single synchronized RGB-D frame resolved into pelvis."""

    rgb: np.ndarray
    depth_m: np.ndarray
    T_pelvis_camera: np.ndarray
    color_stamp_ns: int = 0
    depth_stamp_ns: int = 0


@dataclass
class RawCapture:
    """ROS-free raw_capture bundle loaded from disk."""

    capture_dir: Path
    schema_version: int
    mode: str
    root_frame: str
    scene_name: Optional[str]
    item_name: Optional[str]
    lidar_points_pelvis: np.ndarray
    rgbd_frames: List[RgbdFrame]
    color_intrinsics: Optional[CameraIntrinsics]
    kinematic_transforms: Dict[str, np.ndarray]
    positions_by_name: Dict[str, float]
    gravity_direction_pelvis: Optional[np.ndarray]
    metadata: Dict[str, object]


@dataclass
class RoiBounds:
    """Axis-aligned workspace ROI in world frame (meters)."""

    x_min: float = 0.25
    x_max: float = 2.00
    y_min: float = -1.10
    y_max: float = 1.10
    z_min: float = 0.45
    z_max: float = 1.25

    def to_dict(self) -> Dict[str, float]:
        """Serialize ROI bounds to a YAML-friendly dict."""
        return {
            "x_min": float(self.x_min),
            "x_max": float(self.x_max),
            "y_min": float(self.y_min),
            "y_max": float(self.y_max),
            "z_min": float(self.z_min),
            "z_max": float(self.z_max),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RoiBounds":
        """Construct RoiBounds from a parsed YAML dictionary."""
        return cls(
            x_min=float(data["x_min"]),
            x_max=float(data["x_max"]),
            y_min=float(data["y_min"]),
            y_max=float(data["y_max"]),
            z_min=float(data["z_min"]),
            z_max=float(data["z_max"]),
        )


@dataclass
class SelfFilterConfig:
    """Parameters for filtering G1 body self-returns."""

    enabled: bool = True
    padding_m: float = 0.03
    urdf_path: Optional[Path] = None


@dataclass
class FusionConfig:
    """Parameters for Mid-360 + D435i sensor fusion and denoising."""

    voxel_size_m: float = 0.01
    lidar_sor_nb_neighbors: int = 20
    lidar_sor_std_ratio: float = 2.0
    rgbd_min_depth_m: float = 0.20
    rgbd_max_depth_m: float = 2.50
    rgbd_stride: int = 1
    rgbd_sor_nb_neighbors: int = 20
    rgbd_sor_std_ratio: float = 2.0
    enable_icp: bool = True
    icp_max_correspondence_m: float = 0.04
    icp_max_translation_m: float = 0.05
    icp_max_rotation_deg: float = 5.0
    icp_min_fitness: float = 0.15
    color_transfer_radius_m: float = 0.04
    default_lidar_rgb: Tuple[float, float, float] = (0.65, 0.65, 0.65)


@dataclass
class IcpResult:
    """Bounded point-to-plane ICP registration result."""

    transform: np.ndarray
    fitness: float
    inlier_rmse: float
    clamped: bool
    applied: bool


@dataclass
class FusedCloud:
    """Outputs and diagnostics from multi-sensor fusion in pelvis frame."""

    lidar_points_pelvis: np.ndarray
    lidar_colors: np.ndarray
    rgbd_points_pelvis: np.ndarray
    rgbd_colors: np.ndarray
    fused_points_pelvis: np.ndarray
    fused_colors: np.ndarray
    icp_applied: bool
    icp_fitness: float
    icp_inlier_rmse: float
    icp_transform: np.ndarray
    icp_clamped: bool
    removed_lidar_self_count: int
    removed_rgbd_self_count: int


@dataclass
class FloorConfig:
    """Parameters for floor RANSAC fitting and ankle/IMU validation."""

    ankle_sole_offset_z_m: float = -0.035
    low_z_margin_m: float = 0.25
    ransac_distance_threshold_m: float = 0.012
    ransac_n: int = 3
    ransac_iterations: int = 1000
    max_gravity_deviation_deg: float = 15.0
    max_ankle_sole_error_m: float = 0.15
    require_imu_validation: bool = False
    seed: int = 42


@dataclass
class FloorModel:
    """Fitted floor plane and resulting world-to-pelvis grounding transform."""

    T_world_pelvis: np.ndarray
    plane_normal_pelvis: np.ndarray
    plane_d_pelvis: float
    pelvis_height_m: float
    inlier_count: int
    imu_gravity_angle_deg: Optional[float]
    mean_ankle_sole_error_m: Optional[float]
    z_height: float = 0.0

    def to_dict(self) -> Dict[str, object]:
        """Serialize floor metadata to a YAML-friendly dict."""
        return {
            "z_height": float(self.z_height),
            "pelvis_height_m": float(self.pelvis_height_m),
            "plane_normal_pelvis": [float(v) for v in self.plane_normal_pelvis],
            "plane_d_pelvis": float(self.plane_d_pelvis),
            "inlier_count": int(self.inlier_count),
            "imu_gravity_angle_deg": (
                float(self.imu_gravity_angle_deg)
                if self.imu_gravity_angle_deg is not None
                else None
            ),
            "mean_ankle_sole_error_m": (
                float(self.mean_ankle_sole_error_m)
                if self.mean_ankle_sole_error_m is not None
                else None
            ),
        }


@dataclass
class ConveyorFitConfig:
    """Parameters for fitting the horizontal conveyor belt surface box."""

    ransac_distance_threshold_m: float = 0.008
    ransac_n: int = 3
    ransac_iterations: int = 1000
    max_tilt_deg: float = 8.0
    max_plane_attempts: int = 5
    dbscan_eps_m: float = 0.06
    dbscan_min_points: int = 25
    belt_thickness_m: float = 0.05
    default_belt_speed_mps: float = 0.10
    seed: int = 42


@dataclass
class ConveyorBeltBox:
    """Fitted oriented box representing the conveyor belt top surface."""

    T_world_belt: np.ndarray
    size_xyz: Tuple[float, float, float]
    top_z_world: float
    belt_travel_axis: List[float]
    belt_speed_mps: float
    inlier_count: int

    def anchored_center_world(self) -> np.ndarray:
        """Return belt box center in world frame with top anchored at top_z_world."""
        center = np.asarray(self.T_world_belt[:3, 3], dtype=np.float64).copy()
        center[2] = float(self.top_z_world) - 0.5 * float(self.size_xyz[2])
        return center

    def world_to_local(self, points_world: np.ndarray) -> np.ndarray:
        """Transform (N, 3) world-frame points into the belt's local frame."""
        pts = np.asarray(points_world, dtype=np.float64)
        if len(pts) == 0:
            return np.empty((0, 3), dtype=np.float64)
        t_wb = np.asarray(self.T_world_belt, dtype=np.float64)
        return np.asarray((pts - t_wb[:3, 3]) @ t_wb[:3, :3], dtype=np.float64)

    def contains_points(
        self,
        points_world: np.ndarray,
        *,
        xy_margin_m: float = 0.0,
        z_bottom_margin_m: float = 0.0,
        z_top_margin_m: float = 0.0,
    ) -> np.ndarray:
        """Return a boolean mask for world points inside the belt box (with margins)."""
        local_pts = self.world_to_local(points_world)
        if len(local_pts) == 0:
            return np.zeros((0,), dtype=bool)
        sx, sy, sz = self.size_xyz
        mask = (
            (np.abs(local_pts[:, 0]) <= 0.5 * float(sx) + float(xy_margin_m))
            & (np.abs(local_pts[:, 1]) <= 0.5 * float(sy) + float(xy_margin_m))
            & (local_pts[:, 2] >= -0.5 * float(sz) - float(z_bottom_margin_m))
            & (local_pts[:, 2] <= 0.5 * float(sz) + float(z_top_margin_m))
        )
        return np.asarray(mask, dtype=bool)

    def to_dict(self) -> Dict[str, object]:
        """Serialize belt pose, dimensions, and editable motion parameters."""
        return {
            "T_world_belt": [[float(c) for c in row] for row in self.T_world_belt],
            "size_xyz": [float(v) for v in self.size_xyz],
            "top_z_world": float(self.top_z_world),
            "belt_travel_axis": [float(v) for v in self.belt_travel_axis],
            "belt_speed_mps": float(self.belt_speed_mps),
            "inlier_count": int(self.inlier_count),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ConveyorBeltBox":
        """Construct ConveyorBeltBox from a parsed YAML dictionary."""
        raw_t = np.asarray(data["T_world_belt"], dtype=np.float64).copy()
        if raw_t.shape != (4, 4):
            raise ValueError(
                f"conveyor_belt.T_world_belt must be 4x4, got {raw_t.shape}"
            )
        raw_size = data["size_xyz"]
        if not isinstance(raw_size, list) or len(raw_size) != 3:
            raise ValueError("conveyor_belt.size_xyz must be a 3-element list")
        raw_axis = data["belt_travel_axis"]
        if not isinstance(raw_axis, list) or len(raw_axis) != 3:
            raise ValueError("conveyor_belt.belt_travel_axis must be a 3-element list")
        return cls(
            T_world_belt=raw_t,
            size_xyz=(float(raw_size[0]), float(raw_size[1]), float(raw_size[2])),
            top_z_world=float(data["top_z_world"]),
            belt_travel_axis=[float(v) for v in raw_axis],
            belt_speed_mps=float(data["belt_speed_mps"]),
            inlier_count=int(data.get("inlier_count", 0)),
        )


@dataclass
class SceneMeta:
    """Canonical human-editable scene manifest (scene_meta.yaml)."""

    schema_version: int
    scene_name: str
    T_world_pelvis: np.ndarray
    floor: Dict[str, object]
    workspace_roi: RoiBounds
    conveyor_belt: ConveyorBeltBox
    standing_joints: Dict[str, float]
    camera_intrinsics: Optional[CameraIntrinsics]
    artifacts: Dict[str, object] = field(default_factory=dict)
    items: Dict[str, object] = field(default_factory=dict)
    diagnostics: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        """Serialize canonical scene metadata to a YAML-friendly dict."""
        return {
            "schema_version": int(self.schema_version),
            "scene_name": str(self.scene_name),
            "T_world_pelvis": [[float(c) for c in row] for row in self.T_world_pelvis],
            "floor": dict(self.floor),
            "workspace_roi": self.workspace_roi.to_dict(),
            "conveyor_belt": self.conveyor_belt.to_dict(),
            "standing_joints": {k: float(v) for k, v in self.standing_joints.items()},
            "camera_intrinsics": (
                self.camera_intrinsics.to_dict()
                if self.camera_intrinsics is not None
                else None
            ),
            "artifacts": dict(self.artifacts),
            "items": dict(self.items),
            "diagnostics": dict(self.diagnostics),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SceneMeta":
        """Construct SceneMeta from a parsed YAML dictionary."""
        raw_t = np.asarray(data["T_world_pelvis"], dtype=np.float64)
        roi_raw = data["workspace_roi"]
        belt_raw = data["conveyor_belt"]
        joints_raw = data.get("standing_joints", {})
        intr_raw = data.get("camera_intrinsics")
        if not isinstance(roi_raw, dict):
            raise ValueError("workspace_roi must be a mapping")
        if not isinstance(belt_raw, dict):
            raise ValueError("conveyor_belt must be a mapping")
        if not isinstance(joints_raw, dict):
            raise ValueError("standing_joints must be a mapping")
        return cls(
            schema_version=int(data["schema_version"]),
            scene_name=str(data["scene_name"]),
            T_world_pelvis=raw_t,
            floor=dict(data.get("floor", {})),
            workspace_roi=RoiBounds.from_dict(roi_raw),
            conveyor_belt=ConveyorBeltBox.from_dict(belt_raw),
            standing_joints={str(k): float(v) for k, v in joints_raw.items()},
            camera_intrinsics=(
                CameraIntrinsics.from_dict(intr_raw)
                if isinstance(intr_raw, dict)
                else None
            ),
            artifacts=dict(data.get("artifacts", {})),
            items=dict(data.get("items", {})),
            diagnostics=dict(data.get("diagnostics", {})),
        )


@dataclass
class ObstacleMeshConfig:
    """Parameters for static obstacle surface meshing and CoACD decomposition."""

    enabled: bool = True
    floor_margin_m: float = 0.04
    belt_xy_margin_m: float = 0.015
    belt_z_top_margin_m: float = 0.03
    belt_z_bottom_margin_m: float = 0.015
    max_range_m: Optional[float] = 4.0
    sor_nb_neighbors: int = 20
    sor_std_ratio: float = 2.5
    dbscan_eps_m: float = 0.08
    dbscan_min_points: int = 15
    min_cluster_points: int = 80
    min_cluster_voxels: int = 10
    voxel_size_m: float = 0.025
    fill_interior_holes: bool = True
    max_fill_grid_cells: int = 4_000_000
    visual_target_triangles: int = 20000
    visual_decimation_ratio: float = 0.5
    visual_min_triangles: int = 200
    coacd_input_max_triangles: int = 4000
    coacd_threshold: float = 0.06
    coacd_max_convex_hull_per_cluster: int = 16
    coacd_preprocess_resolution: int = 40
    coacd_max_ch_vertex: int = 256
    coacd_seed: int = 42
    min_hull_volume_m3: float = 1e-7


@dataclass
class ObstacleCloud:
    """Remaining static obstacle points in world frame after primitive subtraction."""

    points_world: np.ndarray
    colors: np.ndarray
    removed_floor_count: int
    removed_belt_count: int
    removed_out_of_range_count: int

    @classmethod
    def empty(cls) -> "ObstacleCloud":
        """Construct an empty ObstacleCloud with zero removed counts."""
        return cls(
            points_world=np.empty((0, 3), dtype=np.float32),
            colors=np.empty((0, 3), dtype=np.float64),
            removed_floor_count=0,
            removed_belt_count=0,
            removed_out_of_range_count=0,
        )


@dataclass
class StaticObstacleMeshResult:
    """Exported visual and CoACD collision meshes for static obstacles."""

    obstacle_cloud: ObstacleCloud
    visual_mesh_path: Optional[Path]
    collision_obj_paths: List[Path]
    collision_stl_paths: List[Path]
    cluster_count: int
    raw_visual_triangle_count: int
    visual_triangle_count: int
    collision_hull_count: int

    @classmethod
    def empty(
        cls, obstacle_cloud: Optional[ObstacleCloud] = None
    ) -> "StaticObstacleMeshResult":
        """Construct an empty StaticObstacleMeshResult with no exported meshes."""
        return cls(
            obstacle_cloud=obstacle_cloud or ObstacleCloud.empty(),
            visual_mesh_path=None,
            collision_obj_paths=[],
            collision_stl_paths=[],
            cluster_count=0,
            raw_visual_triangle_count=0,
            visual_triangle_count=0,
            collision_hull_count=0,
        )


@dataclass
class ReconstructionConfig:
    """Top-level configuration for stateless host scene reconstruction."""

    workspace_roi: RoiBounds = field(default_factory=RoiBounds)
    self_filter: SelfFilterConfig = field(default_factory=SelfFilterConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    floor: FloorConfig = field(default_factory=FloorConfig)
    conveyor: ConveyorFitConfig = field(default_factory=ConveyorFitConfig)
    obstacles: ObstacleMeshConfig = field(default_factory=ObstacleMeshConfig)


@dataclass
class ReconstructionResult:
    """In-memory outputs returned by reconstruct_scene()."""

    scene_dir: Path
    scene_meta_path: Path
    fused_cloud_path: Path
    scene_meta: SceneMeta
    fused_cloud: FusedCloud
    floor_model: FloorModel
    fused_points_world: np.ndarray
    fused_colors: np.ndarray
    obstacle_meshes: StaticObstacleMeshResult = field(
        default_factory=StaticObstacleMeshResult.empty
    )


@dataclass
class MujocoExportConfig:
    """Parameters for MuJoCo upper-body G1 and conveyor scene XML export."""

    timestep_s: float = 0.002
    integrator: str = "implicitfast"
    belt_friction: Tuple[float, float, float] = (1.0, 0.005, 0.0001)
    belt_mass_kg: float = 1000.0
    belt_velocity_kv: float = 1e5
    waist_kp: float = 300.0
    waist_kv: float = 30.0
    waist_armature: float = 0.02
    arm_kp: float = 80.0
    arm_kv: float = 8.0
    arm_armature: float = 0.01
    wrist_roll_kp: float = 60.0
    wrist_roll_kv: float = 6.0
    wrist_kp: float = 30.0
    wrist_kv: float = 3.0
    wrist_armature: float = 0.005
    hand_kp: float = 5.0
    hand_kv: float = 0.5
    hand_armature: float = 0.001
    validate_compile: bool = True


@dataclass
class MujocoExportResult:
    """Paths and metadata produced by export_mujoco_scene()."""

    scene_dir: Path
    mujoco_dir: Path
    robot_xml_path: Path
    scene_xml_path: Path
    actuated_joint_names: List[str]
    fixed_leg_joint_names: List[str]
    collision_hull_count: int
    has_visual_obstacles: bool
    camera_name: str
    camera_resolution: Tuple[int, int]
    camera_fovy_deg: float


@dataclass
class MoveItExportConfig:
    """Parameters for MoveIt 2 PlanningScene YAML and STL bundle export."""

    floor_size_xy_m: Tuple[float, float] = (6.0, 6.0)
    floor_thickness_m: float = 0.05
    floor_color_rgba: Tuple[float, float, float, float] = (0.35, 0.42, 0.5, 0.6)
    belt_color_rgba: Tuple[float, float, float, float] = (0.16, 0.18, 0.22, 1.0)
    obstacle_color_rgba: Tuple[float, float, float, float] = (0.85, 0.45, 0.2, 0.85)


@dataclass
class MoveItExportResult:
    """Paths and metadata produced by export_moveit_scene()."""

    scene_dir: Path
    moveit_dir: Path
    scene_yaml_path: Path
    mesh_stl_paths: List[Path]
    primitive_ids: List[str]
    mesh_ids: List[str]

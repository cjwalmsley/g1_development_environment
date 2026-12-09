"""Shared dataclasses and configuration contracts for host scene reconstruction."""

from dataclasses import dataclass, field
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Literal, Mapping, Optional, Tuple

import numpy as np

_ITEM_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_RESERVED_ITEM_NAMES = frozenset({"floor", "conveyor_belt"})
_RESERVED_ITEM_PREFIXES = ("static_obstacle_",)
PrimitiveShape = Literal["freeform", "cylinder", "box"]
VALID_PRIMITIVE_SHAPES: Tuple[PrimitiveShape, ...] = (
    "freeform",
    "cylinder",
    "box",
)


def parse_primitive_shape(value: str) -> PrimitiveShape:
    """Parse and validate a primitive shape literal."""
    if value == "freeform":
        return "freeform"
    if value == "cylinder":
        return "cylinder"
    if value == "box":
        return "box"
    raise ValueError(
        f"primitive_fit.shape must be one of {VALID_PRIMITIVE_SHAPES}, "
        f"got {value!r}"
    )


def _parse_finite_floats(
    raw: Any, expected_len: int, field_name: str
) -> Tuple[float, ...]:
    """Parse and validate a fixed-length sequence of finite floats."""
    if not isinstance(raw, (list, tuple)) or len(raw) != expected_len:
        raise ValueError(f"{field_name} must be a {expected_len}-element sequence")
    values = tuple(float(v) for v in raw)
    if not all(math.isfinite(v) for v in values):
        raise ValueError(f"{field_name} must contain finite numbers")
    return values


def validate_item_name(item_name: str) -> str:
    """Validate and return a safe catalog item identifier."""
    cleaned = str(item_name).strip()
    if not cleaned or not _ITEM_NAME_PATTERN.match(cleaned):
        raise ValueError(
            f"Invalid item_name '{item_name}'; "
            "expected pattern ^[A-Za-z0-9][A-Za-z0-9_-]*$"
        )
    if cleaned in _RESERVED_ITEM_NAMES:
        raise ValueError(
            f"Item name '{cleaned}' is reserved "
            f"(cannot be one of {sorted(_RESERVED_ITEM_NAMES)})"
        )
    if any(cleaned.startswith(prefix) for prefix in _RESERVED_ITEM_PREFIXES):
        raise ValueError(
            f"Item name '{cleaned}' uses a reserved prefix "
            f"{_RESERVED_ITEM_PREFIXES}"
        )
    return cleaned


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

    def top_center_world(self) -> np.ndarray:
        """Return belt top-surface center in world frame."""
        return np.array(
            [
                float(self.T_world_belt[0, 3]),
                float(self.T_world_belt[1, 3]),
                float(self.top_z_world),
            ],
            dtype=np.float64,
        )

    def world_to_local(self, points_world: np.ndarray) -> np.ndarray:
        """Transform (N, 3) world-frame points into the belt's local frame."""
        pts = np.asarray(points_world, dtype=np.float64)
        if len(pts) == 0:
            return np.empty((0, 3), dtype=np.float64)
        t_wb = np.asarray(self.T_world_belt, dtype=np.float64)
        return np.asarray((pts - t_wb[:3, 3]) @ t_wb[:3, :3], dtype=np.float64)

    def world_to_belt_top(self, points_world: np.ndarray) -> np.ndarray:
        """Transform (3,) or (N, 3) world points into the belt-top frame."""
        pts = np.asarray(points_world, dtype=np.float64)
        if pts.ndim == 1:
            return np.asarray(self.world_to_belt_top(pts[None, :])[0], dtype=np.float64)
        if len(pts) == 0:
            return np.empty((0, 3), dtype=np.float64)
        r_wb = np.asarray(self.T_world_belt[:3, :3], dtype=np.float64)
        return np.asarray((pts - self.top_center_world()) @ r_wb, dtype=np.float64)

    def belt_top_to_world(self, points_belt_top: np.ndarray) -> np.ndarray:
        """Transform (3,) or (N, 3) belt-top points into the world frame."""
        pts = np.asarray(points_belt_top, dtype=np.float64)
        if pts.ndim == 1:
            return np.asarray(self.belt_top_to_world(pts[None, :])[0], dtype=np.float64)
        if len(pts) == 0:
            return np.empty((0, 3), dtype=np.float64)
        r_wb = np.asarray(self.T_world_belt[:3, :3], dtype=np.float64)
        return np.asarray(self.top_center_world() + pts @ r_wb.T, dtype=np.float64)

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
class ItemPose:
    """SE(3) pose of an item in world frame."""

    position: Tuple[float, float, float]
    orientation_xyzw: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)

    def to_dict(self) -> Dict[str, List[float]]:
        """Serialize pose to a YAML-friendly dict."""
        return {
            "position": [float(v) for v in self.position],
            "orientation_xyzw": [float(v) for v in self.orientation_xyzw],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ItemPose":
        """Construct and validate ItemPose from a parsed YAML dictionary."""
        pos = _parse_finite_floats(data.get("position"), 3, "ItemPose.position")
        quat_raw = _parse_finite_floats(
            data.get("orientation_xyzw", (0.0, 0.0, 0.0, 1.0)),
            4,
            "ItemPose.orientation_xyzw",
        )
        norm = math.sqrt(sum(v * v for v in quat_raw))
        if norm <= 1e-12:
            raise ValueError("ItemPose.orientation_xyzw must have non-zero norm")
        quat = tuple(v / norm for v in quat_raw)
        return cls(
            position=(pos[0], pos[1], pos[2]),
            orientation_xyzw=(quat[0], quat[1], quat[2], quat[3]),
        )


@dataclass
class ItemCatalogEntry:
    """Catalog metadata for a segmented pickable item under scene_meta.yaml."""

    name: str
    visual_mesh: str
    collision_meshes_obj: List[str]
    collision_meshes_stl: List[str]
    resting_pose: ItemPose
    size_xyz: Tuple[float, float, float]
    mass_kg: float = 0.25
    friction: Tuple[float, float, float] = (1.0, 0.005, 0.0001)
    color_rgba: Tuple[float, float, float, float] = (0.85, 0.72, 0.45, 1.0)
    enabled: bool = True

    def to_dict(self) -> Dict[str, object]:
        """Serialize item catalog entry to a YAML-friendly dict."""
        return {
            "visual_mesh": str(self.visual_mesh),
            "collision_meshes_obj": [str(p) for p in self.collision_meshes_obj],
            "collision_meshes_stl": [str(p) for p in self.collision_meshes_stl],
            "resting_pose": self.resting_pose.to_dict(),
            "size_xyz": [float(v) for v in self.size_xyz],
            "mass_kg": float(self.mass_kg),
            "friction": [float(v) for v in self.friction],
            "color_rgba": [float(v) for v in self.color_rgba],
            "enabled": bool(self.enabled),
        }

    @classmethod
    def from_dict(cls, name: str, data: Mapping[str, Any]) -> "ItemCatalogEntry":
        """Construct and validate ItemCatalogEntry from a parsed YAML mapping."""
        if not isinstance(data, Mapping):
            raise ValueError(f"Item '{name}' entry must be a mapping")
        validated_name = validate_item_name(name)
        if "name" in data and data["name"] is not None:
            nested_name = validate_item_name(str(data["name"]))
            if nested_name != validated_name:
                raise ValueError(
                    f"Item '{validated_name}' nested name '{nested_name}' "
                    "does not match catalog key"
                )
        pose_raw = data.get("resting_pose")
        if not isinstance(pose_raw, Mapping):
            raise ValueError(f"Item '{validated_name}' resting_pose must be a mapping")

        size_vals = _parse_finite_floats(
            data.get("size_xyz"), 3, f"Item '{validated_name}' size_xyz"
        )
        if any(v <= 0.0 for v in size_vals):
            raise ValueError(
                f"Item '{validated_name}' size_xyz dimensions must be positive"
            )
        size_xyz = (size_vals[0], size_vals[1], size_vals[2])

        mass_kg = float(data.get("mass_kg", 0.25))
        if not math.isfinite(mass_kg) or mass_kg <= 0.0:
            raise ValueError(
                f"Item '{validated_name}' mass_kg must be positive and finite"
            )

        fric_vals = _parse_finite_floats(
            data.get("friction", (1.0, 0.005, 0.0001)),
            3,
            f"Item '{validated_name}' friction",
        )
        if any(v < 0.0 for v in fric_vals):
            raise ValueError(
                f"Item '{validated_name}' friction values must be non-negative"
            )
        friction = (fric_vals[0], fric_vals[1], fric_vals[2])

        raw_rgba = data.get("color_rgba", (0.85, 0.72, 0.45, 1.0))
        if not isinstance(raw_rgba, (list, tuple)) or len(raw_rgba) not in (3, 4):
            raise ValueError(
                f"Item '{validated_name}' color_rgba must be 3 or 4 floats"
            )
        rgba_parsed = _parse_finite_floats(
            raw_rgba, len(raw_rgba), f"Item '{validated_name}' color_rgba"
        )
        rgba_vals = (
            rgba_parsed
            if len(rgba_parsed) == 4
            else (rgba_parsed[0], rgba_parsed[1], rgba_parsed[2], 1.0)
        )
        if any(v < 0.0 or v > 1.0 for v in rgba_vals):
            raise ValueError(
                f"Item '{validated_name}' color_rgba values must be in [0, 1]"
            )

        raw_obj = data.get("collision_meshes_obj") or []
        raw_stl = data.get("collision_meshes_stl") or []
        if not isinstance(raw_obj, list) or not isinstance(raw_stl, list):
            raise ValueError(f"Item '{name}' collision mesh lists must be lists")

        visual_mesh = str(data.get("visual_mesh", "")).strip()
        if not visual_mesh:
            raise ValueError(f"Item '{name}' visual_mesh must be non-empty")

        return cls(
            name=validated_name,
            visual_mesh=visual_mesh,
            collision_meshes_obj=[str(p) for p in raw_obj],
            collision_meshes_stl=[str(p) for p in raw_stl],
            resting_pose=ItemPose.from_dict(pose_raw),
            size_xyz=size_xyz,
            mass_kg=mass_kg,
            friction=friction,
            color_rgba=(rgba_vals[0], rgba_vals[1], rgba_vals[2], rgba_vals[3]),
            enabled=bool(data.get("enabled", True)),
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
    items: Dict[str, ItemCatalogEntry] = field(default_factory=dict)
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
            "items": {str(k): v.to_dict() for k, v in self.items.items()},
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
        items_raw = data.get("items") or {}
        if not isinstance(roi_raw, dict):
            raise ValueError("workspace_roi must be a mapping")
        if not isinstance(belt_raw, dict):
            raise ValueError("conveyor_belt must be a mapping")
        if not isinstance(joints_raw, dict):
            raise ValueError("standing_joints must be a mapping")
        if not isinstance(items_raw, dict):
            raise ValueError("items must be a mapping")
        parsed_items: Dict[str, ItemCatalogEntry] = {}
        for k, v in items_raw.items():
            entry = ItemCatalogEntry.from_dict(str(k), v)
            if entry.name in parsed_items:
                raise ValueError(
                    f"Duplicate item key '{entry.name}' in scene_meta.yaml items"
                )
            parsed_items[entry.name] = entry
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
            items=parsed_items,
            diagnostics=dict(data.get("diagnostics", {})),
        )


@dataclass(frozen=True)
class CoacdConfig:
    """Parameters controlling CoACD convex decomposition and hull filtering."""

    input_max_triangles: int = 4000
    threshold: float = 0.06
    max_convex_hull: int = 16
    preprocess_resolution: int = 40
    max_ch_vertex: int = 256
    seed: int = 42
    min_hull_volume_m3: float = 1e-7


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
    spawned_item_names: List[str] = field(default_factory=list)


def _validate_positive_finite(value: float, name: str) -> None:
    """Validate that a numeric parameter is finite and strictly positive."""
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be positive and finite, got {value}")


def _validate_non_negative_finite(value: float, name: str) -> None:
    """Validate that a numeric parameter is finite and non-negative."""
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and non-negative, got {value}")


def _validate_percentile(value: float, name: str) -> None:
    """Validate that a percentile parameter is finite in (0, 100]."""
    val = float(value)
    if not math.isfinite(val) or val <= 0.0 or val > 100.0:
        raise ValueError(f"{name} must be finite in (0, 100], got {value}")


@dataclass(frozen=True)
class LocalBeltPlaneConfig:
    """Parameters for robust local belt-plane fitting and fallback."""

    enabled: bool = True
    z_band_m: float = 0.10
    local_radius_m: float = 0.25
    item_exclude_margin_m: float = 0.015
    ransac_distance_threshold_m: float = 0.007
    ransac_iterations: int = 500
    min_inliers: int = 50
    min_xy_span_m: float = 0.08
    max_tilt_deg: float = 10.0
    seed: int = 42

    def validate(self) -> None:
        """Validate local belt-plane fitting thresholds and bounds."""
        _validate_positive_finite(self.z_band_m, "local_belt_plane.z_band_m")
        _validate_positive_finite(
            self.local_radius_m, "local_belt_plane.local_radius_m"
        )
        _validate_non_negative_finite(
            self.item_exclude_margin_m, "local_belt_plane.item_exclude_margin_m"
        )
        _validate_positive_finite(
            self.ransac_distance_threshold_m,
            "local_belt_plane.ransac_distance_threshold_m",
        )
        if int(self.ransac_iterations) < 1:
            raise ValueError(
                "local_belt_plane.ransac_iterations must be >= 1, "
                f"got {self.ransac_iterations}"
            )
        if int(self.min_inliers) < 3:
            raise ValueError(
                f"local_belt_plane.min_inliers must be >= 3, got {self.min_inliers}"
            )
        _validate_non_negative_finite(
            self.min_xy_span_m, "local_belt_plane.min_xy_span_m"
        )
        max_tilt = float(self.max_tilt_deg)
        if not math.isfinite(max_tilt) or max_tilt < 0.0 or max_tilt >= 89.0:
            raise ValueError(
                "local_belt_plane.max_tilt_deg must be finite in [0, 89), "
                f"got {self.max_tilt_deg}"
            )


@dataclass(frozen=True)
class SilhouetteCompletionConfig:
    """Parameters for empty-belt RGB-D silhouette completion of items."""

    rgb_diff_threshold: float = 35.0
    depth_diff_threshold_m: float = 0.015
    min_depth_m: float = 0.20
    max_depth_m: float = 2.50
    max_frames: int = 9
    morph_kernel_px: int = 5
    min_silhouette_pixels: int = 40
    height_percentile: float = 90.0
    collapse_ratio: float = 0.65
    footprint_grid_step_m: float = 0.0
    max_camera_translation_diff_m: float = 0.02
    max_camera_rotation_diff_deg: float = 2.0
    suppress_cast_shadows: bool = True
    shadow_min_lum_ratio: float = 0.20
    shadow_max_chroma_deg: float = 10.0

    def validate(self) -> None:
        """Validate RGB-D silhouette completion thresholds and bounds."""
        _validate_positive_finite(
            self.rgb_diff_threshold, "silhouette.rgb_diff_threshold"
        )
        _validate_positive_finite(
            self.depth_diff_threshold_m, "silhouette.depth_diff_threshold_m"
        )
        _validate_positive_finite(self.min_depth_m, "silhouette.min_depth_m")
        _validate_positive_finite(self.max_depth_m, "silhouette.max_depth_m")
        if float(self.max_depth_m) <= float(self.min_depth_m):
            raise ValueError(
                "silhouette.max_depth_m must be > silhouette.min_depth_m, "
                f"got {self.max_depth_m} <= {self.min_depth_m}"
            )
        if int(self.max_frames) < 1:
            raise ValueError(
                f"silhouette.max_frames must be >= 1, got {self.max_frames}"
            )
        k = int(self.morph_kernel_px)
        if k < 0 or (k > 0 and k % 2 == 0):
            raise ValueError(
                "silhouette.morph_kernel_px must be 0 or a positive odd integer, "
                f"got {self.morph_kernel_px}"
            )
        if int(self.min_silhouette_pixels) < 1:
            raise ValueError(
                "silhouette.min_silhouette_pixels must be >= 1, "
                f"got {self.min_silhouette_pixels}"
            )
        _validate_percentile(self.height_percentile, "silhouette.height_percentile")
        cr = float(self.collapse_ratio)
        if not math.isfinite(cr) or cr <= 0.0 or cr > 1.0:
            raise ValueError(
                "silhouette.collapse_ratio must be finite in (0, 1.0], "
                f"got {self.collapse_ratio}"
            )
        _validate_non_negative_finite(
            self.footprint_grid_step_m, "silhouette.footprint_grid_step_m"
        )
        _validate_non_negative_finite(
            self.max_camera_translation_diff_m,
            "silhouette.max_camera_translation_diff_m",
        )
        max_cam_rot = float(self.max_camera_rotation_diff_deg)
        if not math.isfinite(max_cam_rot) or max_cam_rot < 0.0 or max_cam_rot > 180.0:
            raise ValueError(
                "silhouette.max_camera_rotation_diff_deg must be finite in "
                f"[0, 180], got {self.max_camera_rotation_diff_deg}"
            )
        min_lr = float(self.shadow_min_lum_ratio)
        if not math.isfinite(min_lr) or min_lr < 0.0 or min_lr >= 1.0:
            raise ValueError(
                "silhouette.shadow_min_lum_ratio must be finite in [0.0, 1.0), "
                f"got {self.shadow_min_lum_ratio}"
            )
        max_chroma = float(self.shadow_max_chroma_deg)
        if not math.isfinite(max_chroma) or max_chroma < 0.0 or max_chroma > 90.0:
            raise ValueError(
                "silhouette.shadow_max_chroma_deg must be finite in [0.0, 90.0], "
                f"got {self.shadow_max_chroma_deg}"
            )


@dataclass(frozen=True)
class SilhouetteRgbdContext:
    """Co-dependent RGB-D inputs for empty-belt silhouette completion."""

    item_capture: RawCapture
    empty_belt_capture: RawCapture
    T_world_pelvis: np.ndarray
    rgbd_icp_transform: Optional[np.ndarray] = None


@dataclass(frozen=True)
class SilhouetteCompletionSummary:
    """Diagnostics for optional empty-belt RGB-D silhouette completion."""

    used: bool = False
    silhouette_pixel_count: int = 0
    completed_column_count: int = 0
    target_height_m: float = 0.0


@dataclass(frozen=True)
class PrimitiveFitConfig:
    """Parameters for optional analytic primitive fitting of segmented items."""

    shape: PrimitiveShape = "freeform"
    cylinder_sections: int = 32
    height_percentile: float = 95.0

    def validate(self) -> None:
        """Validate primitive fitting shape selection and parameters."""
        parse_primitive_shape(self.shape)
        if int(self.cylinder_sections) < 8:
            raise ValueError(
                "primitive_fit.cylinder_sections must be >= 8, "
                f"got {self.cylinder_sections}"
            )
        _validate_percentile(self.height_percentile, "primitive_fit.height_percentile")


@dataclass(frozen=True)
class PrimitiveFitSummary:
    """Diagnostics for optional primitive shape fitting on a segmented item."""

    shape: PrimitiveShape = "freeform"
    radius_m: Optional[float] = None
    height_m: Optional[float] = None
    yaw_deg: float = 0.0


@dataclass
class ItemReconstructionConfig:
    """Parameters for above-belt item segmentation, meshing, and CoACD."""

    self_filter: SelfFilterConfig = field(default_factory=SelfFilterConfig)
    fusion: FusionConfig = field(
        default_factory=lambda: FusionConfig(voxel_size_m=0.003)
    )
    belt_z_margin_m: float = 0.015
    belt_xy_margin_m: float = 0.0
    max_height_above_belt_m: float = 0.50
    max_resting_gap_m: float = 0.06
    sor_nb_neighbors: int = 16
    sor_std_ratio: float = 2.0
    dbscan_eps_m: float = 0.035
    dbscan_min_points: int = 15
    min_cluster_points: int = 40
    voxel_size_m: float = 0.005
    extrude_bottom_to_belt: bool = True
    fill_interior_holes: bool = True
    max_fill_grid_cells: int = 4_000_000
    visual_target_triangles: int = 4000
    visual_decimation_ratio: float = 0.5
    visual_min_triangles: int = 100
    coacd: CoacdConfig = field(
        default_factory=lambda: CoacdConfig(
            input_max_triangles=2000,
            threshold=0.05,
            max_convex_hull=8,
            preprocess_resolution=40,
            max_ch_vertex=256,
            seed=42,
            min_hull_volume_m3=1e-8,
        )
    )
    local_belt_plane: LocalBeltPlaneConfig = field(default_factory=LocalBeltPlaneConfig)
    silhouette: SilhouetteCompletionConfig = field(
        default_factory=SilhouetteCompletionConfig
    )
    primitive_fit: PrimitiveFitConfig = field(default_factory=PrimitiveFitConfig)
    default_mass_kg: float = 0.25
    default_friction: Tuple[float, float, float] = (1.0, 0.005, 0.0001)


@dataclass(frozen=True)
class LocalBeltPlaneSummary:
    """Diagnostics for optional local belt-plane fitting and subtraction."""

    used: bool = False
    tilt_deg: float = 0.0
    inlier_count: int = 0


@dataclass
class ItemReconstructionResult:
    """Paths, metadata, and diagnostics returned by reconstruct_item()."""

    scene_dir: Path
    scene_meta_path: Path
    item_name: str
    item_dir: Path
    entry: ItemCatalogEntry
    visual_mesh_path: Path
    collision_obj_paths: List[Path]
    collision_stl_paths: List[Path]
    cropped_point_count: int
    cluster_point_count: int
    candidate_cluster_count: int
    visual_triangle_count: int
    collision_hull_count: int
    visual_is_watertight: bool
    local_belt_plane: LocalBeltPlaneSummary = field(
        default_factory=LocalBeltPlaneSummary
    )
    silhouette_completion: SilhouetteCompletionSummary = field(
        default_factory=SilhouetteCompletionSummary
    )
    primitive_fit: PrimitiveFitSummary = field(default_factory=PrimitiveFitSummary)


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
    item_ids: List[str] = field(default_factory=list)
    item_stl_paths: List[Path] = field(default_factory=list)

"""Synthetic raw_capture bundle fixtures with known ground truth."""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from g1_scene_reconstructor.kinematics import BUILTIN_G1_JOINTS, UrdfJointSpec
from g1_scene_reconstructor.types import ConveyorBeltBox

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_URDF_PATH = (
    REPO_ROOT / "assets" / "g1_description" / "g1_29dof_with_hand_rev_1_0.urdf"
)


@dataclass
class SyntheticGroundTruth:
    """Ground-truth poses and dimensions for a synthetic workstation capture."""

    T_world_pelvis: np.ndarray
    belt_center_world: np.ndarray
    belt_top_z_world: float
    belt_length_x: float
    belt_width_y: float
    belt_yaw_rad: float
    belt_rgb: Tuple[int, int, int]
    shoulder_self_return_points_pelvis: np.ndarray
    torso_arm_self_return_points_pelvis: np.ndarray
    floor_points_world: np.ndarray
    belt_points_world: np.ndarray
    crossbar_points_world: Optional[np.ndarray] = None
    side_rail_points_world: Optional[np.ndarray] = None
    cabinet_points_world: Optional[np.ndarray] = None


@dataclass
class SyntheticItemGroundTruth:
    """Ground-truth pose and extents for a synthetic item placed on the belt."""

    item_name: str
    item_center_world: np.ndarray
    item_size_xyz: Tuple[float, float, float]
    item_rotation_world: np.ndarray
    item_rgb: Tuple[int, int, int]
    belt_top_z_world: float
    scene_ground_truth: SyntheticGroundTruth


@dataclass
class SyntheticBeltSpec:
    """Ground-truth conveyor belt pose and dimensions for synthetic fixtures."""

    center_world: np.ndarray
    length: float
    width: float
    top_z: float
    rotation: np.ndarray
    thickness: float = 0.05

    def to_conveyor_belt_box(self, inlier_count: int = 100) -> ConveyorBeltBox:
        """Build a ConveyorBeltBox matching this synthetic belt specification."""
        t_world_belt = np.eye(4, dtype=np.float64)
        t_world_belt[:3, :3] = self.rotation
        t_world_belt[:3, 3] = np.array(
            [
                float(self.center_world[0]),
                float(self.center_world[1]),
                float(self.top_z) - 0.5 * float(self.thickness),
            ],
            dtype=np.float64,
        )
        return ConveyorBeltBox(
            T_world_belt=t_world_belt,
            size_xyz=(float(self.length), float(self.width), float(self.thickness)),
            top_z_world=float(self.top_z),
            belt_travel_axis=[
                float(self.rotation[0, 0]),
                float(self.rotation[1, 0]),
                0.0,
            ],
            belt_speed_mps=0.10,
            inlier_count=int(inlier_count),
        )


def _sample_box_surface(
    center: Tuple[float, float, float],
    size: Tuple[float, float, float],
    step: float = 0.015,
) -> np.ndarray:
    """Sample a uniform 3D surface grid on an axis-aligned box."""
    cx, cy, cz = center
    sx, sy, sz = size
    nx = max(2, int(math.ceil(sx / step)) + 1)
    ny = max(2, int(math.ceil(sy / step)) + 1)
    nz = max(2, int(math.ceil(sz / step)) + 1)
    xs = np.linspace(cx - 0.5 * sx, cx + 0.5 * sx, nx)
    ys = np.linspace(cy - 0.5 * sy, cy + 0.5 * sy, ny)
    zs = np.linspace(cz - 0.5 * sz, cz + 0.5 * sz, nz)

    faces = []
    for z in (zs[0], zs[-1]):
        xx, yy = np.meshgrid(xs, ys)
        faces.append(np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, z)]))
    for y in (ys[0], ys[-1]):
        xx, zz = np.meshgrid(xs, zs)
        faces.append(np.column_stack([xx.ravel(), np.full(xx.size, y), zz.ravel()]))
    for x in (xs[0], xs[-1]):
        yy, zz = np.meshgrid(ys, zs)
        faces.append(np.column_stack([np.full(yy.size, x), yy.ravel(), zz.ravel()]))
    return np.vstack(faces).astype(np.float64)


def _sample_cylinder_surface(
    center: Tuple[float, float, float],
    size: Tuple[float, float, float],
    step: float = 0.008,
) -> np.ndarray:
    """Sample a uniform 3D surface grid on an upright cylinder."""
    cx, cy, cz = center
    rx = 0.5 * float(size[0])
    ry = 0.5 * float(size[1])
    sz = float(size[2])
    r = 0.5 * (rx + ry)
    n_radial = max(8, int(math.ceil(2.0 * r / step)) + 1)
    xs = np.linspace(-r, r, n_radial)
    ys = np.linspace(-r, r, n_radial)
    xx, yy = np.meshgrid(xs, ys)
    disk_mask = (xx.ravel() ** 2 + yy.ravel() ** 2) <= (r + 1e-9) ** 2
    dx = xx.ravel()[disk_mask]
    dy = yy.ravel()[disk_mask]
    parts = [
        np.column_stack([cx + dx, cy + dy, np.full(len(dx), cz - 0.5 * sz)]),
        np.column_stack([cx + dx, cy + dy, np.full(len(dx), cz + 0.5 * sz)]),
    ]
    n_theta = max(16, int(math.ceil(2.0 * math.pi * r / step)))
    n_z = max(3, int(math.ceil(sz / step)) + 1)
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    zs = np.linspace(cz - 0.5 * sz, cz + 0.5 * sz, n_z)
    tt, zz = np.meshgrid(thetas, zs)
    parts.append(
        np.column_stack(
            [
                cx + r * np.cos(tt.ravel()),
                cy + r * np.sin(tt.ravel()),
                zz.ravel(),
            ]
        )
    )
    return np.vstack(parts).astype(np.float64)


def _sample_item_surface(
    item_shape: str,
    size_xyz: Tuple[float, float, float],
    step: float,
) -> np.ndarray:
    """Sample item local surface points centered at (0, 0, 0)."""
    if item_shape == "cylinder":
        return _sample_cylinder_surface((0.0, 0.0, 0.0), size_xyz, step=step)
    return _sample_box_surface((0.0, 0.0, 0.0), size_xyz, step=step)


def _intact_item_mask(
    local_pts: np.ndarray,
    size_xyz: Tuple[float, float, float],
    dropout_mode: Optional[str],
) -> np.ndarray:
    """Return boolean mask of item points whose depth/LiDAR returns are intact."""
    if dropout_mode is None:
        return np.ones((len(local_pts),), dtype=bool)
    r = 0.25 * (float(size_xyz[0]) + float(size_xyz[1]))
    h = float(size_xyz[2])
    dropped = (
        (local_pts[:, 0] > 0.0)
        | (np.hypot(local_pts[:, 0], local_pts[:, 1]) < 0.65 * r)
    ) & (local_pts[:, 2] > -0.5 * h + 0.005)
    return np.asarray(~dropped, dtype=bool)


def _collapse_dropped_item_points(
    local_pts: np.ndarray,
    intact_mask: np.ndarray,
    size_xyz: Tuple[float, float, float],
) -> np.ndarray:
    """Clamp dropped item points above belt_z_margin_m but below collapse_ratio * h."""
    h = float(size_xyz[2])
    collapsed_height_m = min(0.50 * h, max(0.022, 0.45 * h))
    collapsed_pts = np.array(local_pts[~intact_mask], dtype=np.float64, copy=True)
    collapsed_pts[:, 2] = np.minimum(collapsed_pts[:, 2], -0.5 * h + collapsed_height_m)
    return collapsed_pts


def build_volumetric_conveyor_obstacles(
    belt: SyntheticBeltSpec,
    *,
    cabinet_center: Tuple[float, float, float] = (1.55, -0.75, 0.48),
) -> Dict[str, np.ndarray]:
    """Generate volumetric 3D frame, rails, gantry, crossbar, and cabinet points."""
    r_belt = belt.rotation
    belt_center_world = belt.center_world
    belt_length = belt.length
    belt_width = belt.width
    belt_top_z = belt.top_z

    rail_y = 0.5 * belt_width + 0.04
    rails_local = np.vstack(
        [
            _sample_box_surface((0.0, rail_y, 0.055), (belt_length, 0.03, 0.07)),
            _sample_box_surface((0.0, -rail_y, 0.055), (belt_length, 0.03, 0.07)),
        ]
    )
    rails_world = (rails_local @ r_belt.T + belt_center_world).astype(np.float32)

    leg_parts = []
    leg_z_center = -0.5 * belt_top_z + 0.02
    leg_height = max(0.20, belt_top_z - 0.08)
    for sx in (-0.5 * belt_length + 0.08, 0.5 * belt_length - 0.08):
        for sy in (-rail_y, rail_y):
            leg_parts.append(
                _sample_box_surface((sx, sy, leg_z_center), (0.04, 0.04, leg_height))
            )
    legs_world = (np.vstack(leg_parts) @ r_belt.T + belt_center_world).astype(
        np.float32
    )

    gantry_height = 1.65 - belt_top_z
    gantry_z_center = 0.5 * gantry_height + 0.05
    posts_local = np.vstack(
        [
            _sample_box_surface(
                (0.0, rail_y, gantry_z_center), (0.04, 0.04, gantry_height)
            ),
            _sample_box_surface(
                (0.0, -rail_y, gantry_z_center), (0.04, 0.04, gantry_height)
            ),
        ]
    )
    posts_world = (posts_local @ r_belt.T + belt_center_world).astype(np.float32)

    crossbar_local = _sample_box_surface(
        (0.0, 0.0, 1.65 - belt_top_z), (0.05, belt_width + 0.12, 0.05)
    )
    crossbar_world = (crossbar_local @ r_belt.T + belt_center_world).astype(np.float32)

    cabinet_world = _sample_box_surface(
        cabinet_center, (0.35, 0.35, 0.85), step=0.025
    ).astype(np.float32)

    return {
        "rails": rails_world,
        "legs": legs_world,
        "posts": posts_world,
        "crossbar": crossbar_world,
        "cabinet": cabinet_world,
    }


def _make_tf(rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = trans
    return mat


def _invert_tf(mat: np.ndarray) -> np.ndarray:
    inv = np.eye(4, dtype=np.float64)
    rot_t = mat[:3, :3].T
    inv[:3, :3] = rot_t
    inv[:3, 3] = -rot_t @ mat[:3, 3]
    return inv


def _transform_points(pts: np.ndarray, mat: np.ndarray) -> np.ndarray:
    return (pts @ mat[:3, :3].T + mat[:3, 3]).astype(np.float32)


def _parse_urdf_specs(urdf_path: Path) -> List[UrdfJointSpec]:
    root = ET.parse(urdf_path).getroot()
    specs: List[UrdfJointSpec] = []
    for joint_el in root.findall("joint"):
        parent_el = joint_el.find("parent")
        child_el = joint_el.find("child")
        if parent_el is None or child_el is None:
            continue
        origin_el = joint_el.find("origin")
        axis_el = joint_el.find("axis")
        xyz = (0.0, 0.0, 0.0)
        rpy = (0.0, 0.0, 0.0)
        if origin_el is not None:
            if "xyz" in origin_el.attrib:
                vals = [float(v) for v in origin_el.attrib["xyz"].split()]
                xyz = (vals[0], vals[1], vals[2])
            if "rpy" in origin_el.attrib:
                vals = [float(v) for v in origin_el.attrib["rpy"].split()]
                rpy = (vals[0], vals[1], vals[2])
        axis = (0.0, 0.0, 1.0)
        if axis_el is not None and "xyz" in axis_el.attrib:
            vals = [float(v) for v in axis_el.attrib["xyz"].split()]
            axis = (vals[0], vals[1], vals[2])
        specs.append(
            UrdfJointSpec(
                name=joint_el.attrib["name"],
                parent=parent_el.attrib["link"],
                child=child_el.attrib["link"],
                joint_type=joint_el.attrib.get("type", "fixed"),
                xyz=xyz,
                rpy=rpy,
                axis=axis,
            )
        )
    return specs


def _urdf_fk(
    urdf_path: Optional[Path], joint_positions: Dict[str, float]
) -> Dict[str, np.ndarray]:
    """Compute link transforms in pelvis frame from URDF XML or built-in table."""
    if urdf_path is not None and urdf_path.is_file():
        specs = _parse_urdf_specs(urdf_path)
    else:
        specs = list(BUILTIN_G1_JOINTS)

    specs_by_parent: Dict[str, List[UrdfJointSpec]] = {}
    for spec in specs:
        specs_by_parent.setdefault(spec.parent, []).append(spec)

    transforms: Dict[str, np.ndarray] = {"pelvis": np.eye(4, dtype=np.float64)}
    stack = ["pelvis"]
    while stack:
        parent = stack.pop()
        parent_tf = transforms[parent]
        for spec in specs_by_parent.get(parent, []):
            r_origin = Rotation.from_euler("xyz", spec.rpy).as_matrix()
            t_origin = _make_tf(r_origin, np.asarray(spec.xyz, dtype=np.float64))

            if spec.joint_type in ("revolute", "continuous"):
                axis = np.asarray(spec.axis, dtype=np.float64)
                norm = float(np.linalg.norm(axis))
                if norm > 0.0:
                    axis = axis / norm
                angle = float(joint_positions.get(spec.name, 0.0))
                r_motion = Rotation.from_rotvec(axis * angle).as_matrix()
                t_motion = _make_tf(r_motion, np.zeros(3, dtype=np.float64))
            else:
                t_motion = np.eye(4, dtype=np.float64)

            transforms[spec.child] = parent_tf @ t_origin @ t_motion
            stack.append(spec.child)
    return transforms


def _belt_rotation_matrix(
    belt_yaw_deg: float,
    belt_tilt_pitch_deg: float = 0.0,
    belt_tilt_roll_deg: float = 0.0,
) -> np.ndarray:
    """Compute belt-to-world 3x3 rotation matrix from yaw and optional pitch/roll."""
    if belt_tilt_pitch_deg != 0.0 or belt_tilt_roll_deg != 0.0:
        return np.asarray(
            Rotation.from_euler(
                "ZYX",
                [belt_yaw_deg, belt_tilt_pitch_deg, belt_tilt_roll_deg],
                degrees=True,
            ).as_matrix(),
            dtype=np.float64,
        )
    return np.asarray(
        Rotation.from_euler("z", math.radians(belt_yaw_deg)).as_matrix(),
        dtype=np.float64,
    )


def _build_synthetic_raw_capture(
    output_dir: Path,
    *,
    mode: str = "static",
    scene_name: str = "synthetic_conveyor",
    item_name: Optional[str] = None,
    item_center_belt_xy: Tuple[float, float] = (0.0, 0.0),
    item_size_xyz: Optional[Tuple[float, float, float]] = None,
    item_rgb: Tuple[int, int, int] = (230, 95, 35),
    item_shape: str = "box",
    item_yaw_deg: float = 0.0,
    item_depth_dropout_mode: Optional[str] = None,
    extra_belt_rgb_patch: bool = False,
    cast_shadow_offset_belt_xy: Optional[Tuple[float, float]] = None,
    cast_shadow_size_xy: Tuple[float, float] = (0.09, 0.08),
    cast_shadow_rgb: Optional[Tuple[int, int, int]] = None,
    include_stray_noise: bool = False,
    pelvis_pitch_deg: float = 2.5,
    pelvis_roll_deg: float = -1.5,
    pelvis_yaw_deg: float = 0.0,
    belt_center_xy: Tuple[float, float] = (0.65, 0.05),
    belt_top_z: float = 0.82,
    belt_length: float = 1.20,
    belt_width: float = 0.45,
    belt_yaw_deg: float = 78.0,
    belt_tilt_pitch_deg: float = 0.0,
    belt_tilt_roll_deg: float = 0.0,
    belt_rgb: Tuple[int, int, int] = (30, 140, 220),
    dense_belt_rgbd: bool = False,
    rgbd_perturbation_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    rgbd_perturbation_rpy_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    include_self_returns: bool = True,
    include_obstacles: bool = True,
    volumetric_obstacles: bool = False,
    imu_gravity_override: Optional[Tuple[float, float, float]] = None,
    urdf_path: Optional[Path] = None,
    seed: int = 123,
) -> Tuple[Path, SyntheticGroundTruth, Optional[np.ndarray]]:
    """Generate a synthetic raw_capture bundle matching extract_capture output."""
    rng = np.random.default_rng(seed)
    out = Path(output_dir)
    (out / "lidar").mkdir(parents=True, exist_ok=True)
    (out / "rgbd").mkdir(parents=True, exist_ok=True)
    (out / "imu").mkdir(parents=True, exist_ok=True)

    # Slight standing arm bend + zero legs (legs stand upright on Z=0).
    joint_positions: Dict[str, float] = {
        "left_hip_pitch_joint": 0.0,
        "left_hip_roll_joint": 0.0,
        "left_hip_yaw_joint": 0.0,
        "left_knee_joint": 0.0,
        "left_ankle_pitch_joint": 0.0,
        "left_ankle_roll_joint": 0.0,
        "right_hip_pitch_joint": 0.0,
        "right_hip_roll_joint": 0.0,
        "right_hip_yaw_joint": 0.0,
        "right_knee_joint": 0.0,
        "right_ankle_pitch_joint": 0.0,
        "right_ankle_roll_joint": 0.0,
        "waist_yaw_joint": 0.0,
        "waist_roll_joint": 0.0,
        "waist_pitch_joint": 0.0,
        "left_shoulder_pitch_joint": 0.15,
        "left_shoulder_roll_joint": 0.25,
        "left_shoulder_yaw_joint": 0.0,
        "left_elbow_joint": 0.45,
        "left_wrist_roll_joint": 0.0,
        "left_wrist_pitch_joint": 0.0,
        "left_wrist_yaw_joint": 0.0,
        "right_shoulder_pitch_joint": 0.15,
        "right_shoulder_roll_joint": -0.25,
        "right_shoulder_yaw_joint": 0.0,
        "right_elbow_joint": 0.45,
        "right_wrist_roll_joint": 0.0,
        "right_wrist_pitch_joint": 0.0,
        "right_wrist_yaw_joint": 0.0,
    }

    effective_urdf = urdf_path if urdf_path is not None else DEFAULT_URDF_PATH
    link_tfs = _urdf_fk(effective_urdf, joint_positions)

    # Orient pelvis with slight pitch/roll and place feet soles at Z_world = 0.
    r_wp = Rotation.from_euler(
        "ZYX", [pelvis_yaw_deg, pelvis_pitch_deg, pelvis_roll_deg], degrees=True
    ).as_matrix()
    sole_offset = np.array([0.0, 0.0, -0.035], dtype=np.float64)
    l_sole_pelvis = link_tfs["left_ankle_roll_link"][:3, :3] @ sole_offset + (
        link_tfs["left_ankle_roll_link"][:3, 3]
    )
    r_sole_pelvis = link_tfs["right_ankle_roll_link"][:3, :3] @ sole_offset + (
        link_tfs["right_ankle_roll_link"][:3, 3]
    )
    mean_sole_z_rot = 0.5 * ((r_wp @ l_sole_pelvis)[2] + (r_wp @ r_sole_pelvis)[2])
    pelvis_z_world = float(-mean_sole_z_rot)
    t_world_pelvis = _make_tf(
        r_wp, np.array([0.0, 0.0, pelvis_z_world], dtype=np.float64)
    )
    t_pelvis_world = _invert_tf(t_world_pelvis)

    # 1. Floor points in world (dense grid + minor 1mm noise, Z=0).
    fx = np.linspace(-1.0, 2.2, 55)
    fy = np.linspace(-1.4, 1.4, 50)
    fxx, fyy = np.meshgrid(fx, fy)
    floor_world = np.column_stack(
        [
            fxx.ravel(),
            fyy.ravel(),
            rng.normal(0.0, 0.001, size=fxx.size),
        ]
    ).astype(np.float32)

    # 2. Rotated conveyor belt top surface in world.
    r_belt = _belt_rotation_matrix(
        belt_yaw_deg, belt_tilt_pitch_deg, belt_tilt_roll_deg
    )
    bx = np.linspace(-belt_length / 2.0, belt_length / 2.0, 60)
    by = np.linspace(-belt_width / 2.0, belt_width / 2.0, 30)
    bxx, byy = np.meshgrid(bx, by)
    belt_local = np.column_stack(
        [
            bxx.ravel(),
            byy.ravel(),
            rng.normal(0.0, 0.001, size=bxx.size),
        ]
    )
    belt_center_world = np.array(
        [belt_center_xy[0], belt_center_xy[1], belt_top_z], dtype=np.float64
    )
    belt_world = (belt_local @ r_belt.T + belt_center_world).astype(np.float32)

    world_clouds = [floor_world, belt_world]
    crossbar_pts_world: Optional[np.ndarray] = None
    rail_pts_world: Optional[np.ndarray] = None
    cabinet_pts_world: Optional[np.ndarray] = None

    if include_obstacles and volumetric_obstacles:
        belt_spec = SyntheticBeltSpec(
            center_world=belt_center_world,
            length=belt_length,
            width=belt_width,
            top_z=belt_top_z,
            rotation=r_belt,
        )
        vol_parts = build_volumetric_conveyor_obstacles(belt_spec)
        rail_pts_world = vol_parts["rails"]
        crossbar_pts_world = vol_parts["crossbar"]
        cabinet_pts_world = vol_parts["cabinet"]
        world_clouds.extend(
            [
                vol_parts["rails"],
                vol_parts["legs"],
                vol_parts["posts"],
                vol_parts["crossbar"],
                vol_parts["cabinet"],
            ]
        )
    elif include_obstacles:
        # Side rails (+Y / -Y edges of belt, raised slightly above belt top).
        rx = np.linspace(-belt_length / 2.0, belt_length / 2.0, 30)
        rz_rail = np.linspace(0.01, 0.08, 6)
        rxx, rzz = np.meshgrid(rx, rz_rail)
        rail_list = []
        for sign in (-1.0, 1.0):
            rail_local = np.column_stack(
                [
                    rxx.ravel(),
                    np.full(rxx.size, sign * (belt_width / 2.0 + 0.03)),
                    rzz.ravel(),
                ]
            )
            rail_w = (rail_local @ r_belt.T + belt_center_world).astype(np.float32)
            rail_list.append(rail_w)
            world_clouds.append(rail_w)
        rail_pts_world = np.vstack(rail_list)
        # Support legs under belt corners.
        lz = np.linspace(0.05, belt_top_z - 0.05, 16)
        for sx in (-belt_length / 2.0 + 0.06, belt_length / 2.0 - 0.06):
            for sy in (-belt_width / 2.0 - 0.02, belt_width / 2.0 + 0.02):
                leg_local = np.column_stack(
                    [np.full_like(lz, sx), np.full_like(lz, sy), lz - belt_top_z]
                )
                world_clouds.append(
                    (leg_local @ r_belt.T + belt_center_world).astype(np.float32)
                )
        # Overhead crossbar well above belt (z=1.65 m).
        ox = np.linspace(-0.5, 0.5, 25)
        oy = np.linspace(-0.03, 0.03, 4)
        oxx, oyy = np.meshgrid(ox, oy)
        crossbar_local = np.column_stack(
            [oxx.ravel(), oyy.ravel(), np.full(oxx.size, 1.65 - belt_top_z)]
        )
        crossbar_pts_world = (crossbar_local @ r_belt.T + belt_center_world).astype(
            np.float32
        )
        world_clouds.append(crossbar_pts_world)

    item_center_world: Optional[np.ndarray] = None
    item_world_pts: Optional[np.ndarray] = None
    r_item_belt = Rotation.from_euler("z", item_yaw_deg, degrees=True).as_matrix()
    r_item_world = r_belt @ r_item_belt
    if item_size_xyz is not None:
        item_local_raw = _sample_item_surface(item_shape, item_size_xyz, step=0.008)
        intact_lidar = _intact_item_mask(
            item_local_raw, item_size_xyz, item_depth_dropout_mode
        )
        if item_depth_dropout_mode == "partial_depth_collapse" and not np.all(
            intact_lidar
        ):
            item_local = np.vstack(
                [
                    item_local_raw[intact_lidar],
                    _collapse_dropped_item_points(
                        item_local_raw, intact_lidar, item_size_xyz
                    ),
                ]
            )
        else:
            item_local = item_local_raw[intact_lidar]
        item_center_local_belt = np.array(
            [
                float(item_center_belt_xy[0]),
                float(item_center_belt_xy[1]),
                0.5 * float(item_size_xyz[2]),
            ],
            dtype=np.float64,
        )
        item_center_world = belt_center_world + r_belt @ item_center_local_belt
        item_world_pts = (item_local @ r_item_world.T + item_center_world).astype(
            np.float32
        )
        world_clouds.append(item_world_pts)

    if include_stray_noise:
        stray_local = np.array(
            [
                [0.35, 0.12, 0.25],
                [0.36, 0.12, 0.25],
                [0.35, 0.13, 0.25],
                [0.35, 0.12, 0.26],
                [-0.35, -0.10, 0.18],
            ],
            dtype=np.float64,
        )
        world_clouds.append(
            (stray_local @ r_belt.T + belt_center_world).astype(np.float32)
        )

    lidar_env_pelvis = _transform_points(
        np.concatenate(world_clouds, axis=0), t_pelvis_world
    )

    # 3. G1 self-returns in pelvis frame (shoulders + torso + elbows).
    shoulder_pts_list = []
    torso_arm_pts_list = []
    if include_self_returns:
        for link_name in ("left_shoulder_roll_link", "right_shoulder_roll_link"):
            tf = link_tfs[link_name]
            offsets = rng.uniform(-0.025, 0.025, size=(60, 3))
            shoulder_pts_list.append(_transform_points(offsets, tf))
        for link_name in ("torso_link", "left_elbow_link", "right_elbow_link"):
            tf = link_tfs[link_name]
            center = np.array([0.02, 0.0, 0.12 if link_name == "torso_link" else 0.0])
            offsets = center + rng.uniform(-0.025, 0.025, size=(40, 3))
            torso_arm_pts_list.append(_transform_points(offsets, tf))

    shoulder_pts = (
        np.concatenate(shoulder_pts_list, axis=0)
        if shoulder_pts_list
        else np.empty((0, 3), dtype=np.float32)
    )
    torso_arm_pts = (
        np.concatenate(torso_arm_pts_list, axis=0)
        if torso_arm_pts_list
        else np.empty((0, 3), dtype=np.float32)
    )

    all_lidar_pelvis = np.concatenate(
        [lidar_env_pelvis, shoulder_pts, torso_arm_pts], axis=0
    ).astype(np.float32)
    np.save(out / "lidar" / "points_pelvis.npy", all_lidar_pelvis)

    # 4. Synthetic D435i RGB-D frame(s) viewing the belt.
    # Optical frame relative to d435_link:
    # +Z_opt = +X_link, +X_opt = -Y_link, +Y_opt = -Z_link
    r_link_opt = np.array(
        [
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    t_link_opt = _make_tf(r_link_opt, np.zeros(3, dtype=np.float64))
    t_pelvis_d435_link = link_tfs["d435_link"]
    t_pelvis_cam_true = t_pelvis_d435_link @ t_link_opt
    t_cam_true_world = _invert_tf(t_pelvis_cam_true) @ t_pelvis_world

    # Small perturbation applied to recorded T_pelvis_camera to test ICP alignment.
    r_pert = Rotation.from_euler(
        "xyz", rgbd_perturbation_rpy_deg, degrees=True
    ).as_matrix()
    t_pert = _make_tf(r_pert, np.array(rgbd_perturbation_xyz, dtype=np.float64))
    t_pelvis_cam_recorded = t_pert @ t_pelvis_cam_true

    width, height = 848, 480
    fx_c, fy_c, cx_c, cy_c = 610.0, 610.0, 424.0, 240.0
    rgb_img = np.full((height, width, 3), 180, dtype=np.uint8)
    depth_m = np.zeros((height, width), dtype=np.float32)

    # Dense belt grid + side rails for crisp RGB-D back-projection & ICP coverage.
    nx_belt_d, ny_belt_d = (300, 115) if dense_belt_rgbd else (90, 45)
    bx_d = np.linspace(-belt_length / 2.0, belt_length / 2.0, nx_belt_d)
    by_d = np.linspace(-belt_width / 2.0, belt_width / 2.0, ny_belt_d)
    bxx_d, byy_d = np.meshgrid(bx_d, by_d)
    belt_dense_local = np.column_stack(
        [bxx_d.ravel(), byy_d.ravel(), np.zeros(bxx_d.size)]
    )
    belt_dense_world = (belt_dense_local @ r_belt.T + belt_center_world).astype(
        np.float64
    )
    rgbd_world_parts = [belt_dense_world]
    rgbd_color_parts = [
        np.tile(np.array(belt_rgb, dtype=np.uint8), (len(belt_dense_world), 1))
    ]
    if include_obstacles:
        rx_d = np.linspace(-belt_length / 2.0, belt_length / 2.0, 50)
        rz_d = np.linspace(0.01, 0.08, 10)
        rxx_d, rzz_d = np.meshgrid(rx_d, rz_d)
        for sign in (-1.0, 1.0):
            rail_d_local = np.column_stack(
                [
                    rxx_d.ravel(),
                    np.full(rxx_d.size, sign * (belt_width / 2.0 + 0.03)),
                    rzz_d.ravel(),
                ]
            )
            rail_d_world = (rail_d_local @ r_belt.T + belt_center_world).astype(
                np.float64
            )
            rgbd_world_parts.append(rail_d_world)
            rgbd_color_parts.append(
                np.tile(np.array([90, 90, 95], dtype=np.uint8), (len(rail_d_world), 1))
            )

    if extra_belt_rgb_patch:
        px = np.linspace(-0.42, -0.28, 35)
        py = np.linspace(0.05, 0.16, 30)
        pxx, pyy = np.meshgrid(px, py)
        patch_local = np.column_stack(
            [pxx.ravel(), pyy.ravel(), np.full(pxx.size, 0.001)]
        )
        patch_world = (patch_local @ r_belt.T + belt_center_world).astype(np.float64)
        rgbd_world_parts.append(patch_world)
        rgbd_color_parts.append(
            np.tile(np.array([220, 40, 200], dtype=np.uint8), (len(patch_world), 1))
        )

    if cast_shadow_offset_belt_xy is not None:
        sx_sh, sy_sh = cast_shadow_size_xy
        nx_sh = max(8, int(math.ceil(float(sx_sh) / 0.003)) + 1)
        ny_sh = max(8, int(math.ceil(float(sy_sh) / 0.003)) + 1)
        sh_x = np.linspace(
            float(cast_shadow_offset_belt_xy[0]) - 0.5 * float(sx_sh),
            float(cast_shadow_offset_belt_xy[0]) + 0.5 * float(sx_sh),
            nx_sh,
        )
        sh_y = np.linspace(
            float(cast_shadow_offset_belt_xy[1]) - 0.5 * float(sy_sh),
            float(cast_shadow_offset_belt_xy[1]) + 0.5 * float(sy_sh),
            ny_sh,
        )
        sxx, syy = np.meshgrid(sh_x, sh_y)
        shadow_local = np.column_stack(
            [sxx.ravel(), syy.ravel(), np.full(sxx.size, 0.001)]
        )
        shadow_world = (shadow_local @ r_belt.T + belt_center_world).astype(np.float64)
        shadow_rgb = (
            cast_shadow_rgb
            if cast_shadow_rgb is not None
            else tuple(int(round(0.5 * c)) for c in belt_rgb)
        )
        rgbd_world_parts.append(shadow_world)
        rgbd_color_parts.append(
            np.tile(np.array(shadow_rgb, dtype=np.uint8), (len(shadow_world), 1))
        )

    dropped_dense_world: Optional[np.ndarray] = None
    if item_world_pts is not None and item_size_xyz is not None:
        item_dense_raw = _sample_item_surface(item_shape, item_size_xyz, step=0.004)
        intact_dense = _intact_item_mask(
            item_dense_raw, item_size_xyz, item_depth_dropout_mode
        )
        item_dense_local = item_dense_raw[intact_dense]
        assert item_center_world is not None
        item_dense_world = (
            item_dense_local @ r_item_world.T + item_center_world
        ).astype(np.float64)
        rgbd_world_parts.append(item_dense_world)
        rgbd_color_parts.append(
            np.tile(np.array(item_rgb, dtype=np.uint8), (len(item_dense_world), 1))
        )
        if item_depth_dropout_mode == "partial_depth_collapse" and not np.all(
            intact_dense
        ):
            collapsed_dense_local = _collapse_dropped_item_points(
                item_dense_raw, intact_dense, item_size_xyz
            )
            collapsed_dense_world = (
                collapsed_dense_local @ r_item_world.T + item_center_world
            ).astype(np.float64)
            rgbd_world_parts.append(collapsed_dense_world)
            rgbd_color_parts.append(
                np.tile(
                    np.array(item_rgb, dtype=np.uint8),
                    (len(collapsed_dense_world), 1),
                )
            )
        if not np.all(intact_dense):
            dropped_dense_world = (
                item_dense_raw[~intact_dense] @ r_item_world.T + item_center_world
            ).astype(np.float64)

    rgbd_pts_world = np.concatenate(rgbd_world_parts, axis=0)
    rgbd_cols_arr = np.concatenate(rgbd_color_parts, axis=0)

    def _splat_to_rgbd(
        pts_world: np.ndarray,
        cols_arr: Optional[np.ndarray],
        *,
        fixed_rgb: Optional[np.ndarray] = None,
        clear_depth: bool = False,
    ) -> None:
        pts_cam = _transform_points(pts_world, t_cam_true_world).astype(np.float64)
        in_front = pts_cam[:, 2] > 0.15
        pts_cam = pts_cam[in_front]
        u = np.rint(fx_c * (pts_cam[:, 0] / pts_cam[:, 2]) + cx_c).astype(np.int64)
        v = np.rint(fy_c * (pts_cam[:, 1] / pts_cam[:, 2]) + cy_c).astype(np.int64)
        valid = (u >= 1) & (u < width - 1) & (v >= 1) & (v < height - 1)
        if cols_arr is not None:
            cols_valid = cols_arr[in_front][valid]
        else:
            assert fixed_rgb is not None
            cols_valid = np.tile(fixed_rgb, (int(np.sum(valid)), 1))
        for ui, vi, zi, col_i in zip(u[valid], v[valid], pts_cam[valid, 2], cols_valid):
            for dv in (-1, 0, 1):
                for du in (-1, 0, 1):
                    cur = depth_m[vi + dv, ui + du]
                    if cur == 0.0 or zi < cur:
                        rgb_img[vi + dv, ui + du] = col_i
                        if clear_depth:
                            depth_m[vi + dv, ui + du] = 0.0
                        elif fixed_rgb is None:
                            depth_m[vi + dv, ui + du] = float(zi)

    _splat_to_rgbd(rgbd_pts_world, rgbd_cols_arr)
    if dropped_dense_world is not None and len(dropped_dense_world) > 0:
        _splat_to_rgbd(
            dropped_dense_world,
            None,
            fixed_rgb=np.array(item_rgb, dtype=np.uint8),
            clear_depth=(item_depth_dropout_mode == "interior_dropout"),
        )

    # Also inject a few self-returns very close to the camera (<0.25m or shoulder area).
    np.savez(
        out / "rgbd" / "frame_0000.npz",
        rgb=rgb_img,
        depth_m=depth_m,
        T_pelvis_camera=t_pelvis_cam_recorded,
        color_stamp_ns=np.int64(1_700_000_000_000_000_000),
        depth_stamp_ns=np.int64(1_700_000_000_000_000_000),
    )

    # 5. IMU gravity direction in pelvis (extract_capture convention: downward vector).
    if imu_gravity_override is not None:
        g_vec = np.array(imu_gravity_override, dtype=np.float64)
        g_vec = g_vec / np.linalg.norm(g_vec)
    else:
        g_vec = -(r_wp.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64))
    accel_pelvis = -9.81 * g_vec
    np.savez(
        out / "imu" / "samples.npz",
        timestamps_ns=np.array([1_700_000_000_000_000_000], dtype=np.int64),
        linear_acceleration_sensor=accel_pelvis.reshape(1, 3),
        linear_acceleration_pelvis=accel_pelvis.reshape(1, 3),
        angular_velocity_sensor=np.zeros((1, 3), dtype=np.float64),
    )

    # 6. metadata.yaml matching extract_capture.py contract.
    kinematic_transforms = {
        frame: link_tfs[frame].tolist()
        for frame in (
            "left_ankle_roll_link",
            "right_ankle_roll_link",
            "left_ankle_pitch_link",
            "right_ankle_pitch_link",
            "torso_link",
            "d435_link",
            "mid360_link",
        )
        if frame in link_tfs
    }
    kinematic_transforms["d435_color_optical_frame"] = t_pelvis_cam_recorded.tolist()

    joint_names = list(joint_positions.keys())
    median_positions = [float(joint_positions[name]) for name in joint_names]

    metadata = {
        "schema_version": 1,
        "mode": mode,
        "scene_name": scene_name,
        "item_name": item_name,
        "root_frame": "pelvis",
        "depth_source": "aligned",
        "camera_intrinsics": {
            "color": {
                "width": width,
                "height": height,
                "fx": fx_c,
                "fy": fy_c,
                "cx": cx_c,
                "cy": cy_c,
                "K": [fx_c, 0.0, cx_c, 0.0, fy_c, cy_c, 0.0, 0.0, 1.0],
                "D": [0.0, 0.0, 0.0, 0.0, 0.0],
                "distortion_model": "plumb_bob",
                "frame_id": "d435_color_optical_frame",
            }
        },
        "kinematic_transforms": kinematic_transforms,
        "joint_states": {
            "sample_count": 5,
            "names": joint_names,
            "median_positions": median_positions,
            "positions_by_name": dict(zip(joint_names, median_positions)),
        },
        "imu_summary": {
            "sample_count": 1,
            "mean_linear_accel_pelvis": accel_pelvis.tolist(),
            "gravity_direction_pelvis": g_vec.tolist(),
        },
        "lidar_summary": {
            "frame_count": 1,
            "point_count": int(len(all_lidar_pelvis)),
            "has_intensity": False,
        },
        "rgbd_summary": {
            "frame_count": 1,
            "aligned_depth_msg_count": 1,
            "raw_depth_msg_count": 0,
        },
        "tf_diagnostics": {
            "tf_clamped_count": 0,
            "skipped_tf_frames": [],
        },
    }
    with open(out / "metadata.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(metadata, handle, sort_keys=False)

    gt = SyntheticGroundTruth(
        T_world_pelvis=t_world_pelvis,
        belt_center_world=belt_center_world,
        belt_top_z_world=belt_top_z,
        belt_length_x=belt_length,
        belt_width_y=belt_width,
        belt_yaw_rad=math.radians(belt_yaw_deg),
        belt_rgb=belt_rgb,
        shoulder_self_return_points_pelvis=shoulder_pts,
        torso_arm_self_return_points_pelvis=torso_arm_pts,
        floor_points_world=floor_world,
        belt_points_world=belt_world,
        crossbar_points_world=crossbar_pts_world,
        side_rail_points_world=rail_pts_world,
        cabinet_points_world=cabinet_pts_world,
    )
    return out, gt, item_center_world


def create_synthetic_raw_capture(
    output_dir: Path,
    *,
    pelvis_pitch_deg: float = 2.5,
    pelvis_roll_deg: float = -1.5,
    pelvis_yaw_deg: float = 0.0,
    belt_center_xy: Tuple[float, float] = (0.65, 0.05),
    belt_top_z: float = 0.82,
    belt_length: float = 1.20,
    belt_width: float = 0.45,
    belt_yaw_deg: float = 78.0,
    belt_tilt_pitch_deg: float = 0.0,
    belt_tilt_roll_deg: float = 0.0,
    belt_rgb: Tuple[int, int, int] = (30, 140, 220),
    dense_belt_rgbd: bool = False,
    rgbd_perturbation_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    rgbd_perturbation_rpy_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    include_self_returns: bool = True,
    include_obstacles: bool = True,
    volumetric_obstacles: bool = False,
    imu_gravity_override: Optional[Tuple[float, float, float]] = None,
    urdf_path: Optional[Path] = None,
    seed: int = 123,
) -> Tuple[Path, SyntheticGroundTruth]:
    """Generate a synthetic raw_capture bundle matching extract_capture output."""
    out, gt, _ = _build_synthetic_raw_capture(
        output_dir,
        pelvis_pitch_deg=pelvis_pitch_deg,
        pelvis_roll_deg=pelvis_roll_deg,
        pelvis_yaw_deg=pelvis_yaw_deg,
        belt_center_xy=belt_center_xy,
        belt_top_z=belt_top_z,
        belt_length=belt_length,
        belt_width=belt_width,
        belt_yaw_deg=belt_yaw_deg,
        belt_tilt_pitch_deg=belt_tilt_pitch_deg,
        belt_tilt_roll_deg=belt_tilt_roll_deg,
        belt_rgb=belt_rgb,
        dense_belt_rgbd=dense_belt_rgbd,
        rgbd_perturbation_xyz=rgbd_perturbation_xyz,
        rgbd_perturbation_rpy_deg=rgbd_perturbation_rpy_deg,
        include_self_returns=include_self_returns,
        include_obstacles=include_obstacles,
        volumetric_obstacles=volumetric_obstacles,
        imu_gravity_override=imu_gravity_override,
        urdf_path=urdf_path,
        seed=seed,
    )
    return out, gt


def create_synthetic_item_raw_capture(
    output_dir: Path,
    *,
    item_name: str = "bread_roll",
    item_size_xyz: Tuple[float, float, float] = (0.14, 0.09, 0.07),
    item_offset_belt_xy: Tuple[float, float] = (0.0, 0.0),
    item_rgb: Tuple[int, int, int] = (230, 95, 35),
    item_shape: str = "box",
    item_yaw_deg: float = 0.0,
    item_depth_dropout_mode: Optional[str] = None,
    extra_belt_rgb_patch: bool = False,
    cast_shadow_offset_belt_xy: Optional[Tuple[float, float]] = None,
    cast_shadow_size_xy: Tuple[float, float] = (0.09, 0.08),
    cast_shadow_rgb: Optional[Tuple[int, int, int]] = None,
    include_stray_noise: bool = True,
    empty_item: bool = False,
    pelvis_pitch_deg: float = 2.5,
    pelvis_roll_deg: float = -1.5,
    pelvis_yaw_deg: float = 0.0,
    belt_center_xy: Tuple[float, float] = (0.65, 0.05),
    belt_top_z: float = 0.82,
    belt_length: float = 1.20,
    belt_width: float = 0.45,
    belt_yaw_deg: float = 78.0,
    belt_tilt_pitch_deg: float = 0.0,
    belt_tilt_roll_deg: float = 0.0,
    belt_rgb: Tuple[int, int, int] = (30, 140, 220),
    dense_belt_rgbd: bool = False,
    include_self_returns: bool = True,
    include_obstacles: bool = True,
    volumetric_obstacles: bool = True,
    urdf_path: Optional[Path] = None,
    seed: int = 456,
) -> Tuple[Path, SyntheticItemGroundTruth]:
    """Generate a synthetic item raw_capture bundle with an object on the belt."""
    out, gt, item_center_world = _build_synthetic_raw_capture(
        output_dir,
        mode="item",
        scene_name="synthetic_conveyor",
        item_name=item_name,
        item_center_belt_xy=item_offset_belt_xy,
        item_size_xyz=None if empty_item else item_size_xyz,
        item_rgb=item_rgb,
        item_shape=item_shape,
        item_yaw_deg=item_yaw_deg,
        item_depth_dropout_mode=item_depth_dropout_mode,
        extra_belt_rgb_patch=extra_belt_rgb_patch,
        cast_shadow_offset_belt_xy=cast_shadow_offset_belt_xy,
        cast_shadow_size_xy=cast_shadow_size_xy,
        cast_shadow_rgb=cast_shadow_rgb,
        include_stray_noise=include_stray_noise,
        pelvis_pitch_deg=pelvis_pitch_deg,
        pelvis_roll_deg=pelvis_roll_deg,
        pelvis_yaw_deg=pelvis_yaw_deg,
        belt_center_xy=belt_center_xy,
        belt_top_z=belt_top_z,
        belt_length=belt_length,
        belt_width=belt_width,
        belt_yaw_deg=belt_yaw_deg,
        belt_tilt_pitch_deg=belt_tilt_pitch_deg,
        belt_tilt_roll_deg=belt_tilt_roll_deg,
        belt_rgb=belt_rgb,
        dense_belt_rgbd=dense_belt_rgbd,
        include_self_returns=include_self_returns,
        include_obstacles=include_obstacles,
        volumetric_obstacles=volumetric_obstacles,
        urdf_path=urdf_path,
        seed=seed,
    )
    r_belt = _belt_rotation_matrix(
        belt_yaw_deg, belt_tilt_pitch_deg, belt_tilt_roll_deg
    )
    r_item = r_belt @ Rotation.from_euler("z", item_yaw_deg, degrees=True).as_matrix()
    resolved_center = (
        item_center_world
        if item_center_world is not None
        else np.array(
            [belt_center_xy[0], belt_center_xy[1], belt_top_z], dtype=np.float64
        )
    )
    item_gt = SyntheticItemGroundTruth(
        item_name=item_name,
        item_center_world=resolved_center,
        item_size_xyz=item_size_xyz,
        item_rotation_world=r_item,
        item_rgb=item_rgb,
        belt_top_z_world=belt_top_z,
        scene_ground_truth=gt,
    )
    return out, item_gt

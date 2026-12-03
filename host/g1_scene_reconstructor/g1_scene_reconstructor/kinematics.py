"""Pure-Python forward kinematics for the Unitree G1 29-DOF URDF."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

DEFAULT_URDF_REL_PATH = Path("assets/g1_description/g1_29dof_with_hand_rev_1_0.urdf")
DEFAULT_ANKLE_SOLE_OFFSET_Z = -0.035


@dataclass(frozen=True)
class UrdfJointSpec:
    """Kinematic specification for a single URDF joint."""

    name: str
    parent: str
    child: str
    joint_type: str
    xyz: Tuple[float, float, float]
    rpy: Tuple[float, float, float]
    axis: Tuple[float, float, float] = (0.0, 0.0, 1.0)


# Built-in fallback extracted from g1_29dof_with_hand_rev_1_0.urdf when the
# exported URDF asset directory is absent on the host.
BUILTIN_G1_JOINTS: Tuple[UrdfJointSpec, ...] = (
    UrdfJointSpec(
        "pelvis_contour_joint",
        "pelvis",
        "pelvis_contour_link",
        "fixed",
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
    ),
    # Legs
    UrdfJointSpec(
        "left_hip_pitch_joint",
        "pelvis",
        "left_hip_pitch_link",
        "revolute",
        (0.0, 0.064452, -0.1027),
        (0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
    ),
    UrdfJointSpec(
        "left_hip_roll_joint",
        "left_hip_pitch_link",
        "left_hip_roll_link",
        "revolute",
        (0.0, 0.052, -0.030465),
        (0.0, -0.1749, 0.0),
        (1.0, 0.0, 0.0),
    ),
    UrdfJointSpec(
        "left_hip_yaw_joint",
        "left_hip_roll_link",
        "left_hip_yaw_link",
        "revolute",
        (0.025001, 0.0, -0.12412),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
    ),
    UrdfJointSpec(
        "left_knee_joint",
        "left_hip_yaw_link",
        "left_knee_link",
        "revolute",
        (-0.078273, 0.0021489, -0.17734),
        (0.0, 0.1749, 0.0),
        (0.0, 1.0, 0.0),
    ),
    UrdfJointSpec(
        "left_ankle_pitch_joint",
        "left_knee_link",
        "left_ankle_pitch_link",
        "revolute",
        (0.0, -9.4445e-05, -0.30001),
        (0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
    ),
    UrdfJointSpec(
        "left_ankle_roll_joint",
        "left_ankle_pitch_link",
        "left_ankle_roll_link",
        "revolute",
        (0.0, 0.0, -0.017558),
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
    ),
    UrdfJointSpec(
        "right_hip_pitch_joint",
        "pelvis",
        "right_hip_pitch_link",
        "revolute",
        (0.0, -0.064452, -0.1027),
        (0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
    ),
    UrdfJointSpec(
        "right_hip_roll_joint",
        "right_hip_pitch_link",
        "right_hip_roll_link",
        "revolute",
        (0.0, -0.052, -0.030465),
        (0.0, -0.1749, 0.0),
        (1.0, 0.0, 0.0),
    ),
    UrdfJointSpec(
        "right_hip_yaw_joint",
        "right_hip_roll_link",
        "right_hip_yaw_link",
        "revolute",
        (0.025001, 0.0, -0.12412),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
    ),
    UrdfJointSpec(
        "right_knee_joint",
        "right_hip_yaw_link",
        "right_knee_link",
        "revolute",
        (-0.078273, -0.0021489, -0.17734),
        (0.0, 0.1749, 0.0),
        (0.0, 1.0, 0.0),
    ),
    UrdfJointSpec(
        "right_ankle_pitch_joint",
        "right_knee_link",
        "right_ankle_pitch_link",
        "revolute",
        (0.0, 9.4445e-05, -0.30001),
        (0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
    ),
    UrdfJointSpec(
        "right_ankle_roll_joint",
        "right_ankle_pitch_link",
        "right_ankle_roll_link",
        "revolute",
        (0.0, 0.0, -0.017558),
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
    ),
    # Waist & torso & sensors
    UrdfJointSpec(
        "waist_yaw_joint",
        "pelvis",
        "waist_yaw_link",
        "revolute",
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
    ),
    UrdfJointSpec(
        "waist_roll_joint",
        "waist_yaw_link",
        "waist_roll_link",
        "revolute",
        (-0.0039635, 0.0, 0.044),
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
    ),
    UrdfJointSpec(
        "waist_pitch_joint",
        "waist_roll_link",
        "torso_link",
        "revolute",
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
    ),
    UrdfJointSpec(
        "head_joint",
        "torso_link",
        "head_link",
        "fixed",
        (0.0039635, 0.0, -0.044),
        (0.0, 0.0, 0.0),
    ),
    UrdfJointSpec(
        "d435_joint",
        "torso_link",
        "d435_link",
        "fixed",
        (0.0576235, 0.01753, 0.42987),
        (0.0, 0.8307767239493009, 0.0),
    ),
    UrdfJointSpec(
        "mid360_joint",
        "torso_link",
        "mid360_link",
        "fixed",
        (0.0002835, 0.00003, 0.428434),
        (3.141592653589793, 0.05112069379091391, 0.0),
    ),
    # Left arm & palm
    UrdfJointSpec(
        "left_shoulder_pitch_joint",
        "torso_link",
        "left_shoulder_pitch_link",
        "revolute",
        (0.0039563, 0.10022, 0.24778),
        (0.27931, 5.4949e-05, -0.00019159),
        (0.0, 1.0, 0.0),
    ),
    UrdfJointSpec(
        "left_shoulder_roll_joint",
        "left_shoulder_pitch_link",
        "left_shoulder_roll_link",
        "revolute",
        (0.0, 0.038, -0.013831),
        (-0.27925, 0.0, 0.0),
        (1.0, 0.0, 0.0),
    ),
    UrdfJointSpec(
        "left_shoulder_yaw_joint",
        "left_shoulder_roll_link",
        "left_shoulder_yaw_link",
        "revolute",
        (0.0, 0.00624, -0.1032),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
    ),
    UrdfJointSpec(
        "left_elbow_joint",
        "left_shoulder_yaw_link",
        "left_elbow_link",
        "revolute",
        (0.015783, 0.0, -0.080518),
        (0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
    ),
    UrdfJointSpec(
        "left_wrist_roll_joint",
        "left_elbow_link",
        "left_wrist_roll_link",
        "revolute",
        (0.100, 0.00188791, -0.010),
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
    ),
    UrdfJointSpec(
        "left_wrist_pitch_joint",
        "left_wrist_roll_link",
        "left_wrist_pitch_link",
        "revolute",
        (0.038, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
    ),
    UrdfJointSpec(
        "left_wrist_yaw_joint",
        "left_wrist_pitch_link",
        "left_wrist_yaw_link",
        "revolute",
        (0.046, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
    ),
    UrdfJointSpec(
        "left_hand_palm_joint",
        "left_wrist_yaw_link",
        "left_hand_palm_link",
        "fixed",
        (0.0415, 0.003, 0.0),
        (0.0, 0.0, 0.0),
    ),
    # Right arm & palm
    UrdfJointSpec(
        "right_shoulder_pitch_joint",
        "torso_link",
        "right_shoulder_pitch_link",
        "revolute",
        (0.0039563, -0.10021, 0.24778),
        (-0.27931, 5.4949e-05, 0.00019159),
        (0.0, 1.0, 0.0),
    ),
    UrdfJointSpec(
        "right_shoulder_roll_joint",
        "right_shoulder_pitch_link",
        "right_shoulder_roll_link",
        "revolute",
        (0.0, -0.038, -0.013831),
        (0.27925, 0.0, 0.0),
        (1.0, 0.0, 0.0),
    ),
    UrdfJointSpec(
        "right_shoulder_yaw_joint",
        "right_shoulder_roll_link",
        "right_shoulder_yaw_link",
        "revolute",
        (0.0, -0.00624, -0.1032),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
    ),
    UrdfJointSpec(
        "right_elbow_joint",
        "right_shoulder_yaw_link",
        "right_elbow_link",
        "revolute",
        (0.015783, 0.0, -0.080518),
        (0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
    ),
    UrdfJointSpec(
        "right_wrist_roll_joint",
        "right_elbow_link",
        "right_wrist_roll_link",
        "revolute",
        (0.100, -0.00188791, -0.010),
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
    ),
    UrdfJointSpec(
        "right_wrist_pitch_joint",
        "right_wrist_roll_link",
        "right_wrist_pitch_link",
        "revolute",
        (0.038, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
    ),
    UrdfJointSpec(
        "right_wrist_yaw_joint",
        "right_wrist_pitch_link",
        "right_wrist_yaw_link",
        "revolute",
        (0.046, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
    ),
    UrdfJointSpec(
        "right_hand_palm_joint",
        "right_wrist_yaw_link",
        "right_hand_palm_link",
        "fixed",
        (0.0415, -0.003, 0.0),
        (0.0, 0.0, 0.0),
    ),
)


def _find_default_urdf() -> Optional[Path]:
    for parent in Path(__file__).resolve().parents:
        candidate = parent / DEFAULT_URDF_REL_PATH
        if candidate.is_file():
            return candidate
    return None


def _parse_vec3(
    raw: Optional[str], default: Tuple[float, float, float]
) -> Tuple[float, float, float]:
    if not raw:
        return default
    parts = [float(val) for val in raw.split()]
    if len(parts) != 3:
        return default
    return (parts[0], parts[1], parts[2])


def load_urdf_joint_specs(
    urdf_path: Optional[Path | str] = None,
) -> List[UrdfJointSpec]:
    """Parse joint tree from URDF XML or return the built-in G1 joint table."""
    resolved: Optional[Path]
    if urdf_path is not None:
        resolved = Path(urdf_path)
        if not resolved.is_file():
            raise FileNotFoundError(f"URDF path does not exist: {resolved}")
    else:
        resolved = _find_default_urdf()

    if resolved is None:
        return list(BUILTIN_G1_JOINTS)

    root = ET.parse(resolved).getroot()
    specs: List[UrdfJointSpec] = []
    for joint_el in root.findall("joint"):
        parent_el = joint_el.find("parent")
        child_el = joint_el.find("child")
        if parent_el is None or child_el is None:
            continue
        origin_el = joint_el.find("origin")
        axis_el = joint_el.find("axis")
        xyz = _parse_vec3(
            origin_el.attrib.get("xyz") if origin_el is not None else None,
            (0.0, 0.0, 0.0),
        )
        rpy = _parse_vec3(
            origin_el.attrib.get("rpy") if origin_el is not None else None,
            (0.0, 0.0, 0.0),
        )
        axis = _parse_vec3(
            axis_el.attrib.get("xyz") if axis_el is not None else None,
            (0.0, 0.0, 1.0),
        )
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


def compute_g1_link_transforms(
    positions_by_name: Dict[str, float],
    urdf_path: Optional[Path | str] = None,
    root_link: str = "pelvis",
) -> Dict[str, np.ndarray]:
    """Compute 4x4 SE(3) transforms T_root_link for all reachable G1 links."""
    specs = load_urdf_joint_specs(urdf_path)
    by_parent: Dict[str, List[UrdfJointSpec]] = {}
    for spec in specs:
        by_parent.setdefault(spec.parent, []).append(spec)

    transforms: Dict[str, np.ndarray] = {root_link: np.eye(4, dtype=np.float64)}
    stack = [root_link]
    while stack:
        parent = stack.pop()
        parent_tf = transforms[parent]
        for spec in by_parent.get(parent, []):
            t_origin = np.eye(4, dtype=np.float64)
            t_origin[:3, :3] = Rotation.from_euler("xyz", spec.rpy).as_matrix()
            t_origin[:3, 3] = np.asarray(spec.xyz, dtype=np.float64)

            t_motion = np.eye(4, dtype=np.float64)
            if spec.joint_type in ("revolute", "continuous"):
                angle = float(positions_by_name.get(spec.name, 0.0))
                axis = np.asarray(spec.axis, dtype=np.float64)
                norm = float(np.linalg.norm(axis))
                if norm > 0.0:
                    axis = axis / norm
                t_motion[:3, :3] = Rotation.from_rotvec(axis * angle).as_matrix()

            transforms[spec.child] = parent_tf @ t_origin @ t_motion
            stack.append(spec.child)
    return transforms


def compute_ankle_sole_points_pelvis(
    link_transforms: Dict[str, np.ndarray],
    sole_offset_z: float = DEFAULT_ANKLE_SOLE_OFFSET_Z,
) -> Dict[str, np.ndarray]:
    """Return left/right sole contact positions in pelvis frame."""
    soles: Dict[str, np.ndarray] = {}
    offset = np.array([0.0, 0.0, sole_offset_z], dtype=np.float64)
    for side, link_name in (
        ("left", "left_ankle_roll_link"),
        ("right", "right_ankle_roll_link"),
    ):
        tf = link_transforms.get(link_name)
        if tf is not None:
            soles[side] = tf[:3, :3] @ offset + tf[:3, 3]
    return soles

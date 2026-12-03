"""MuJoCo upper-body G1 MJCF derivation and conveyor workstation scene export."""

from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from g1_scene_reconstructor.io import load_scene_meta
from g1_scene_reconstructor.kinematics import load_urdf_joint_specs
from g1_scene_reconstructor.types import (
    CameraIntrinsics,
    MujocoExportConfig,
    MujocoExportResult,
    SceneMeta,
)

DEFAULT_G1_MJCF_REL_PATH = Path("assets/g1_description/g1_29dof_with_hand_rev_1_0.xml")

LOWER_BODY_LEG_JOINTS: Tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
)

WAIST_JOINTS: Tuple[str, ...] = (
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
)

D435_CAMERA_NAME = "d435_color"
CONVEYOR_BELT_BODY_NAME = "conveyor_belt"
CONVEYOR_BELT_GEOM_NAME = "conveyor_belt_geom"
CONVEYOR_BELT_JOINT_NAME = "conveyor_belt_slide"
CONVEYOR_BELT_ACTUATOR_NAME = "conveyor_belt_vel"
CUSTOM_BELT_SPEED_NAME = "belt_speed_mps"
CUSTOM_BELT_AXIS_NAME = "belt_travel_axis_world"
CUSTOM_CAMERA_RES_NAME = "d435_color_resolution"

DEFAULT_CAMERA_WIDTH = 848
DEFAULT_CAMERA_HEIGHT = 480
DEFAULT_CAMERA_FX = 610.0
DEFAULT_CAMERA_FY = 610.0
CAMERA_SENSOR_PIXEL_PITCH_M = 1e-5

# Maps URDF d435_link (+X forward, +Y left, +Z up) to MuJoCo camera frame
# (+X right, +Y up, -Z forward).
R_LINK_TO_MJCAM = np.array(
    [
        [0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class _ActuatedJointInfo:
    name: str
    home_angle: float
    ctrlrange: Optional[Tuple[float, float]]
    forcerange: Optional[Tuple[float, float]]
    kp: float
    kv: float


@dataclass
class _DerivedUpperBodyElements:
    mesh_elements: List[ET.Element]
    pelvis_body: ET.Element
    actuator_elements: List[ET.Element]
    sensor_elements: List[ET.Element]
    contact_excludes: List[Tuple[str, str]]
    actuated_joints: List[_ActuatedJointInfo]
    camera_width: int
    camera_height: int
    camera_fx: float
    camera_fy: float
    camera_cx: float
    camera_cy: float
    camera_fovy_deg: float


def find_default_g1_mjcf() -> Optional[Path]:
    """Locate exported Unitree G1 MJCF under repository assets if present."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / DEFAULT_G1_MJCF_REL_PATH
        if candidate.is_file():
            return candidate
    return None


def _parse_floats(raw: Optional[str]) -> List[float]:
    if not raw:
        return []
    return [float(tok) for tok in raw.split()]


def _format_floats(vals: Sequence[float] | np.ndarray, precision: int = 6) -> str:
    fmt = f"{{:.{precision}g}}"
    return " ".join(fmt.format(float(v)) for v in vals)


def _rot_to_wxyz(rot: np.ndarray) -> np.ndarray:
    return np.asarray(
        Rotation.from_matrix(rot).as_quat(scalar_first=True), dtype=np.float64
    )


def _body_rotation_from_attribs(body_el: ET.Element) -> np.ndarray:
    if "quat" in body_el.attrib:
        q = _parse_floats(body_el.attrib["quat"])
        if len(q) == 4:
            return np.asarray(
                Rotation.from_quat(q, scalar_first=True).as_matrix(), dtype=np.float64
            )
    if "euler" in body_el.attrib:
        e = _parse_floats(body_el.attrib["euler"])
        if len(e) == 3:
            return np.asarray(
                Rotation.from_euler("xyz", e).as_matrix(), dtype=np.float64
            )
    return np.eye(3, dtype=np.float64)


def _clamp_to_range(value: float, joint_range: Optional[Tuple[float, float]]) -> float:
    if joint_range is None:
        return float(value)
    return float(np.clip(value, joint_range[0], joint_range[1]))


def _parse_range_pair(raw: Optional[str]) -> Optional[Tuple[float, float]]:
    vals = _parse_floats(raw)
    if len(vals) == 2:
        return (float(vals[0]), float(vals[1]))
    return None


def _pd_gains_and_armature(
    joint_name: str, cfg: MujocoExportConfig
) -> Tuple[float, float, float]:
    if joint_name in WAIST_JOINTS:
        return cfg.waist_kp, cfg.waist_kv, cfg.waist_armature
    if "_hand_" in joint_name:
        return cfg.hand_kp, cfg.hand_kv, cfg.hand_armature
    if "_wrist_roll_" in joint_name:
        return cfg.wrist_roll_kp, cfg.wrist_roll_kv, cfg.wrist_armature
    if "_wrist_" in joint_name:
        return cfg.wrist_kp, cfg.wrist_kv, cfg.wrist_armature
    return cfg.arm_kp, cfg.arm_kv, cfg.arm_armature


def _resolve_camera_spec(
    camera_intrinsics: Optional[CameraIntrinsics],
    urdf_path: Optional[Path | str],
) -> Tuple[np.ndarray, np.ndarray, int, int, float, float, float, float, float]:
    specs = load_urdf_joint_specs(urdf_path)
    d435_spec = next(
        (
            spec
            for spec in specs
            if spec.parent == "torso_link" and spec.child == "d435_link"
        ),
        None,
    )
    if d435_spec is not None:
        pos = np.asarray(d435_spec.xyz, dtype=np.float64)
        r_torso_link = Rotation.from_euler("xyz", d435_spec.rpy).as_matrix()
    else:
        pos = np.array([0.0576235, 0.01753, 0.42987], dtype=np.float64)
        r_torso_link = Rotation.from_euler(
            "xyz", [0.0, 0.8307767239493009, 0.0]
        ).as_matrix()

    quat_wxyz = _rot_to_wxyz(r_torso_link @ R_LINK_TO_MJCAM)

    if camera_intrinsics is not None and camera_intrinsics.fy > 0.0:
        width = int(camera_intrinsics.width)
        height = int(camera_intrinsics.height)
        fx = (
            float(camera_intrinsics.fx)
            if camera_intrinsics.fx > 0.0
            else float(camera_intrinsics.fy)
        )
        fy = float(camera_intrinsics.fy)
        cx = float(camera_intrinsics.cx)
        cy = float(camera_intrinsics.cy)
    else:
        width = DEFAULT_CAMERA_WIDTH
        height = DEFAULT_CAMERA_HEIGHT
        fx = DEFAULT_CAMERA_FX
        fy = DEFAULT_CAMERA_FY
        cx = 0.5 * float(width)
        cy = 0.5 * float(height)

    fovy_deg = math.degrees(2.0 * math.atan(float(height) / (2.0 * fy)))
    return pos, quat_wxyz, width, height, fx, fy, cx, cy, fovy_deg


def _relative_posix_path(target_path: Path, base_dir: Path) -> str:
    return Path(os.path.relpath(target_path.resolve(), base_dir.resolve())).as_posix()


def _resolve_g1_mjcf_path(g1_mjcf_path: Optional[Path | str]) -> Path:
    resolved = (
        Path(g1_mjcf_path) if g1_mjcf_path is not None else find_default_g1_mjcf()
    )
    if resolved is None:
        raise FileNotFoundError(
            f"Could not find {DEFAULT_G1_MJCF_REL_PATH}. "
            "Run ./scripts/export_g1_assets.sh first."
        )
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Source G1 MJCF not found at {resolved}. "
            "Run ./scripts/export_g1_assets.sh to export g1_description assets."
        )
    return resolved.resolve()


def _clone_element(elem: ET.Element) -> ET.Element:
    return ET.fromstring(ET.tostring(elem, encoding="unicode"))


def _rewrite_mesh_elements(
    src_root: ET.Element, source_mjcf_dir: Path, target_dir: Path
) -> List[ET.Element]:
    compiler_el = src_root.find("compiler")
    meshdir_attr = (
        compiler_el.attrib.get("meshdir", "") if compiler_el is not None else ""
    )
    mesh_base = (source_mjcf_dir / meshdir_attr).resolve()

    mesh_elements: List[ET.Element] = []
    for asset_el in src_root.findall("asset"):
        for mesh_el in asset_el.findall("mesh"):
            cloned = _clone_element(mesh_el)
            file_attr = cloned.attrib.get("file", "")
            if file_attr:
                abs_mesh = (mesh_base / file_attr).resolve()
                cloned.set("file", _relative_posix_path(abs_mesh, target_dir))
            mesh_elements.append(cloned)
    return mesh_elements


def _process_body_tree(
    body_el: ET.Element,
    standing_joints: Mapping[str, float],
    cfg: MujocoExportConfig,
    actuated_joints: List[_ActuatedJointInfo],
) -> None:
    leg_set = set(LOWER_BODY_LEG_JOINTS)

    for joint_el in list(body_el.findall("joint")):
        jname = joint_el.attrib.get("name", "")
        if jname == "floating_base_joint":
            body_el.remove(joint_el)
            continue

        jrange = _parse_range_pair(joint_el.attrib.get("range"))
        if jname in leg_set:
            theta = _clamp_to_range(float(standing_joints.get(jname, 0.0)), jrange)
            axis_vals = _parse_floats(joint_el.attrib.get("axis"))
            axis = (
                np.asarray(axis_vals, dtype=np.float64)
                if len(axis_vals) == 3
                else np.array([0.0, 0.0, 1.0], dtype=np.float64)
            )
            axis_norm = float(np.linalg.norm(axis))
            if axis_norm > 0.0:
                axis = axis / axis_norm
            jpos_vals = _parse_floats(joint_el.attrib.get("pos"))
            jpos = (
                np.asarray(jpos_vals, dtype=np.float64)
                if len(jpos_vals) == 3
                else np.zeros(3, dtype=np.float64)
            )

            r_body = _body_rotation_from_attribs(body_el)
            p_vals = _parse_floats(body_el.attrib.get("pos"))
            p_body = (
                np.asarray(p_vals, dtype=np.float64)
                if len(p_vals) == 3
                else np.zeros(3, dtype=np.float64)
            )

            r_motion = Rotation.from_rotvec(axis * theta).as_matrix()
            r_new = r_body @ r_motion
            p_new = p_body + r_body @ (jpos - r_motion @ jpos)

            body_el.set("pos", _format_floats(p_new, precision=7))
            body_el.set("quat", _format_floats(_rot_to_wxyz(r_new), precision=8))
            body_el.attrib.pop("euler", None)
            body_el.remove(joint_el)
            continue

        kp, kv, armature = _pd_gains_and_armature(jname, cfg)
        joint_el.set("armature", f"{armature:g}")
        home_angle = _clamp_to_range(float(standing_joints.get(jname, 0.0)), jrange)
        forcerange = _parse_range_pair(joint_el.attrib.get("actuatorfrcrange"))
        actuated_joints.append(
            _ActuatedJointInfo(
                name=jname,
                home_angle=home_angle,
                ctrlrange=jrange,
                forcerange=forcerange,
                kp=kp,
                kv=kv,
            )
        )

    for child_body in body_el.findall("body"):
        _process_body_tree(child_body, standing_joints, cfg, actuated_joints)


def _build_position_actuators(
    actuated_joints: Sequence[_ActuatedJointInfo],
) -> List[ET.Element]:
    actuators: List[ET.Element] = []
    for info in actuated_joints:
        attrib: Dict[str, str] = {
            "name": info.name,
            "joint": info.name,
            "kp": f"{info.kp:g}",
            "kv": f"{info.kv:g}",
        }
        if info.ctrlrange is not None:
            attrib["ctrllimited"] = "true"
            attrib["ctrlrange"] = _format_floats(info.ctrlrange, precision=6)
        if info.forcerange is not None:
            attrib["forcelimited"] = "true"
            attrib["forcerange"] = _format_floats(info.forcerange, precision=6)
        actuators.append(ET.Element("position", attrib))
    return actuators


def _build_derived_upper_body_elements(
    *,
    source_mjcf_path: Path,
    target_dir: Path,
    T_world_pelvis: np.ndarray,
    standing_joints: Mapping[str, float],
    camera_intrinsics: Optional[CameraIntrinsics],
    urdf_path: Optional[Path | str],
    cfg: MujocoExportConfig,
) -> _DerivedUpperBodyElements:
    src_path = source_mjcf_path.resolve()
    src_root = ET.parse(src_path).getroot()
    mesh_elements = _rewrite_mesh_elements(src_root, src_path.parent, target_dir)

    pelvis_src: Optional[ET.Element] = None
    for worldbody_el in src_root.findall("worldbody"):
        candidate = worldbody_el.find("body[@name='pelvis']")
        if candidate is not None:
            pelvis_src = candidate
            break
    if pelvis_src is None:
        raise ValueError(f"Could not find <body name='pelvis'> in {src_path}")

    pelvis_body = _clone_element(pelvis_src)
    t_wp = np.asarray(T_world_pelvis, dtype=np.float64)
    if t_wp.shape != (4, 4):
        raise ValueError(f"T_world_pelvis must be 4x4, got {t_wp.shape}")
    pelvis_body.set("pos", _format_floats(t_wp[:3, 3], precision=7))
    pelvis_body.set("quat", _format_floats(_rot_to_wxyz(t_wp[:3, :3]), precision=8))

    actuated_joints: List[_ActuatedJointInfo] = []
    _process_body_tree(pelvis_body, standing_joints, cfg, actuated_joints)

    torso_body = pelvis_body.find(".//body[@name='torso_link']")
    if torso_body is None:
        raise ValueError(f"Could not find <body name='torso_link'> in {src_path}")

    cam_pos, cam_quat, cam_w, cam_h, cam_fx, cam_fy, cam_cx, cam_cy, cam_fovy = (
        _resolve_camera_spec(camera_intrinsics, urdf_path)
    )
    sensor_w = float(cam_w) * CAMERA_SENSOR_PIXEL_PITCH_M
    sensor_h = float(cam_h) * CAMERA_SENSOR_PIXEL_PITCH_M
    # MuJoCo principalpixel is sensor center offset (w/2 - cx, h/2 - cy).
    principal_px = (0.5 * float(cam_w) - cam_cx, 0.5 * float(cam_h) - cam_cy)
    ET.SubElement(
        torso_body,
        "camera",
        {
            "name": D435_CAMERA_NAME,
            "pos": _format_floats(cam_pos, precision=7),
            "quat": _format_floats(cam_quat, precision=8),
            "resolution": f"{cam_w} {cam_h}",
            "sensorsize": _format_floats((sensor_w, sensor_h), precision=7),
            "focalpixel": _format_floats((cam_fx, cam_fy), precision=6),
            "principalpixel": _format_floats(principal_px, precision=6),
        },
    )

    actuator_elements = _build_position_actuators(actuated_joints)
    sensor_elements: List[ET.Element] = []
    sensor_parent = src_root.find("sensor")
    if sensor_parent is not None:
        sensor_elements = [_clone_element(child) for child in sensor_parent]

    return _DerivedUpperBodyElements(
        mesh_elements=mesh_elements,
        pelvis_body=pelvis_body,
        actuator_elements=actuator_elements,
        sensor_elements=sensor_elements,
        contact_excludes=[],
        actuated_joints=actuated_joints,
        camera_width=cam_w,
        camera_height=cam_h,
        camera_fx=cam_fx,
        camera_fy=cam_fy,
        camera_cx=cam_cx,
        camera_cy=cam_cy,
        camera_fovy_deg=cam_fovy,
    )


def _detect_self_contacts_at_home(
    robot_xml_path: Path,
) -> List[Tuple[str, str]]:
    """Return contacting (body1, body2) pairs at the home keyframe."""
    model = mujoco.MjModel.from_xml_path(str(robot_xml_path))
    data = mujoco.MjData(model)
    home_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if home_id >= 0:
        mujoco.mj_resetDataKeyframe(model, data, home_id)
    mujoco.mj_forward(model, data)
    pairs: List[Tuple[str, str]] = []
    for idx in range(int(data.ncon)):
        con = data.contact[idx]
        b1 = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[con.geom1])
        )
        b2 = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[con.geom2])
        )
        if b1 and b2 and b1 != b2:
            pair = (b1, b2) if b1 < b2 else (b2, b1)
            if pair not in pairs:
                pairs.append(pair)
    return pairs


def _write_robot_xml(
    elements: _DerivedUpperBodyElements,
    output_xml_path: Path,
    cfg: MujocoExportConfig,
    contact_excludes: Sequence[Tuple[str, str]],
) -> None:
    root = ET.Element("mujoco", {"model": "g1_upper_body"})
    ET.SubElement(root, "compiler", {"angle": "radian"})
    ET.SubElement(
        root,
        "option",
        {
            "timestep": f"{cfg.timestep_s:g}",
            "integrator": str(cfg.integrator),
            "gravity": "0 0 -9.81",
        },
    )
    visual_el = ET.SubElement(root, "visual")
    ET.SubElement(
        visual_el,
        "global",
        {
            "offwidth": str(max(DEFAULT_CAMERA_WIDTH, elements.camera_width)),
            "offheight": str(max(DEFAULT_CAMERA_HEIGHT, elements.camera_height)),
        },
    )

    asset_el = ET.SubElement(root, "asset")
    for mesh_el in elements.mesh_elements:
        asset_el.append(_clone_element(mesh_el))

    worldbody_el = ET.SubElement(root, "worldbody")
    ET.SubElement(
        worldbody_el,
        "light",
        {"pos": "1 0 3.5", "dir": "0 0 -1", "directional": "true"},
    )
    worldbody_el.append(_clone_element(elements.pelvis_body))

    if contact_excludes:
        contact_el = ET.SubElement(root, "contact")
        for b1, b2 in contact_excludes:
            ET.SubElement(contact_el, "exclude", {"body1": b1, "body2": b2})

    actuator_el = ET.SubElement(root, "actuator")
    for act_el in elements.actuator_elements:
        actuator_el.append(_clone_element(act_el))

    if elements.sensor_elements:
        sensor_el = ET.SubElement(root, "sensor")
        for sens_el in elements.sensor_elements:
            sensor_el.append(_clone_element(sens_el))

    home_angles = [info.home_angle for info in elements.actuated_joints]
    home_vec = _format_floats(home_angles, precision=7)
    keyframe_el = ET.SubElement(root, "keyframe")
    ET.SubElement(
        keyframe_el,
        "key",
        {"name": "home", "qpos": home_vec, "ctrl": home_vec},
    )

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    output_xml_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(output_xml_path, encoding="utf-8", xml_declaration=False)


def _derive_and_write_upper_body_xml(
    *,
    source_mjcf_path: Optional[Path | str],
    output_xml_path: Path,
    T_world_pelvis: np.ndarray,
    standing_joints: Mapping[str, float],
    camera_intrinsics: Optional[CameraIntrinsics],
    urdf_path: Optional[Path | str],
    cfg: MujocoExportConfig,
) -> _DerivedUpperBodyElements:
    resolved_src = _resolve_g1_mjcf_path(source_mjcf_path)
    output_xml_path.parent.mkdir(parents=True, exist_ok=True)
    elements = _build_derived_upper_body_elements(
        source_mjcf_path=resolved_src,
        target_dir=output_xml_path.parent,
        T_world_pelvis=T_world_pelvis,
        standing_joints=standing_joints,
        camera_intrinsics=camera_intrinsics,
        urdf_path=urdf_path,
        cfg=cfg,
    )
    # Probe contacts without excludes first so we only exclude genuine resting overlaps.
    _write_robot_xml(elements, output_xml_path, cfg, contact_excludes=())
    self_contacts = _detect_self_contacts_at_home(output_xml_path)
    elements.contact_excludes = list(self_contacts)
    if self_contacts:
        _write_robot_xml(elements, output_xml_path, cfg, contact_excludes=self_contacts)
    return elements


def derive_upper_body_g1_xml(
    source_mjcf_path: Optional[Path | str],
    output_xml_path: Path | str,
    *,
    T_world_pelvis: np.ndarray,
    standing_joints: Mapping[str, float],
    camera_intrinsics: Optional[CameraIntrinsics] = None,
    urdf_path: Optional[Path | str] = None,
    config: Optional[MujocoExportConfig] = None,
) -> List[str]:
    """Derive standalone upper-body G1 MJCF pinned at T_world_pelvis with PD control."""
    cfg = config or MujocoExportConfig()
    out_path = Path(output_xml_path)
    elements = _derive_and_write_upper_body_xml(
        source_mjcf_path=source_mjcf_path,
        output_xml_path=out_path,
        T_world_pelvis=T_world_pelvis,
        standing_joints=standing_joints,
        camera_intrinsics=camera_intrinsics,
        urdf_path=urdf_path,
        cfg=cfg,
    )

    if cfg.validate_compile:
        mujoco.MjModel.from_xml_path(str(out_path))

    return [info.name for info in elements.actuated_joints]


def _resolve_obstacle_asset_paths(
    scene_dir: Path, scene_meta: SceneMeta
) -> Tuple[Optional[Path], List[Path]]:
    vis_path: Optional[Path] = None
    vis_rel = scene_meta.artifacts.get("static_obstacles_visual_mesh")
    if isinstance(vis_rel, str) and vis_rel:
        candidate = scene_dir / vis_rel
        if candidate.is_file():
            vis_path = candidate

    col_paths: List[Path] = []
    for key in (
        "static_obstacles_collision_meshes_stl",
        "static_obstacles_collision_meshes_obj",
    ):
        raw_list = scene_meta.artifacts.get(key)
        if isinstance(raw_list, list) and raw_list:
            resolved = [
                scene_dir / str(rel)
                for rel in raw_list
                if isinstance(rel, str) and (scene_dir / rel).is_file()
            ]
            if resolved:
                col_paths = resolved
                break
    return vis_path, col_paths


def _build_scene_xml(
    *,
    elements: _DerivedUpperBodyElements,
    scene_meta: SceneMeta,
    mujoco_dir: Path,
    vis_mesh_path: Optional[Path],
    col_mesh_paths: Sequence[Path],
    belt_axis_world: np.ndarray,
    cfg: MujocoExportConfig,
) -> ET.Element:
    belt = scene_meta.conveyor_belt
    belt_center = np.asarray(belt.T_world_belt[:3, 3], dtype=np.float64).copy()
    # Anchor the belt top surface at top_z_world so editing thickness preserves Z.
    belt_center[2] = float(belt.top_z_world) - 0.5 * float(belt.size_xyz[2])
    r_wb = np.asarray(belt.T_world_belt[:3, :3], dtype=np.float64)
    belt_axis_local = r_wb.T @ belt_axis_world
    belt_axis_local = belt_axis_local / float(np.linalg.norm(belt_axis_local))

    root = ET.Element("mujoco", {"model": f"{scene_meta.scene_name}_workstation"})
    ET.SubElement(root, "compiler", {"angle": "radian"})
    ET.SubElement(
        root,
        "option",
        {
            "timestep": f"{cfg.timestep_s:g}",
            "integrator": str(cfg.integrator),
            "gravity": "0 0 -9.81",
        },
    )
    ET.SubElement(
        root,
        "statistic",
        {"center": _format_floats(belt_center, precision=4), "extent": "1.6"},
    )

    visual_el = ET.SubElement(root, "visual")
    ET.SubElement(
        visual_el,
        "headlight",
        {"diffuse": "0.6 0.6 0.6", "ambient": "0.2 0.2 0.2", "specular": "0.5 0.5 0.5"},
    )
    ET.SubElement(visual_el, "rgba", {"haze": "0.15 0.25 0.35 1"})
    ET.SubElement(
        visual_el,
        "global",
        {
            "offwidth": str(max(DEFAULT_CAMERA_WIDTH, elements.camera_width)),
            "offheight": str(max(DEFAULT_CAMERA_HEIGHT, elements.camera_height)),
            "azimuth": "-140",
            "elevation": "-20",
        },
    )

    custom_el = ET.SubElement(root, "custom")
    ET.SubElement(
        custom_el,
        "numeric",
        {
            "name": CUSTOM_BELT_SPEED_NAME,
            "size": "1",
            "data": f"{float(belt.belt_speed_mps):g}",
        },
    )
    ET.SubElement(
        custom_el,
        "numeric",
        {
            "name": CUSTOM_BELT_AXIS_NAME,
            "size": "3",
            "data": _format_floats(belt_axis_world, precision=7),
        },
    )
    ET.SubElement(
        custom_el,
        "numeric",
        {
            "name": CUSTOM_CAMERA_RES_NAME,
            "size": "2",
            "data": f"{elements.camera_width} {elements.camera_height}",
        },
    )

    asset_el = ET.SubElement(root, "asset")
    ET.SubElement(
        asset_el,
        "texture",
        {
            "type": "skybox",
            "builtin": "flat",
            "rgb1": "0.08 0.10 0.14",
            "rgb2": "0.02 0.03 0.05",
            "width": "512",
            "height": "3072",
        },
    )
    ET.SubElement(
        asset_el,
        "texture",
        {
            "type": "2d",
            "name": "groundplane",
            "builtin": "checker",
            "mark": "edge",
            "rgb1": "0.22 0.30 0.38",
            "rgb2": "0.14 0.20 0.28",
            "markrgb": "0.75 0.75 0.75",
            "width": "300",
            "height": "300",
        },
    )
    ET.SubElement(
        asset_el,
        "material",
        {
            "name": "groundplane",
            "texture": "groundplane",
            "texuniform": "true",
            "texrepeat": "5 5",
            "reflectance": "0.15",
        },
    )
    ET.SubElement(
        asset_el,
        "material",
        {
            "name": "conveyor_belt_mat",
            "rgba": "0.14 0.16 0.19 1",
            "specular": "0.2",
            "shininess": "0.2",
        },
    )
    for mesh_el in elements.mesh_elements:
        asset_el.append(_clone_element(mesh_el))
    if vis_mesh_path is not None:
        ET.SubElement(
            asset_el,
            "mesh",
            {
                "name": "static_obstacles_visual",
                "file": _relative_posix_path(vis_mesh_path, mujoco_dir),
            },
        )
    for idx, col_path in enumerate(col_mesh_paths):
        ET.SubElement(
            asset_el,
            "mesh",
            {
                "name": f"static_obstacle_col_{idx:03d}",
                "file": _relative_posix_path(col_path, mujoco_dir),
            },
        )

    worldbody_el = ET.SubElement(root, "worldbody")
    ET.SubElement(
        worldbody_el,
        "light",
        {
            "pos": "0.8 0 3.2",
            "dir": "0 0 -1",
            "directional": "true",
            "diffuse": "0.8 0.8 0.8",
        },
    )
    ET.SubElement(
        worldbody_el,
        "light",
        {
            "pos": "-0.6 0.4 2.2",
            "dir": "0.5 -0.2 -0.8",
            "directional": "false",
            "diffuse": "0.45 0.45 0.45",
        },
    )
    floor_z = float(scene_meta.floor.get("z_height", 0.0))  # type: ignore[arg-type]
    ET.SubElement(
        worldbody_el,
        "geom",
        {
            "name": "floor",
            "type": "plane",
            "pos": f"0 0 {floor_z:g}",
            "size": "0 0 0.05",
            "material": "groundplane",
        },
    )

    # Derived upper-body G1 comes first so qpos[0:31] / ctrl[0:31] map to G1 joints.
    worldbody_el.append(_clone_element(elements.pelvis_body))

    belt_body = ET.SubElement(
        worldbody_el,
        "body",
        {
            "name": CONVEYOR_BELT_BODY_NAME,
            "pos": _format_floats(belt_center, precision=7),
            "quat": _format_floats(_rot_to_wxyz(r_wb), precision=8),
        },
    )
    ET.SubElement(
        belt_body,
        "inertial",
        {
            "pos": "0 0 0",
            "mass": f"{cfg.belt_mass_kg:g}",
            "diaginertia": "100 100 100",
        },
    )
    ET.SubElement(
        belt_body,
        "joint",
        {
            "name": CONVEYOR_BELT_JOINT_NAME,
            "type": "slide",
            "axis": _format_floats(belt_axis_local, precision=7),
            "damping": "0",
        },
    )
    half_extents = [0.5 * float(s) for s in belt.size_xyz]
    ET.SubElement(
        belt_body,
        "geom",
        {
            "name": CONVEYOR_BELT_GEOM_NAME,
            "type": "box",
            "size": _format_floats(half_extents, precision=6),
            "material": "conveyor_belt_mat",
            "friction": _format_floats(cfg.belt_friction, precision=6),
        },
    )

    if vis_mesh_path is not None:
        ET.SubElement(
            worldbody_el,
            "geom",
            {
                "name": "static_obstacles_visual",
                "type": "mesh",
                "mesh": "static_obstacles_visual",
                "contype": "0",
                "conaffinity": "0",
                "group": "1",
                "rgba": "0.7 0.72 0.75 1",
            },
        )
    for idx in range(len(col_mesh_paths)):
        mesh_name = f"static_obstacle_col_{idx:03d}"
        ET.SubElement(
            worldbody_el,
            "geom",
            {
                "name": mesh_name,
                "type": "mesh",
                "mesh": mesh_name,
                "group": "3",
                "rgba": "0.85 0.45 0.2 0.4",
            },
        )

    scene_excludes = list(elements.contact_excludes)
    world_belt_exclude = ("world", CONVEYOR_BELT_BODY_NAME)
    if world_belt_exclude not in scene_excludes:
        scene_excludes.append(world_belt_exclude)

    if scene_excludes:
        contact_el = ET.SubElement(root, "contact")
        for b1, b2 in scene_excludes:
            ET.SubElement(contact_el, "exclude", {"body1": b1, "body2": b2})

    actuator_el = ET.SubElement(root, "actuator")
    for act_el in elements.actuator_elements:
        actuator_el.append(_clone_element(act_el))
    ET.SubElement(
        actuator_el,
        "velocity",
        {
            "name": CONVEYOR_BELT_ACTUATOR_NAME,
            "joint": CONVEYOR_BELT_JOINT_NAME,
            "kv": f"{cfg.belt_velocity_kv:g}",
        },
    )

    if elements.sensor_elements:
        sensor_el = ET.SubElement(root, "sensor")
        for sens_el in elements.sensor_elements:
            sensor_el.append(_clone_element(sens_el))

    home_angles = [info.home_angle for info in elements.actuated_joints]
    home_qpos = _format_floats([*home_angles, 0.0], precision=7)
    home_ctrl = _format_floats([*home_angles, float(belt.belt_speed_mps)], precision=7)
    keyframe_el = ET.SubElement(root, "keyframe")
    ET.SubElement(
        keyframe_el,
        "key",
        {"name": "home", "qpos": home_qpos, "ctrl": home_ctrl},
    )

    return root


def export_mujoco_scene(
    scene_dir: Path | str,
    *,
    output_dir: Optional[Path | str] = None,
    g1_mjcf_path: Optional[Path | str] = None,
    urdf_path: Optional[Path | str] = None,
    config: Optional[MujocoExportConfig] = None,
) -> MujocoExportResult:
    """Export derived upper-body G1 MJCF and composed MuJoCo conveyor scene XML."""
    cfg = config or MujocoExportConfig()
    resolved_scene_dir = Path(scene_dir)
    scene_meta = load_scene_meta(resolved_scene_dir / "scene_meta.yaml")

    belt = scene_meta.conveyor_belt
    if not all(float(s) > 0.0 for s in belt.size_xyz):
        raise ValueError(
            f"conveyor_belt.size_xyz dimensions must be positive, got {belt.size_xyz}"
        )
    raw_axis = np.asarray(belt.belt_travel_axis, dtype=np.float64)
    axis_norm = float(np.linalg.norm(raw_axis))
    if axis_norm <= 1e-9:
        raise ValueError(
            "conveyor_belt.belt_travel_axis must be non-zero, "
            f"got {belt.belt_travel_axis}"
        )
    belt_axis_world = raw_axis / axis_norm

    mujoco_dir = (
        Path(output_dir) if output_dir is not None else resolved_scene_dir / "mujoco"
    )
    mujoco_dir.mkdir(parents=True, exist_ok=True)
    robot_xml_path = mujoco_dir / "g1_upper_body.xml"
    scene_xml_path = mujoco_dir / "scene.xml"

    elements = _derive_and_write_upper_body_xml(
        source_mjcf_path=g1_mjcf_path,
        output_xml_path=robot_xml_path,
        T_world_pelvis=scene_meta.T_world_pelvis,
        standing_joints=scene_meta.standing_joints,
        camera_intrinsics=scene_meta.camera_intrinsics,
        urdf_path=urdf_path,
        cfg=cfg,
    )

    vis_mesh_path, col_mesh_paths = _resolve_obstacle_asset_paths(
        resolved_scene_dir, scene_meta
    )
    scene_root = _build_scene_xml(
        elements=elements,
        scene_meta=scene_meta,
        mujoco_dir=mujoco_dir,
        vis_mesh_path=vis_mesh_path,
        col_mesh_paths=col_mesh_paths,
        belt_axis_world=belt_axis_world,
        cfg=cfg,
    )
    scene_tree = ET.ElementTree(scene_root)
    ET.indent(scene_tree, space="  ")
    scene_tree.write(scene_xml_path, encoding="utf-8", xml_declaration=False)

    if cfg.validate_compile:
        mujoco.MjModel.from_xml_path(str(robot_xml_path))
        mujoco.MjModel.from_xml_path(str(scene_xml_path))

    return MujocoExportResult(
        scene_dir=resolved_scene_dir,
        mujoco_dir=mujoco_dir,
        robot_xml_path=robot_xml_path,
        scene_xml_path=scene_xml_path,
        actuated_joint_names=[info.name for info in elements.actuated_joints],
        fixed_leg_joint_names=list(LOWER_BODY_LEG_JOINTS),
        collision_hull_count=len(col_mesh_paths),
        has_visual_obstacles=vis_mesh_path is not None,
        camera_name=D435_CAMERA_NAME,
        camera_resolution=(elements.camera_width, elements.camera_height),
        camera_fovy_deg=elements.camera_fovy_deg,
    )

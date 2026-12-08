"""MuJoCo conveyor workstation scene composition and export."""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import trimesh

from g1_scene_reconstructor.io import (
    load_scene_meta,
    resolve_item_asset_paths,
    resolve_obstacle_asset_paths,
    select_scene_items,
)
from g1_scene_reconstructor.mujoco_robot import (
    D435_CAMERA_NAME,
    DEFAULT_CAMERA_HEIGHT,
    DEFAULT_CAMERA_WIDTH,
    LOWER_BODY_LEG_JOINTS,
    _DerivedUpperBodyElements,
    _add_visual_global,
    _append_robot_footer_sections,
    _clone_element,
    _create_mjcf_root,
    _derive_and_write_upper_body_xml,
    _format_floats,
    _relative_posix_path,
    _rot_to_wxyz,
    _write_mjcf_xml,
    derive_upper_body_g1_xml,
    find_default_g1_mjcf,
)
from g1_scene_reconstructor.types import (
    ItemCatalogEntry,
    MujocoExportConfig,
    MujocoExportResult,
    SceneMeta,
)

CONVEYOR_BELT_BODY_NAME = "conveyor_belt"
CONVEYOR_BELT_GEOM_NAME = "conveyor_belt_geom"
CONVEYOR_BELT_JOINT_NAME = "conveyor_belt_slide"
CONVEYOR_BELT_ACTUATOR_NAME = "conveyor_belt_vel"
CUSTOM_BELT_SPEED_NAME = "belt_speed_mps"
CUSTOM_BELT_AXIS_NAME = "belt_travel_axis_world"
CUSTOM_CAMERA_RES_NAME = "d435_color_resolution"

__all__ = [
    "CONVEYOR_BELT_ACTUATOR_NAME",
    "CONVEYOR_BELT_BODY_NAME",
    "CONVEYOR_BELT_GEOM_NAME",
    "CONVEYOR_BELT_JOINT_NAME",
    "CUSTOM_BELT_AXIS_NAME",
    "CUSTOM_BELT_SPEED_NAME",
    "CUSTOM_CAMERA_RES_NAME",
    "D435_CAMERA_NAME",
    "DEFAULT_CAMERA_HEIGHT",
    "DEFAULT_CAMERA_WIDTH",
    "LOWER_BODY_LEG_JOINTS",
    "derive_upper_body_g1_xml",
    "export_mujoco_scene",
    "find_default_g1_mjcf",
]


@dataclass(frozen=True)
class _ResolvedItemAssets:
    entry: ItemCatalogEntry
    visual_mesh_path: Optional[Path]
    collision_mesh_paths: Sequence[Path]
    hull_masses_kg: Sequence[float]


def _compute_hull_masses(
    col_paths: Sequence[Path], total_mass_kg: float
) -> List[float]:
    """Distribute item mass across convex collision hulls proportional to volume."""
    if not col_paths:
        return []
    volumes: List[float] = []
    for path in col_paths:
        mesh = trimesh.load(str(path), force="mesh")
        vol = abs(float(mesh.volume)) if isinstance(mesh, trimesh.Trimesh) else 0.0
        volumes.append(vol if np.isfinite(vol) and vol > 0.0 else 0.0)
    total_vol = sum(volumes)
    if total_vol > 1e-12:
        raw = [float(total_mass_kg) * (v / total_vol) for v in volumes]
        min_floor = float(total_mass_kg) * 1e-4
        clamped = [max(m, min_floor) for m in raw]
        scale = float(total_mass_kg) / sum(clamped)
        return [m * scale for m in clamped]
    uniform = float(total_mass_kg) / float(len(col_paths))
    return [uniform] * len(col_paths)


def _build_scene_xml(
    *,
    elements: _DerivedUpperBodyElements,
    scene_meta: SceneMeta,
    mujoco_dir: Path,
    vis_mesh_path: Optional[Path],
    col_mesh_paths: Sequence[Path],
    resolved_items: Sequence[_ResolvedItemAssets],
    belt_axis_world: np.ndarray,
    cfg: MujocoExportConfig,
) -> ET.Element:
    belt = scene_meta.conveyor_belt
    # Anchor the belt top surface at top_z_world so editing thickness preserves Z.
    belt_center = belt.anchored_center_world()
    r_wb = np.asarray(belt.T_world_belt[:3, :3], dtype=np.float64)
    belt_axis_local = r_wb.T @ belt_axis_world
    belt_axis_local = belt_axis_local / float(np.linalg.norm(belt_axis_local))

    root = _create_mjcf_root(f"{scene_meta.scene_name}_workstation", cfg)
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
    _add_visual_global(
        visual_el,
        elements.camera.width,
        elements.camera.height,
        extra_attribs={"azimuth": "-140", "elevation": "-20"},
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
            "data": f"{elements.camera.width} {elements.camera.height}",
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
    for item in resolved_items:
        if item.visual_mesh_path is not None:
            ET.SubElement(
                asset_el,
                "mesh",
                {
                    "name": f"item_{item.entry.name}_visual",
                    "file": _relative_posix_path(item.visual_mesh_path, mujoco_dir),
                },
            )
        for idx, col_path in enumerate(item.collision_mesh_paths):
            ET.SubElement(
                asset_el,
                "mesh",
                {
                    "name": f"item_{item.entry.name}_col_{idx:03d}",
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

    item_qpos_suffix: List[float] = []
    for item in resolved_items:
        entry = item.entry
        qx, qy, qz, qw = entry.resting_pose.orientation_xyzw
        quat_wxyz = (qw, qx, qy, qz)
        item_body = ET.SubElement(
            worldbody_el,
            "body",
            {
                "name": f"item_{entry.name}",
                "pos": _format_floats(entry.resting_pose.position, precision=7),
                "quat": _format_floats(quat_wxyz, precision=8),
            },
        )
        ET.SubElement(item_body, "freejoint", {"name": f"item_{entry.name}_free"})
        if item.visual_mesh_path is not None:
            ET.SubElement(
                item_body,
                "geom",
                {
                    "name": f"item_{entry.name}_visual",
                    "type": "mesh",
                    "mesh": f"item_{entry.name}_visual",
                    "contype": "0",
                    "conaffinity": "0",
                    "group": "1",
                    "mass": "0",
                    "rgba": _format_floats(entry.color_rgba, precision=4),
                },
            )
        fric_str = _format_floats(entry.friction, precision=6)
        for idx, hull_mass in enumerate(item.hull_masses_kg):
            ET.SubElement(
                item_body,
                "geom",
                {
                    "name": f"item_{entry.name}_col_{idx:03d}",
                    "type": "mesh",
                    "mesh": f"item_{entry.name}_col_{idx:03d}",
                    "group": "3",
                    "mass": f"{float(hull_mass):g}",
                    "friction": fric_str,
                    "rgba": "0.85 0.45 0.2 0.4",
                },
            )
        item_qpos_suffix.extend([float(v) for v in entry.resting_pose.position])
        item_qpos_suffix.extend([float(v) for v in quat_wxyz])

    scene_excludes = list(elements.contact_excludes)
    world_belt_exclude = ("world", CONVEYOR_BELT_BODY_NAME)
    if world_belt_exclude not in scene_excludes:
        scene_excludes.append(world_belt_exclude)

    belt_actuator = ET.Element(
        "velocity",
        {
            "name": CONVEYOR_BELT_ACTUATOR_NAME,
            "joint": CONVEYOR_BELT_JOINT_NAME,
            "kv": f"{cfg.belt_velocity_kv:g}",
        },
    )
    _append_robot_footer_sections(
        root,
        elements,
        contact_excludes=scene_excludes,
        extra_actuators=(belt_actuator,),
        home_qpos_suffix=(0.0, *item_qpos_suffix),
        home_ctrl_suffix=(float(belt.belt_speed_mps),),
    )
    return root


def export_mujoco_scene(
    scene_dir: Path | str,
    *,
    output_dir: Optional[Path | str] = None,
    g1_mjcf_path: Optional[Path | str] = None,
    urdf_path: Optional[Path | str] = None,
    items: Optional[Sequence[str]] = None,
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

    vis_mesh_path, col_mesh_paths = resolve_obstacle_asset_paths(
        resolved_scene_dir, scene_meta
    )
    selected_entries = select_scene_items(scene_meta, items)
    resolved_items: List[_ResolvedItemAssets] = []
    for entry in selected_entries:
        item_vis, item_cols = resolve_item_asset_paths(
            resolved_scene_dir, entry, require_visual=True
        )
        hull_masses = _compute_hull_masses(item_cols, entry.mass_kg)
        resolved_items.append(
            _ResolvedItemAssets(
                entry=entry,
                visual_mesh_path=item_vis,
                collision_mesh_paths=item_cols,
                hull_masses_kg=hull_masses,
            )
        )

    scene_root = _build_scene_xml(
        elements=elements,
        scene_meta=scene_meta,
        mujoco_dir=mujoco_dir,
        vis_mesh_path=vis_mesh_path,
        col_mesh_paths=col_mesh_paths,
        resolved_items=resolved_items,
        belt_axis_world=belt_axis_world,
        cfg=cfg,
    )
    _write_mjcf_xml(scene_root, scene_xml_path)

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
        camera_resolution=(elements.camera.width, elements.camera.height),
        camera_fovy_deg=elements.camera.fovy_deg,
        spawned_item_names=[item.entry.name for item in resolved_items],
    )

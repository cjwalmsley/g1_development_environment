"""Open3D 3D alignment preview builder and viewer launcher."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import open3d as o3d

from g1_scene_reconstructor.io import load_scene_meta
from g1_scene_reconstructor.kinematics import compute_g1_link_transforms
from g1_scene_reconstructor.types import SceneMeta

SKELETON_EDGES: Tuple[Tuple[str, str], ...] = (
    ("pelvis", "torso_link"),
    ("torso_link", "mid360_link"),
    ("torso_link", "left_shoulder_pitch_link"),
    ("left_shoulder_pitch_link", "left_shoulder_roll_link"),
    ("left_shoulder_roll_link", "left_elbow_link"),
    ("left_elbow_link", "left_wrist_yaw_link"),
    ("left_wrist_yaw_link", "left_hand_palm_link"),
    ("torso_link", "right_shoulder_pitch_link"),
    ("right_shoulder_pitch_link", "right_shoulder_roll_link"),
    ("right_shoulder_roll_link", "right_elbow_link"),
    ("right_elbow_link", "right_wrist_yaw_link"),
    ("right_wrist_yaw_link", "right_hand_palm_link"),
    ("pelvis", "left_hip_roll_link"),
    ("left_hip_roll_link", "left_knee_link"),
    ("left_knee_link", "left_ankle_roll_link"),
    ("pelvis", "right_hip_roll_link"),
    ("right_hip_roll_link", "right_knee_link"),
    ("right_knee_link", "right_ankle_roll_link"),
)


@dataclass
class PreviewGeometries:
    """Named Open3D geometries representing a reconstructed scene."""

    fused_cloud: o3d.geometry.PointCloud
    floor_plane: o3d.geometry.TriangleMesh
    conveyor_belt_box: o3d.geometry.OrientedBoundingBox
    belt_travel_arrow: o3d.geometry.TriangleMesh
    world_frame: o3d.geometry.TriangleMesh
    pelvis_frame: o3d.geometry.TriangleMesh
    obstacle_mesh: Optional[o3d.geometry.TriangleMesh] = None
    roi_box: Optional[o3d.geometry.AxisAlignedBoundingBox] = None
    robot_skeleton: Optional[o3d.geometry.LineSet] = None

    def as_list(self) -> List[o3d.geometry.Geometry]:
        """Return all non-None geometries in display order."""
        items: List[o3d.geometry.Geometry] = [
            self.fused_cloud,
            self.floor_plane,
            self.conveyor_belt_box,
            self.belt_travel_arrow,
            self.world_frame,
            self.pelvis_frame,
        ]
        if self.obstacle_mesh is not None:
            items.append(self.obstacle_mesh)
        if self.roi_box is not None:
            items.append(self.roi_box)
        if self.robot_skeleton is not None:
            items.append(self.robot_skeleton)
        return items


def _rotation_from_z_to_vec(direction: np.ndarray) -> np.ndarray:
    """Return 3x3 rotation mapping +Z onto normalized direction."""
    z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-12:
        return np.eye(3, dtype=np.float64)
    target = direction / norm
    dot = float(np.clip(np.dot(z, target), -1.0, 1.0))
    if dot > 1.0 - 1e-9:
        return np.eye(3, dtype=np.float64)
    if dot < -1.0 + 1e-9:
        return np.diag([1.0, -1.0, -1.0])
    v = np.cross(z, target)
    s = float(np.linalg.norm(v))
    vx = np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )
    return np.asarray(
        np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - dot) / (s * s)),
        dtype=np.float64,
    )


def _build_floor_mesh(
    size_x: float = 3.0, size_y: float = 3.0
) -> o3d.geometry.TriangleMesh:
    mesh = o3d.geometry.TriangleMesh.create_box(
        width=size_x, height=size_y, depth=0.004
    )
    mesh.translate([-0.3 * size_x, -0.5 * size_y, -0.004])
    mesh.paint_uniform_color([0.35, 0.40, 0.45])
    mesh.compute_vertex_normals()
    return mesh


def _build_robot_skeleton(scene_meta: SceneMeta) -> o3d.geometry.LineSet:
    link_tfs = compute_g1_link_transforms(scene_meta.standing_joints)
    t_wp = scene_meta.T_world_pelvis

    points: List[np.ndarray] = []
    name_to_idx: Dict[str, int] = {}
    lines: List[List[int]] = []

    for parent, child in SKELETON_EDGES:
        if parent not in link_tfs or child not in link_tfs:
            continue
        for link_name in (parent, child):
            if link_name not in name_to_idx:
                pos_pelvis = link_tfs[link_name][:3, 3]
                pos_world = t_wp[:3, :3] @ pos_pelvis + t_wp[:3, 3]
                name_to_idx[link_name] = len(points)
                points.append(pos_world)
        lines.append([name_to_idx[parent], name_to_idx[child]])

    line_set = o3d.geometry.LineSet()
    if points:
        line_set.points = o3d.utility.Vector3dVector(np.stack(points, axis=0))
        line_set.lines = o3d.utility.Vector2iVector(np.asarray(lines, dtype=np.int32))
        line_set.colors = o3d.utility.Vector3dVector(
            np.tile(np.array([[0.1, 0.9, 0.2]]), (len(lines), 1))
        )
    return line_set


def build_preview_geometries(
    scene_dir: Path | str,
    *,
    show_roi: bool = True,
    show_skeleton: bool = True,
    show_obstacle_mesh: bool = True,
) -> PreviewGeometries:
    """Build Open3D overlay geometries for a reconstructed scene directory."""
    root = Path(scene_dir)
    scene_meta = load_scene_meta(root / "scene_meta.yaml")

    cloud_rel = str(scene_meta.artifacts.get("fused_cloud", "fused_world.ply"))
    cloud_path = root / cloud_rel
    if cloud_path.is_file():
        fused_cloud = o3d.io.read_point_cloud(cloud_path)
    else:
        fused_cloud = o3d.geometry.PointCloud()

    floor_plane = _build_floor_mesh()

    belt = scene_meta.conveyor_belt
    conveyor_belt_box = o3d.geometry.OrientedBoundingBox(
        center=belt.T_world_belt[:3, 3],
        R=belt.T_world_belt[:3, :3],
        extent=np.asarray(belt.size_xyz, dtype=np.float64),
    )
    conveyor_belt_box.color = np.array([1.0, 0.55, 0.0], dtype=np.float64)

    belt_travel_arrow = o3d.geometry.TriangleMesh.create_arrow(
        cylinder_radius=0.012,
        cone_radius=0.028,
        cylinder_height=0.22,
        cone_height=0.07,
    )
    travel_dir = np.asarray(belt.belt_travel_axis, dtype=np.float64)
    belt_travel_arrow.rotate(
        _rotation_from_z_to_vec(travel_dir), center=(0.0, 0.0, 0.0)
    )
    arrow_origin = belt.T_world_belt[:3, 3] + np.array(
        [0.0, 0.0, 0.5 * belt.size_xyz[2] + 0.05], dtype=np.float64
    )
    belt_travel_arrow.translate(arrow_origin)
    belt_travel_arrow.paint_uniform_color([1.0, 0.2, 0.1])
    belt_travel_arrow.compute_vertex_normals()

    world_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=0.25, origin=[0.0, 0.0, 0.0]
    )
    pelvis_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.20)
    pelvis_frame.transform(scene_meta.T_world_pelvis)

    obstacle_mesh: Optional[o3d.geometry.TriangleMesh] = None
    if show_obstacle_mesh:
        vis_rel = scene_meta.artifacts.get("static_obstacles_visual_mesh")
        if isinstance(vis_rel, str) and vis_rel:
            mesh_path = root / vis_rel
            if mesh_path.is_file():
                loaded_mesh = o3d.io.read_triangle_mesh(mesh_path)
                if len(loaded_mesh.triangles) > 0:
                    if not loaded_mesh.has_vertex_normals():
                        loaded_mesh.compute_vertex_normals()
                    obstacle_mesh = loaded_mesh

    roi_box: Optional[o3d.geometry.AxisAlignedBoundingBox] = None
    if show_roi:
        roi = scene_meta.workspace_roi
        roi_box = o3d.geometry.AxisAlignedBoundingBox(
            min_bound=np.array([roi.x_min, roi.y_min, roi.z_min], dtype=np.float64),
            max_bound=np.array([roi.x_max, roi.y_max, roi.z_max], dtype=np.float64),
        )
        roi_box.color = np.array([0.2, 0.85, 0.95], dtype=np.float64)

    robot_skeleton: Optional[o3d.geometry.LineSet] = None
    if show_skeleton:
        robot_skeleton = _build_robot_skeleton(scene_meta)

    return PreviewGeometries(
        fused_cloud=fused_cloud,
        floor_plane=floor_plane,
        conveyor_belt_box=conveyor_belt_box,
        belt_travel_arrow=belt_travel_arrow,
        world_frame=world_frame,
        pelvis_frame=pelvis_frame,
        obstacle_mesh=obstacle_mesh,
        roi_box=roi_box,
        robot_skeleton=robot_skeleton,
    )


def preview_scene(
    scene_dir: Path | str,
    *,
    headless: bool = False,
    show_roi: bool = True,
    show_skeleton: bool = True,
    show_obstacle_mesh: bool = True,
) -> PreviewGeometries:
    """Render interactive Open3D alignment preview unless headless=True."""
    geometries = build_preview_geometries(
        scene_dir,
        show_roi=show_roi,
        show_skeleton=show_skeleton,
        show_obstacle_mesh=show_obstacle_mesh,
    )
    if not headless:
        o3d.visualization.draw_geometries(
            geometries.as_list(),
            window_name=f"G1 Scene Preview: {Path(scene_dir).name}",
            width=1280,
            height=720,
        )
    return geometries

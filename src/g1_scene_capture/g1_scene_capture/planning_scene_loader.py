"""ROS 2 node loading an exported MoveIt 2 scene bundle into /planning_scene."""

from pathlib import Path
import struct
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from geometry_msgs.msg import Point, Pose, TransformStamped
from moveit_msgs.msg import CollisionObject, ObjectColor, PlanningScene
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from shape_msgs.msg import Mesh, MeshTriangle, SolidPrimitive
from std_msgs.msg import ColorRGBA
import tf2_ros
import yaml

from g1_scene_capture.bundle_contract import (
    DEFAULT_SCENES_ROOT,
    MOVEIT_SCENE_SCHEMA_VERSION,
    TARGET_ROOT_FRAME,
    TOPIC_PLANNING_SCENE,
    WORLD_FRAME,
)
from g1_scene_capture.tf_math import rotation_matrix_to_quaternion_xyzw


def resolve_scene_yaml_path(
    scene: str, scenes_root: str = DEFAULT_SCENES_ROOT
) -> Path:
    """Resolve a scene name or path to an existing MoveIt scene.yaml file."""
    scene_arg = str(scene).strip()
    if not scene_arg:
        raise ValueError("Parameter 'scene' must be non-empty")

    raw_path = Path(scene_arg)
    candidates: List[Path] = []
    if raw_path.is_file():
        candidates.append(raw_path)
    elif raw_path.is_dir():
        candidates.append(raw_path / "scene.yaml")
        candidates.append(raw_path / "moveit" / "scene.yaml")

    root_path = Path(scenes_root)
    candidates.append(root_path / scene_arg / "moveit" / "scene.yaml")

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Could not locate MoveIt scene.yaml for scene='{scene_arg}' "
        f"(searched: {searched})"
    )


def _deduplicate_stl_triangles(
    raw_verts: np.ndarray, tri_count: int, format_label: str
) -> Tuple[np.ndarray, np.ndarray]:
    """Validate finiteness and deduplicate STL triangle vertices."""
    if not np.all(np.isfinite(raw_verts)):
        raise ValueError(f"{format_label} STL contains non-finite vertex coordinates")
    vertices, inverse = np.unique(raw_verts, axis=0, return_inverse=True)
    faces = inverse.reshape(tri_count, 3).astype(np.uint32)
    return vertices, faces


def _load_binary_stl(data: bytes, tri_count: int) -> Tuple[np.ndarray, np.ndarray]:
    """Decode binary STL bytes into deduplicated (V, 3) vertices and (F, 3) faces."""
    tri_dtype = np.dtype(
        [
            ("normal", "<f4", (3,)),
            ("vertices", "<f4", (3, 3)),
            ("attr", "<u2"),
        ]
    )
    records = np.frombuffer(data, dtype=tri_dtype, offset=84, count=tri_count)
    raw_verts = records["vertices"].reshape(-1, 3).astype(np.float64)
    return _deduplicate_stl_triangles(raw_verts, tri_count, "Binary")


def _load_ascii_stl(text: str) -> Tuple[np.ndarray, np.ndarray]:
    """Decode ASCII STL text into deduplicated (V, 3) vertices and (F, 3) faces."""
    verts_list: List[List[float]] = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if stripped.lower().startswith("vertex "):
            parts = stripped.split()
            if len(parts) != 4:
                raise ValueError(f"Malformed ASCII STL vertex line: '{raw_line}'")
            verts_list.append([float(parts[1]), float(parts[2]), float(parts[3])])

    if not verts_list or len(verts_list) % 3 != 0:
        raise ValueError(
            f"ASCII STL has invalid vertex count ({len(verts_list)}; expected multiple of 3)"
        )

    raw_verts = np.asarray(verts_list, dtype=np.float64)
    return _deduplicate_stl_triangles(raw_verts, len(raw_verts) // 3, "ASCII")


def load_stl_mesh(stl_path: Path | str) -> Tuple[np.ndarray, np.ndarray]:
    """Load a binary or ASCII STL file into deduplicated vertices and triangle indices."""
    path = Path(stl_path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing STL mesh file: {path}")

    data = path.read_bytes()
    if len(data) >= 84:
        tri_count = struct.unpack("<I", data[80:84])[0]
        if tri_count > 0 and len(data) == 84 + 50 * tri_count:
            return _load_binary_stl(data, tri_count)

    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Unrecognized binary STL layout in {path}") from exc
    return _load_ascii_stl(text)


def load_moveit_scene_bundle(scene_yaml_path: Path | str) -> Dict[str, Any]:
    """Load and validate a MoveIt scene.yaml export manifest."""
    yaml_path = Path(scene_yaml_path)
    with open(yaml_path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid MoveIt scene.yaml mapping at {yaml_path}")

    schema_version = int(data.get("schema_version", 0))
    if schema_version != MOVEIT_SCENE_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported MoveIt scene schema_version={schema_version}; "
            f"expected {MOVEIT_SCENE_SCHEMA_VERSION}"
        )

    t_wp = np.asarray(data["T_world_pelvis"], dtype=np.float64)
    if t_wp.shape != (4, 4) or not np.all(np.isfinite(t_wp)):
        raise ValueError(f"T_world_pelvis must be a finite 4x4 matrix, got {t_wp.shape}")

    return data


def _pose_from_dict(pose_dict: Mapping[str, Any]) -> Pose:
    """Build a geometry_msgs/Pose from position and orientation_xyzw."""
    pos = pose_dict.get("position", [0.0, 0.0, 0.0])
    quat = pose_dict.get("orientation_xyzw", [0.0, 0.0, 0.0, 1.0])
    pose = Pose()
    pose.position.x = float(pos[0])
    pose.position.y = float(pos[1])
    pose.position.z = float(pos[2])
    pose.orientation.x = float(quat[0])
    pose.orientation.y = float(quat[1])
    pose.orientation.z = float(quat[2])
    pose.orientation.w = float(quat[3])
    return pose


def _color_from_rgba(object_id: str, rgba: Sequence[float]) -> ObjectColor:
    """Build a moveit_msgs/ObjectColor from an [r, g, b, a] sequence."""
    oc = ObjectColor()
    oc.id = str(object_id)
    oc.color = ColorRGBA(
        r=float(rgba[0]),
        g=float(rgba[1]),
        b=float(rgba[2]),
        a=float(rgba[3]) if len(rgba) >= 4 else 1.0,
    )
    return oc


def _matrix_to_transform_stamped(
    matrix: np.ndarray,
    frame_id: str,
    child_frame_id: str,
    stamp: Any,
) -> TransformStamped:
    """Convert a 4x4 SE(3) matrix into a geometry_msgs/TransformStamped."""
    qx, qy, qz, qw = rotation_matrix_to_quaternion_xyzw(matrix[:3, :3])
    tf_msg = TransformStamped()
    tf_msg.header.stamp = stamp
    tf_msg.header.frame_id = frame_id
    tf_msg.child_frame_id = child_frame_id
    tf_msg.transform.translation.x = float(matrix[0, 3])
    tf_msg.transform.translation.y = float(matrix[1, 3])
    tf_msg.transform.translation.z = float(matrix[2, 3])
    tf_msg.transform.rotation.x = qx
    tf_msg.transform.rotation.y = qy
    tf_msg.transform.rotation.z = qz
    tf_msg.transform.rotation.w = qw
    return tf_msg


def _build_bundle_transform(
    bundle: Mapping[str, Any], stamp: Any, *, invert: bool
) -> TransformStamped:
    """Build a world/pelvis TransformStamped (inverted for MoveIt fixed transforms)."""
    t_wp = np.asarray(bundle["T_world_pelvis"], dtype=np.float64)
    matrix = np.linalg.inv(t_wp) if invert else t_wp
    return _matrix_to_transform_stamped(
        matrix,
        str(bundle.get("frame_id", WORLD_FRAME)),
        str(bundle.get("robot_root_frame", TARGET_ROOT_FRAME)),
        stamp,
    )


def build_world_to_pelvis_transform(
    bundle: Mapping[str, Any], stamp: Any
) -> TransformStamped:
    """Construct the static TransformStamped from world to pelvis."""
    return _build_bundle_transform(bundle, stamp, invert=False)


def build_fixed_frame_transform(
    bundle: Mapping[str, Any], stamp: Any
) -> TransformStamped:
    """Construct MoveIt fixed_frame_transforms entry (T_pelvis_world)."""
    # MoveIt's Transforms::setTransform checks child_frame_id == target_frame
    # ('pelvis') and stores T_pelvis_world under key header.frame_id ('world').
    return _build_bundle_transform(bundle, stamp, invert=True)


def _init_collision_object(
    entry: Mapping[str, Any], frame_id: str, stamp: Any
) -> CollisionObject:
    """Create a base CollisionObject with header, id, and ADD operation."""
    co = CollisionObject()
    co.header.stamp = stamp
    co.header.frame_id = frame_id
    co.id = str(entry["id"])
    co.operation = CollisionObject.ADD
    return co


def _maybe_append_color(
    object_colors: List[ObjectColor], object_id: str, entry: Mapping[str, Any]
) -> None:
    """Append an ObjectColor if the manifest entry provides color_rgba."""
    rgba = entry.get("color_rgba")
    if rgba is not None:
        object_colors.append(_color_from_rgba(object_id, rgba))


def build_planning_scene_msg(
    bundle: Mapping[str, Any], bundle_dir: Path | str, stamp: Any
) -> PlanningScene:
    """Build a diff PlanningScene message containing primitives and STL meshes."""
    resolved_dir = Path(bundle_dir)
    frame_id = str(bundle.get("frame_id", WORLD_FRAME))

    scene_msg = PlanningScene()
    scene_msg.name = str(bundle.get("scene_name", "captured_scene"))
    scene_msg.is_diff = True
    scene_msg.robot_state.is_diff = True
    scene_msg.fixed_frame_transforms = [build_fixed_frame_transform(bundle, stamp)]

    collision_objects: List[CollisionObject] = []
    object_colors: List[ObjectColor] = []

    for prim_entry in bundle.get("primitives", []) or []:
        prim_type = str(prim_entry.get("type", "")).lower()
        if prim_type != "box":
            raise ValueError(f"Unsupported primitive type '{prim_type}'")
        dims = [float(v) for v in prim_entry["dimensions"]]
        if len(dims) != 3 or any(d <= 0.0 for d in dims):
            raise ValueError(
                f"Box primitive '{prim_entry.get('id')}' requires 3 positive dimensions"
            )

        co = _init_collision_object(prim_entry, frame_id, stamp)
        solid = SolidPrimitive()
        solid.type = SolidPrimitive.BOX
        solid.dimensions = dims
        co.primitives.append(solid)
        co.primitive_poses.append(_pose_from_dict(prim_entry.get("pose", {})))
        collision_objects.append(co)
        _maybe_append_color(object_colors, co.id, prim_entry)

    for mesh_entry in bundle.get("meshes", []) or []:
        stl_path = resolved_dir / str(mesh_entry["file"])
        vertices, faces = load_stl_mesh(stl_path)

        scale_raw = mesh_entry.get("scale", [1.0, 1.0, 1.0])
        scale = np.asarray([float(v) for v in scale_raw], dtype=np.float64)
        scaled_verts = vertices * scale

        mesh_msg = Mesh()
        mesh_msg.vertices = [
            Point(x=float(v[0]), y=float(v[1]), z=float(v[2])) for v in scaled_verts
        ]
        mesh_msg.triangles = [
            MeshTriangle(vertex_indices=[int(f[0]), int(f[1]), int(f[2])])
            for f in faces
        ]

        co = _init_collision_object(mesh_entry, frame_id, stamp)
        co.meshes.append(mesh_msg)
        co.mesh_poses.append(_pose_from_dict(mesh_entry.get("pose", {})))
        collision_objects.append(co)
        _maybe_append_color(object_colors, co.id, mesh_entry)

    scene_msg.world.collision_objects = collision_objects
    scene_msg.object_colors = object_colors
    return scene_msg


class PlanningSceneLoaderNode(Node):
    """Load an exported MoveIt bundle, broadcast world->pelvis TF, and publish scene."""

    def __init__(self, **kwargs: Any) -> None:
        """Initialise parameters, load MoveIt bundle, and start publishing."""
        super().__init__("planning_scene_loader", **kwargs)

        self.declare_parameter("scene", "")
        self.declare_parameter("scenes_root", DEFAULT_SCENES_ROOT)
        self.declare_parameter("republish_period_sec", 1.0)

        scene_param = str(self.get_parameter("scene").value)
        scenes_root_param = str(self.get_parameter("scenes_root").value)
        republish_period = float(self.get_parameter("republish_period_sec").value)

        scene_yaml_path = resolve_scene_yaml_path(scene_param, scenes_root_param)
        bundle = load_moveit_scene_bundle(scene_yaml_path)

        now = self.get_clock().now().to_msg()
        self._static_tf = build_world_to_pelvis_transform(bundle, now)
        self._planning_scene = build_planning_scene_msg(
            bundle, scene_yaml_path.parent, now
        )

        self._tf_broadcaster = tf2_ros.StaticTransformBroadcaster(self)
        self._tf_broadcaster.sendTransform(self._static_tf)

        qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._scene_pub = self.create_publisher(
            PlanningScene, TOPIC_PLANNING_SCENE, qos
        )
        self._publish_scene()

        self._timer: Optional[Any] = None
        if republish_period > 0.0:
            self._timer = self.create_timer(republish_period, self._publish_scene)

        self.get_logger().info(
            f"Loaded MoveIt scene '{self._planning_scene.name}' from "
            f"{scene_yaml_path} ({len(self._planning_scene.world.collision_objects)} "
            "collision objects)"
        )

    def _publish_scene(self) -> None:
        """Publish the cached PlanningScene diff with a fresh timestamp."""
        now = self.get_clock().now().to_msg()
        for fixed_tf in self._planning_scene.fixed_frame_transforms:
            fixed_tf.header.stamp = now
        for co in self._planning_scene.world.collision_objects:
            co.header.stamp = now
        self._scene_pub.publish(self._planning_scene)


def main(args: Optional[Sequence[str]] = None) -> None:
    """Entry point for the planning_scene_loader ROS 2 node."""
    rclpy.init(args=args)
    node = PlanningSceneLoaderNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

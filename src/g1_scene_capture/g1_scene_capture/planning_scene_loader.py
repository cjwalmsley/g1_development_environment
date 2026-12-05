"""ROS 2 node loading an exported MoveIt 2 scene bundle into /planning_scene."""

from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

from geometry_msgs.msg import Point, Pose, TransformStamped
from moveit_msgs.msg import CollisionObject, ObjectColor, PlanningScene
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from shape_msgs.msg import Mesh, MeshTriangle, SolidPrimitive
from std_msgs.msg import ColorRGBA
import tf2_ros

from g1_scene_capture.bundle_contract import (
    DEFAULT_SCENES_ROOT,
    TOPIC_PLANNING_SCENE,
)
from g1_scene_capture.moveit_scene_bundle import (
    MoveItBoxPrimitive,
    MoveItItemAsset,
    MoveItMeshAsset,
    MoveItPose,
    MoveItSceneBundle,
    load_moveit_scene_bundle,
    resolve_scene_yaml_path,
)
from g1_scene_capture.stl_io import load_stl_mesh
from g1_scene_capture.tf_math import rotation_matrix_to_quaternion_xyzw


def _pose_to_msg(pose_data: MoveItPose) -> Pose:
    """Convert a ROS-free MoveItPose into a geometry_msgs/Pose message."""
    pose = Pose()
    pose.position.x = pose_data.position[0]
    pose.position.y = pose_data.position[1]
    pose.position.z = pose_data.position[2]
    pose.orientation.x = pose_data.orientation_xyzw[0]
    pose.orientation.y = pose_data.orientation_xyzw[1]
    pose.orientation.z = pose_data.orientation_xyzw[2]
    pose.orientation.w = pose_data.orientation_xyzw[3]
    return pose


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
    bundle: MoveItSceneBundle, stamp: Any, *, invert: bool
) -> TransformStamped:
    """Build a world/pelvis TransformStamped (inverted for MoveIt fixed transforms)."""
    matrix = np.linalg.inv(bundle.T_world_pelvis) if invert else bundle.T_world_pelvis
    return _matrix_to_transform_stamped(
        matrix,
        bundle.frame_id,
        bundle.robot_root_frame,
        stamp,
    )


def build_world_to_pelvis_transform(
    bundle: MoveItSceneBundle, stamp: Any
) -> TransformStamped:
    """Construct the static TransformStamped from world to pelvis."""
    return _build_bundle_transform(bundle, stamp, invert=False)


def build_fixed_frame_transform(
    bundle: MoveItSceneBundle, stamp: Any
) -> TransformStamped:
    """Construct MoveIt fixed_frame_transforms entry (T_pelvis_world)."""
    # MoveIt's Transforms::setTransform checks child_frame_id == target_frame
    # ('pelvis') and stores T_pelvis_world under key header.frame_id ('world').
    return _build_bundle_transform(bundle, stamp, invert=True)


def _init_collision_object(
    object_id: str, frame_id: str, stamp: Any
) -> CollisionObject:
    """Create a base CollisionObject with header, id, and ADD operation."""
    co = CollisionObject()
    co.header.stamp = stamp
    co.header.frame_id = frame_id
    co.id = object_id
    co.operation = CollisionObject.ADD
    return co


def _build_box_collision_object(
    prim: MoveItBoxPrimitive, frame_id: str, stamp: Any
) -> CollisionObject:
    """Convert a MoveItBoxPrimitive into a MoveIt CollisionObject."""
    co = _init_collision_object(prim.object_id, frame_id, stamp)
    solid = SolidPrimitive()
    solid.type = SolidPrimitive.BOX
    solid.dimensions = list(prim.dimensions)
    co.primitives.append(solid)
    co.primitive_poses.append(_pose_to_msg(prim.pose))
    return co


def _load_scaled_mesh_msg(stl_path: Path, scale: Tuple[float, float, float]) -> Mesh:
    """Load an STL file and convert it into a scaled shape_msgs/Mesh."""
    vertices, faces = load_stl_mesh(stl_path)
    scale_arr = np.asarray(scale, dtype=np.float64)
    scaled_verts = vertices * scale_arr

    mesh_msg = Mesh()
    mesh_msg.vertices = [
        Point(x=float(v[0]), y=float(v[1]), z=float(v[2])) for v in scaled_verts
    ]
    mesh_msg.triangles = [
        MeshTriangle(vertex_indices=[int(f[0]), int(f[1]), int(f[2])]) for f in faces
    ]
    return mesh_msg


def _build_mesh_collision_object(
    mesh_asset: MoveItMeshAsset,
    bundle_dir: Path,
    frame_id: str,
    stamp: Any,
) -> CollisionObject:
    """Load an STL asset and convert it into a MoveIt CollisionObject."""
    co = _init_collision_object(mesh_asset.object_id, frame_id, stamp)
    co.meshes.append(
        _load_scaled_mesh_msg(bundle_dir / mesh_asset.file_rel, mesh_asset.scale)
    )
    co.mesh_poses.append(_pose_to_msg(mesh_asset.pose))
    return co


def _build_item_collision_object(
    item_asset: MoveItItemAsset,
    bundle_dir: Path,
    frame_id: str,
    stamp: Any,
) -> CollisionObject:
    """Convert a multi-hull MoveItItemAsset into one named CollisionObject."""
    co = _init_collision_object(item_asset.object_id, frame_id, stamp)
    pose_msg = _pose_to_msg(item_asset.pose)
    for rel_path in item_asset.mesh_files:
        co.meshes.append(_load_scaled_mesh_msg(bundle_dir / rel_path, item_asset.scale))
        co.mesh_poses.append(pose_msg)
    return co


def _maybe_append_color(
    object_colors: List[ObjectColor],
    object_id: str,
    rgba: Optional[Tuple[float, float, float, float]],
) -> None:
    """Append an ObjectColor when rgba is provided."""
    if rgba is None:
        return
    oc = ObjectColor()
    oc.id = object_id
    oc.color = ColorRGBA(r=rgba[0], g=rgba[1], b=rgba[2], a=rgba[3])
    object_colors.append(oc)


def build_planning_scene_msg(
    bundle: MoveItSceneBundle, bundle_dir: Path | str, stamp: Any
) -> PlanningScene:
    """Build a diff PlanningScene message containing primitives and STL meshes."""
    resolved_dir = Path(bundle_dir)

    scene_msg = PlanningScene()
    scene_msg.name = bundle.scene_name
    scene_msg.is_diff = True
    scene_msg.robot_state.is_diff = True
    scene_msg.fixed_frame_transforms = [build_fixed_frame_transform(bundle, stamp)]

    collision_objects: List[CollisionObject] = []
    object_colors: List[ObjectColor] = []

    for prim in bundle.primitives:
        co = _build_box_collision_object(prim, bundle.frame_id, stamp)
        collision_objects.append(co)
        _maybe_append_color(object_colors, co.id, prim.color_rgba)

    for mesh_asset in bundle.meshes:
        co = _build_mesh_collision_object(
            mesh_asset, resolved_dir, bundle.frame_id, stamp
        )
        collision_objects.append(co)
        _maybe_append_color(object_colors, co.id, mesh_asset.color_rgba)

    for item_asset in bundle.items:
        co = _build_item_collision_object(
            item_asset, resolved_dir, bundle.frame_id, stamp
        )
        collision_objects.append(co)
        _maybe_append_color(object_colors, co.id, item_asset.color_rgba)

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

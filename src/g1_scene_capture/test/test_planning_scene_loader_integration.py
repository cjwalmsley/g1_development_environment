"""Integration tests for the ROS 2 planning_scene_loader node."""

import math
from pathlib import Path
import struct
import time

import numpy as np
import pytest
import yaml

try:
    from moveit_msgs.msg import CollisionObject, PlanningScene
    import rclpy
    from rclpy.duration import Duration
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from shape_msgs.msg import SolidPrimitive
    import tf2_ros

    _HAS_ROS_MOVEIT = True
except ImportError:
    _HAS_ROS_MOVEIT = False

_skip_reason = "ROS 2 MoveIt / tf2_ros packages not available"


def _euler_zyx_to_matrix_and_quat(yaw_deg: float, pitch_deg: float, roll_deg: float):
    """Build 3x3 rotation matrix and xyzw quaternion from ZYX Euler angles."""
    cy = math.cos(math.radians(yaw_deg))
    sy = math.sin(math.radians(yaw_deg))
    cp = math.cos(math.radians(pitch_deg))
    sp = math.sin(math.radians(pitch_deg))
    cr = math.cos(math.radians(roll_deg))
    sr = math.sin(math.radians(roll_deg))

    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    rot = rz @ ry @ rx

    # Quaternion corresponding to Rz * Ry * Rx
    cy2 = math.cos(math.radians(yaw_deg) * 0.5)
    sy2 = math.sin(math.radians(yaw_deg) * 0.5)
    cp2 = math.cos(math.radians(pitch_deg) * 0.5)
    sp2 = math.sin(math.radians(pitch_deg) * 0.5)
    cr2 = math.cos(math.radians(roll_deg) * 0.5)
    sr2 = math.sin(math.radians(roll_deg) * 0.5)

    qx = sr2 * cp2 * cy2 - cr2 * sp2 * sy2
    qy = cr2 * sp2 * cy2 + sr2 * cp2 * sy2
    qz = cr2 * cp2 * sy2 - sr2 * sp2 * cy2
    qw = cr2 * cp2 * cy2 + sr2 * sp2 * sy2
    return rot, np.array([qx, qy, qz, qw], dtype=np.float64)


def _quat_to_rot_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    qx, qy, qz, qw = qx / norm, qy / norm, qz / norm, qw / norm
    return np.array(
        [
            [
                1.0 - 2.0 * (qy * qy + qz * qz),
                2.0 * (qx * qy - qz * qw),
                2.0 * (qx * qz + qy * qw),
            ],
            [
                2.0 * (qx * qy + qz * qw),
                1.0 - 2.0 * (qx * qx + qz * qz),
                2.0 * (qy * qz - qx * qw),
            ],
            [
                2.0 * (qx * qz - qy * qw),
                2.0 * (qy * qz + qx * qw),
                1.0 - 2.0 * (qx * qx + qy * qy),
            ],
        ],
        dtype=np.float64,
    )


def _write_binary_tetrahedron_stl(path: Path) -> None:
    """Write a 4-triangle closed tetrahedron in binary STL format."""
    v0 = (0.8, 0.4, 0.8)
    v1 = (0.9, 0.4, 0.8)
    v2 = (0.8, 0.5, 0.8)
    v3 = (0.8, 0.4, 0.9)
    tris = [
        (v0, v2, v1),
        (v0, v1, v3),
        (v1, v2, v3),
        (v2, v0, v3),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(b"binary_tetra_fixture".ljust(80, b"\0"))
        handle.write(struct.pack("<I", len(tris)))
        for p0, p1, p2 in tris:
            handle.write(struct.pack("<3f", 0.0, 0.0, 1.0))
            handle.write(struct.pack("<3f", *p0))
            handle.write(struct.pack("<3f", *p1))
            handle.write(struct.pack("<3f", *p2))
            handle.write(struct.pack("<H", 0))


def _write_ascii_tetrahedron_stl(path: Path) -> None:
    """Write a 4-triangle closed tetrahedron in ASCII STL format."""
    v0 = (1.1, -0.4, 0.7)
    v1 = (1.2, -0.4, 0.7)
    v2 = (1.1, -0.3, 0.7)
    v3 = (1.1, -0.4, 0.85)
    tris = [
        (v0, v2, v1),
        (v0, v1, v3),
        (v1, v2, v3),
        (v2, v0, v3),
    ]
    lines = ["solid ascii_tetra"]
    for p0, p1, p2 in tris:
        lines.append("  facet normal 0 0 1")
        lines.append("    outer loop")
        for p in (p0, p1, p2):
            lines.append(f"      vertex {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid ascii_tetra\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _create_moveit_bundle_fixture(captures_root: Path, scene_name: str = "test_cell"):
    """Write a complete MoveIt scene.yaml + binary/ASCII STL bundle."""
    moveit_dir = captures_root / scene_name / "moveit"
    meshes_dir = moveit_dir / "meshes"
    meshes_dir.mkdir(parents=True, exist_ok=True)

    _write_binary_tetrahedron_stl(meshes_dir / "obs_bin.stl")
    _write_ascii_tetrahedron_stl(meshes_dir / "obs_ascii.stl")

    rot_wp, quat_wp = _euler_zyx_to_matrix_and_quat(12.0, 2.0, 0.0)
    t_wp = np.eye(4, dtype=np.float64)
    t_wp[:3, :3] = rot_wp
    t_wp[:3, 3] = np.array([0.03, -0.02, 0.76], dtype=np.float64)

    _, belt_quat = _euler_zyx_to_matrix_and_quat(78.0, 0.0, 0.0)

    bundle = {
        "schema_version": 1,
        "scene_name": scene_name,
        "frame_id": "world",
        "robot_root_frame": "pelvis",
        "T_world_pelvis": [[float(c) for c in row] for row in t_wp],
        "primitives": [
            {
                "id": "floor",
                "type": "box",
                "dimensions": [6.0, 6.0, 0.05],
                "pose": {
                    "position": [0.0, 0.0, -0.025],
                    "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
                },
                "color_rgba": [0.35, 0.42, 0.5, 0.6],
            },
            {
                "id": "conveyor_belt",
                "type": "box",
                "dimensions": [1.2, 0.45, 0.05],
                "pose": {
                    "position": [0.65, 0.05, 0.795],
                    "orientation_xyzw": [float(v) for v in belt_quat],
                },
                "color_rgba": [0.16, 0.18, 0.22, 1.0],
            },
        ],
        "meshes": [
            {
                "id": "static_obstacle_000",
                "file": "meshes/obs_bin.stl",
                "pose": {
                    "position": [0.0, 0.0, 0.0],
                    "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
                },
                "scale": [1.0, 1.0, 1.0],
                "color_rgba": [0.85, 0.45, 0.2, 0.85],
            },
            {
                "id": "static_obstacle_001",
                "file": "meshes/obs_ascii.stl",
                "pose": {
                    "position": [0.0, 0.0, 0.0],
                    "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
                },
                "scale": [1.0, 1.0, 1.0],
                "color_rgba": [0.2, 0.65, 0.85, 0.85],
            },
        ],
    }

    yaml_path = moveit_dir / "scene.yaml"
    with open(yaml_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(bundle, handle, sort_keys=False)

    return moveit_dir, t_wp, quat_wp, belt_quat


@pytest.mark.skipif(not _HAS_ROS_MOVEIT, reason=_skip_reason)
class TestPlanningSceneLoaderIntegration:
    """Live ROS 2 pub/sub tests for PlanningSceneLoaderNode."""

    def test_publishes_world_to_pelvis_tf_and_collision_objects(self, tmp_path: Path):
        from g1_scene_capture.planning_scene_loader import PlanningSceneLoaderNode

        captures_root = tmp_path / "captures"
        _, t_wp, quat_wp, belt_quat = _create_moveit_bundle_fixture(
            captures_root, scene_name="test_cell"
        )

        loader_node = PlanningSceneLoaderNode(
            parameter_overrides=[
                Parameter("scene", value="test_cell"),
                Parameter("scenes_root", value=str(captures_root)),
                Parameter("republish_period_sec", value=0.2),
            ]
        )
        # Create subscriber AFTER loader_node starts to verify late-joiner delivery.
        sub_node = Node("test_planning_scene_sub")
        received_scenes = []
        volatile_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        sub_node.create_subscription(
            PlanningScene,
            "/planning_scene",
            received_scenes.append,
            volatile_qos,
        )

        tf_buffer = tf2_ros.Buffer()
        tf_listener = tf2_ros.TransformListener(tf_buffer, sub_node)

        executor = SingleThreadedExecutor()
        executor.add_node(loader_node)
        executor.add_node(sub_node)

        try:
            deadline = time.monotonic() + 5.0
            tf_ok = False
            while time.monotonic() < deadline:
                executor.spin_once(timeout_sec=0.05)
                if received_scenes and tf_buffer.can_transform(
                    "world", "pelvis", rclpy.time.Time(), timeout=Duration(seconds=0.0)
                ):
                    tf_ok = True
                    break

            assert (
                tf_ok
            ), "Did not receive both /tf_static world->pelvis and /planning_scene"

            tf_msg = tf_buffer.lookup_transform("world", "pelvis", rclpy.time.Time())
            tr = tf_msg.transform.translation
            rot = tf_msg.transform.rotation
            assert np.allclose([tr.x, tr.y, tr.z], t_wp[:3, 3], atol=1e-5)
            assert np.allclose(
                _quat_to_rot_matrix(rot.x, rot.y, rot.z, rot.w),
                t_wp[:3, :3],
                atol=1e-5,
            )

            scene_msg = received_scenes[-1]
            assert scene_msg.is_diff is True
            assert scene_msg.robot_state.is_diff is True
            assert scene_msg.name == "test_cell"
            assert not scene_msg.allowed_collision_matrix.entry_names

            assert len(scene_msg.fixed_frame_transforms) == 1
            fft = scene_msg.fixed_frame_transforms[0]
            assert fft.header.frame_id == "world"
            assert fft.child_frame_id == "pelvis"
            t_pw_expected = np.linalg.inv(t_wp)
            ftr = fft.transform.translation
            frot = fft.transform.rotation
            assert np.allclose([ftr.x, ftr.y, ftr.z], t_pw_expected[:3, 3], atol=1e-5)
            assert np.allclose(
                _quat_to_rot_matrix(frot.x, frot.y, frot.z, frot.w),
                t_pw_expected[:3, :3],
                atol=1e-5,
            )

            co_by_id = {co.id: co for co in scene_msg.world.collision_objects}
            assert set(co_by_id.keys()) == {
                "floor",
                "conveyor_belt",
                "static_obstacle_000",
                "static_obstacle_001",
            }

            floor_co = co_by_id["floor"]
            assert floor_co.header.frame_id == "world"
            assert floor_co.operation == CollisionObject.ADD
            assert len(floor_co.primitives) == 1
            assert floor_co.primitives[0].type == SolidPrimitive.BOX
            assert list(floor_co.primitives[0].dimensions) == pytest.approx(
                [6.0, 6.0, 0.05], abs=1e-6
            )
            assert floor_co.primitive_poses[0].position.z == pytest.approx(
                -0.025, abs=1e-6
            )

            belt_co = co_by_id["conveyor_belt"]
            assert belt_co.header.frame_id == "world"
            assert belt_co.operation == CollisionObject.ADD
            assert len(belt_co.primitives) == 1
            assert belt_co.primitives[0].type == SolidPrimitive.BOX
            assert list(belt_co.primitives[0].dimensions) == pytest.approx(
                [1.2, 0.45, 0.05], abs=1e-6
            )
            bp = belt_co.primitive_poses[0].position
            bq = belt_co.primitive_poses[0].orientation
            assert [bp.x, bp.y, bp.z] == pytest.approx([0.65, 0.05, 0.795], abs=1e-6)
            assert np.allclose(
                _quat_to_rot_matrix(bq.x, bq.y, bq.z, bq.w),
                _quat_to_rot_matrix(*belt_quat),
                atol=1e-5,
            )

            for mesh_id in ("static_obstacle_000", "static_obstacle_001"):
                mco = co_by_id[mesh_id]
                assert mco.header.frame_id == "world"
                assert mco.operation == CollisionObject.ADD
                assert len(mco.meshes) == 1
                assert len(mco.meshes[0].triangles) == 4
                assert len(mco.meshes[0].vertices) == 4

            color_ids = {oc.id for oc in scene_msg.object_colors}
            assert color_ids == set(co_by_id.keys())
        finally:
            del tf_listener
            executor.shutdown()
            loader_node.destroy_node()
            sub_node.destroy_node()

    def test_publishes_captured_items_as_named_collision_objects(self, tmp_path: Path):
        from g1_scene_capture.planning_scene_loader import PlanningSceneLoaderNode

        captures_root = tmp_path / "captures"
        moveit_dir, _, _, _ = _create_moveit_bundle_fixture(
            captures_root, scene_name="item_cell"
        )
        items_mesh_dir = moveit_dir / "meshes" / "items"
        _write_binary_tetrahedron_stl(items_mesh_dir / "bread_roll" / "hull_000.stl")
        _write_ascii_tetrahedron_stl(items_mesh_dir / "bread_roll" / "hull_001.stl")
        _write_binary_tetrahedron_stl(items_mesh_dir / "tray_b" / "hull_000.stl")

        _, bread_quat = _euler_zyx_to_matrix_and_quat(78.0, 0.0, 0.0)
        _, tray_quat = _euler_zyx_to_matrix_and_quat(-35.0, 0.0, 0.0)

        yaml_path = moveit_dir / "scene.yaml"
        with open(yaml_path, "r", encoding="utf-8") as handle:
            raw_bundle = yaml.safe_load(handle)

        raw_bundle["items"] = [
            {
                "id": "bread_roll",
                "meshes": [
                    "meshes/items/bread_roll/hull_000.stl",
                    "meshes/items/bread_roll/hull_001.stl",
                ],
                "pose": {
                    "position": [0.64, 0.02, 0.855],
                    "orientation_xyzw": [float(v) for v in bread_quat],
                },
                "scale": [1.0, 1.0, 1.0],
                "color_rgba": [0.9, 0.37, 0.14, 1.0],
            },
            {
                "id": "tray_b",
                "meshes": ["meshes/items/tray_b/hull_000.stl"],
                "pose": {
                    "position": [0.72, -0.14, 0.845],
                    "orientation_xyzw": [float(v) for v in tray_quat],
                },
                "scale": [1.0, 1.0, 1.0],
                "color_rgba": [0.25, 0.72, 0.35, 1.0],
            },
        ]
        yaml_path.write_text(
            yaml.safe_dump(raw_bundle, sort_keys=False), encoding="utf-8"
        )

        loader_node = PlanningSceneLoaderNode(
            parameter_overrides=[
                Parameter("scene", value="item_cell"),
                Parameter("scenes_root", value=str(captures_root)),
                Parameter("republish_period_sec", value=0.2),
            ]
        )
        sub_node = Node("test_planning_scene_items_sub")
        received_scenes = []
        volatile_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        sub_node.create_subscription(
            PlanningScene,
            "/planning_scene",
            received_scenes.append,
            volatile_qos,
        )

        executor = SingleThreadedExecutor()
        executor.add_node(loader_node)
        executor.add_node(sub_node)

        try:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not received_scenes:
                executor.spin_once(timeout_sec=0.05)

            assert received_scenes, "Did not receive /planning_scene with items"
            scene_msg = received_scenes[-1]
            co_by_id = {co.id: co for co in scene_msg.world.collision_objects}
            assert set(co_by_id.keys()) == {
                "floor",
                "conveyor_belt",
                "static_obstacle_000",
                "static_obstacle_001",
                "bread_roll",
                "tray_b",
            }

            bread_co = co_by_id["bread_roll"]
            assert bread_co.header.frame_id == "world"
            assert bread_co.operation == CollisionObject.ADD
            assert len(bread_co.meshes) == 2
            assert len(bread_co.mesh_poses) == 2
            for idx in range(2):
                assert len(bread_co.meshes[idx].vertices) == 4
                assert len(bread_co.meshes[idx].triangles) == 4
                mp = bread_co.mesh_poses[idx].position
                mq = bread_co.mesh_poses[idx].orientation
                assert [mp.x, mp.y, mp.z] == pytest.approx(
                    [0.64, 0.02, 0.855], abs=1e-6
                )
                assert np.allclose(
                    _quat_to_rot_matrix(mq.x, mq.y, mq.z, mq.w),
                    _quat_to_rot_matrix(*bread_quat),
                    atol=1e-5,
                )

            tray_co = co_by_id["tray_b"]
            assert tray_co.header.frame_id == "world"
            assert tray_co.operation == CollisionObject.ADD
            assert len(tray_co.meshes) == 1
            assert len(tray_co.mesh_poses) == 1
            tp = tray_co.mesh_poses[0].position
            tq = tray_co.mesh_poses[0].orientation
            assert [tp.x, tp.y, tp.z] == pytest.approx([0.72, -0.14, 0.845], abs=1e-6)
            assert np.allclose(
                _quat_to_rot_matrix(tq.x, tq.y, tq.z, tq.w),
                _quat_to_rot_matrix(*tray_quat),
                atol=1e-5,
            )

            color_by_id = {oc.id: oc.color for oc in scene_msg.object_colors}
            assert color_by_id["bread_roll"].r == pytest.approx(0.9, abs=1e-5)
            assert color_by_id["bread_roll"].g == pytest.approx(0.37, abs=1e-5)
            assert color_by_id["tray_b"].g == pytest.approx(0.72, abs=1e-5)
        finally:
            executor.shutdown()
            loader_node.destroy_node()
            sub_node.destroy_node()


class TestMoveItSceneBundleAndStlIo:
    """ROS-free tests for MoveIt scene.yaml parsing and STL decoding."""

    def test_resolve_scene_yaml_path_variants_and_missing_raises(self, tmp_path: Path):
        from g1_scene_capture.moveit_scene_bundle import resolve_scene_yaml_path

        captures_root = tmp_path / "captures"
        moveit_dir, _, _, _ = _create_moveit_bundle_fixture(
            captures_root, scene_name="cell_a"
        )
        expected_yaml = moveit_dir / "scene.yaml"
        scene_dir = moveit_dir.parent

        assert resolve_scene_yaml_path("cell_a", str(captures_root)) == expected_yaml
        assert (
            resolve_scene_yaml_path(str(scene_dir), str(captures_root)) == expected_yaml
        )
        assert (
            resolve_scene_yaml_path(str(moveit_dir), str(captures_root))
            == expected_yaml
        )
        assert (
            resolve_scene_yaml_path(str(expected_yaml), str(captures_root))
            == expected_yaml
        )

        with pytest.raises(FileNotFoundError):
            resolve_scene_yaml_path("nonexistent_scene", str(captures_root))

    def test_load_moveit_scene_bundle_returns_typed_bundle_and_validates(
        self, tmp_path: Path
    ):
        from g1_scene_capture.moveit_scene_bundle import (
            MoveItBoxPrimitive,
            MoveItMeshAsset,
            MoveItPose,
            MoveItSceneBundle,
            load_moveit_scene_bundle,
        )

        captures_root = tmp_path / "captures"
        moveit_dir, t_wp, _, _ = _create_moveit_bundle_fixture(
            captures_root, scene_name="typed_cell"
        )
        yaml_path = moveit_dir / "scene.yaml"
        bundle = load_moveit_scene_bundle(yaml_path)

        assert isinstance(bundle, MoveItSceneBundle)
        assert bundle.scene_name == "typed_cell"
        assert isinstance(bundle.T_world_pelvis, np.ndarray)
        assert np.allclose(bundle.T_world_pelvis, t_wp, atol=1e-6)
        assert len(bundle.primitives) == 2
        assert all(isinstance(p, MoveItBoxPrimitive) for p in bundle.primitives)
        assert bundle.primitives[0].object_id == "floor"
        assert isinstance(bundle.primitives[0].pose, MoveItPose)
        assert not hasattr(bundle.primitives[0].pose, "to_pose_msg")
        assert len(bundle.meshes) == 2
        assert all(isinstance(m, MoveItMeshAsset) for m in bundle.meshes)
        assert bundle.meshes[0].file_rel == Path("meshes/obs_bin.stl")

        with open(yaml_path, "r", encoding="utf-8") as handle:
            raw_bundle = yaml.safe_load(handle)

        bad_type_yaml = tmp_path / "bad_type.yaml"
        bad_type_bundle = dict(raw_bundle)
        bad_type_bundle["primitives"] = [
            {"id": "cyl", "type": "cylinder", "dimensions": [0.1, 0.2]}
        ]
        bad_type_yaml.write_text(yaml.safe_dump(bad_type_bundle), encoding="utf-8")
        with pytest.raises(ValueError, match="Unsupported primitive type"):
            load_moveit_scene_bundle(bad_type_yaml)

        bad_dims_yaml = tmp_path / "bad_dims.yaml"
        bad_dims_bundle = dict(raw_bundle)
        bad_dims_bundle["primitives"] = [
            {"id": "flat", "type": "box", "dimensions": [1.0, 0.0, 1.0]}
        ]
        bad_dims_yaml.write_text(yaml.safe_dump(bad_dims_bundle), encoding="utf-8")
        with pytest.raises(ValueError, match="positive dimensions"):
            load_moveit_scene_bundle(bad_dims_yaml)

    def test_stl_io_load_stl_mesh_decodes_binary_and_ascii(self, tmp_path: Path):
        from g1_scene_capture.stl_io import load_stl_mesh

        bin_stl = tmp_path / "tetra_bin.stl"
        ascii_stl = tmp_path / "tetra_ascii.stl"
        _write_binary_tetrahedron_stl(bin_stl)
        _write_ascii_tetrahedron_stl(ascii_stl)

        for stl_path in (bin_stl, ascii_stl):
            verts, faces = load_stl_mesh(stl_path)
            assert verts.shape == (4, 3)
            assert faces.shape == (4, 3)
            assert np.all(np.isfinite(verts))
            assert faces.min() == 0 and faces.max() == 3

    def test_load_moveit_scene_bundle_parses_optional_standing_joints(
        self, tmp_path: Path
    ):
        from g1_scene_capture.moveit_scene_bundle import load_moveit_scene_bundle

        captures_root = tmp_path / "captures"
        moveit_dir, _, _, _ = _create_moveit_bundle_fixture(
            captures_root, scene_name="joints_cell"
        )
        yaml_path = moveit_dir / "scene.yaml"
        bundle_no_joints = load_moveit_scene_bundle(yaml_path)
        assert bundle_no_joints.standing_joints == {}

        with open(yaml_path, "r", encoding="utf-8") as handle:
            raw_bundle = yaml.safe_load(handle)

        raw_bundle["standing_joints"] = {
            "left_elbow_joint": 1.23,
            "left_knee_joint": 0.41,
        }
        yaml_path.write_text(
            yaml.safe_dump(raw_bundle, sort_keys=False), encoding="utf-8"
        )
        bundle_with_joints = load_moveit_scene_bundle(yaml_path)
        assert bundle_with_joints.standing_joints == {
            "left_elbow_joint": pytest.approx(1.23),
            "left_knee_joint": pytest.approx(0.41),
        }

        bad_type_yaml = tmp_path / "bad_joints_type.yaml"
        bad_type = dict(raw_bundle)
        bad_type["standing_joints"] = [1.23, 0.41]
        bad_type_yaml.write_text(yaml.safe_dump(bad_type), encoding="utf-8")
        with pytest.raises(ValueError, match="standing_joints"):
            load_moveit_scene_bundle(bad_type_yaml)

        bad_nan_yaml = tmp_path / "bad_joints_nan.yaml"
        bad_nan = dict(raw_bundle)
        bad_nan["standing_joints"] = {"left_elbow_joint": float("nan")}
        bad_nan_yaml.write_text(yaml.safe_dump(bad_nan), encoding="utf-8")
        with pytest.raises(ValueError, match="standing_joints"):
            load_moveit_scene_bundle(bad_nan_yaml)

    def test_load_moveit_scene_bundle_parses_and_validates_items(self, tmp_path: Path):
        from g1_scene_capture.moveit_scene_bundle import (
            MoveItItemAsset,
            load_moveit_scene_bundle,
        )

        captures_root = tmp_path / "captures"
        moveit_dir, _, _, _ = _create_moveit_bundle_fixture(
            captures_root, scene_name="items_bundle_cell"
        )
        yaml_path = moveit_dir / "scene.yaml"
        bundle_no_items = load_moveit_scene_bundle(yaml_path)
        assert bundle_no_items.items == ()

        with open(yaml_path, "r", encoding="utf-8") as handle:
            raw_bundle = yaml.safe_load(handle)

        raw_bundle["items"] = [
            {
                "id": "bread_roll",
                "meshes": [
                    "meshes/items/bread_roll/hull_000.stl",
                    "meshes/items/bread_roll/hull_001.stl",
                ],
                "pose": {
                    "position": [0.64, 0.02, 0.855],
                    "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
                },
                "scale": [1.0, 1.0, 1.0],
                "color_rgba": [0.9, 0.4, 0.1, 1.0],
            }
        ]
        yaml_path.write_text(
            yaml.safe_dump(raw_bundle, sort_keys=False), encoding="utf-8"
        )
        bundle_with_items = load_moveit_scene_bundle(yaml_path)
        assert len(bundle_with_items.items) == 1
        item = bundle_with_items.items[0]
        assert isinstance(item, MoveItItemAsset)
        assert item.object_id == "bread_roll"
        assert item.mesh_files == (
            Path("meshes/items/bread_roll/hull_000.stl"),
            Path("meshes/items/bread_roll/hull_001.stl"),
        )
        assert item.pose.position == pytest.approx((0.64, 0.02, 0.855))
        assert item.color_rgba == pytest.approx((0.9, 0.4, 0.1, 1.0))

        bad_empty_meshes = dict(raw_bundle)
        bad_empty_meshes["items"] = [{"id": "bread_roll", "meshes": []}]
        bad_yaml = tmp_path / "bad_items_meshes.yaml"
        bad_yaml.write_text(yaml.safe_dump(bad_empty_meshes), encoding="utf-8")
        with pytest.raises(ValueError, match="meshes"):
            load_moveit_scene_bundle(bad_yaml)

        bad_empty_id = dict(raw_bundle)
        bad_empty_id["items"] = [{"id": "", "meshes": ["meshes/a.stl"]}]
        bad_id_yaml = tmp_path / "bad_items_id.yaml"
        bad_id_yaml.write_text(yaml.safe_dump(bad_empty_id), encoding="utf-8")
        with pytest.raises(ValueError, match="id"):
            load_moveit_scene_bundle(bad_id_yaml)

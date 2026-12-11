"""Integration tests for ROS 2 bag extraction via rosbag2_py and tf2_ros."""

import math
import struct

import numpy as np
import pytest
import yaml

try:
    from builtin_interfaces.msg import Time as TimeMsg
    from geometry_msgs.msg import TransformStamped
    from rclpy.serialization import serialize_message
    import rosbag2_py
    from sensor_msgs.msg import CameraInfo, Image, Imu, JointState, PointCloud2, PointField
    from tf2_msgs.msg import TFMessage

    _HAS_ROSBAG2 = True
except ImportError:
    _HAS_ROSBAG2 = False

_skip_reason = "rosbag2_py / ROS 2 messages not installed (run inside container)"


def _stamp_from_ns(stamp_ns: int) -> "TimeMsg":
    msg = TimeMsg()
    msg.sec = int(stamp_ns // 1_000_000_000)
    msg.nanosec = int(stamp_ns % 1_000_000_000)
    return msg


def _make_tf(
    parent: str,
    child: str,
    stamp_ns: int,
    xyz=(0.0, 0.0, 0.0),
    xyzw=(0.0, 0.0, 0.0, 1.0),
) -> "TransformStamped":
    tf = TransformStamped()
    tf.header.stamp = _stamp_from_ns(stamp_ns)
    tf.header.frame_id = parent
    tf.child_frame_id = child
    tf.transform.translation.x = float(xyz[0])
    tf.transform.translation.y = float(xyz[1])
    tf.transform.translation.z = float(xyz[2])
    tf.transform.rotation.x = float(xyzw[0])
    tf.transform.rotation.y = float(xyzw[1])
    tf.transform.rotation.z = float(xyzw[2])
    tf.transform.rotation.w = float(xyzw[3])
    return tf


def _make_camera_info(
    frame_id: str,
    stamp_ns: int,
    width: int,
    height: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> "CameraInfo":
    info = CameraInfo()
    info.header.stamp = _stamp_from_ns(stamp_ns)
    info.header.frame_id = frame_id
    info.width = width
    info.height = height
    info.distortion_model = "plumb_bob"
    info.d = [0.0, 0.0, 0.0, 0.0, 0.0]
    info.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
    info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    info.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
    return info


def _make_color_image(frame_id: str, stamp_ns: int, bgr_array: np.ndarray) -> "Image":
    msg = Image()
    msg.header.stamp = _stamp_from_ns(stamp_ns)
    msg.header.frame_id = frame_id
    msg.height, msg.width = bgr_array.shape[:2]
    msg.encoding = "bgr8"
    msg.is_bigendian = 0
    msg.step = msg.width * 3
    msg.data = bgr_array.astype(np.uint8).tobytes()
    return msg


def _make_depth_image_16uc1(
    frame_id: str, stamp_ns: int, depth_mm: np.ndarray
) -> "Image":
    msg = Image()
    msg.header.stamp = _stamp_from_ns(stamp_ns)
    msg.header.frame_id = frame_id
    msg.height, msg.width = depth_mm.shape[:2]
    msg.encoding = "16UC1"
    msg.is_bigendian = 0
    msg.step = msg.width * 2
    msg.data = depth_mm.astype("<u2").tobytes()
    return msg


def _make_depth_image_32fc1(
    frame_id: str, stamp_ns: int, depth_m: np.ndarray
) -> "Image":
    msg = Image()
    msg.header.stamp = _stamp_from_ns(stamp_ns)
    msg.header.frame_id = frame_id
    msg.height, msg.width = depth_m.shape[:2]
    msg.encoding = "32FC1"
    msg.is_bigendian = 0
    msg.step = msg.width * 4
    msg.data = depth_m.astype("<f4").tobytes()
    return msg


def _make_lidar_cloud(frame_id: str, stamp_ns: int, points_xyzi: np.ndarray) -> "PointCloud2":
    msg = PointCloud2()
    msg.header.stamp = _stamp_from_ns(stamp_ns)
    msg.header.frame_id = frame_id
    msg.height = 1
    msg.width = len(points_xyzi)
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name="intensity", offset=12, datatype=PointField.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 16
    msg.row_step = 16 * len(points_xyzi)
    msg.is_dense = False
    buf = bytearray()
    for row in points_xyzi:
        buf.extend(struct.pack("<ffff", *row))
    msg.data = bytes(buf)
    return msg


def _make_lidar_xyz_only_cloud(
    frame_id: str, stamp_ns: int, points_xyz: np.ndarray
) -> "PointCloud2":
    msg = PointCloud2()
    msg.header.stamp = _stamp_from_ns(stamp_ns)
    msg.header.frame_id = frame_id
    msg.height = 1
    msg.width = len(points_xyz)
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = 12 * len(points_xyz)
    msg.is_dense = False
    buf = bytearray()
    for row in points_xyz:
        buf.extend(struct.pack("<fff", *row))
    msg.data = bytes(buf)
    return msg


def _make_livox_mixed_dtype_cloud(
    frame_id: str, stamp_ns: int, points_xyzi: np.ndarray
) -> "PointCloud2":
    """Build a Livox Mid-360 xfer_format=0 PointCloud2 with mixed dtypes."""
    msg = PointCloud2()
    msg.header.stamp = _stamp_from_ns(stamp_ns)
    msg.header.frame_id = frame_id
    msg.height = 1
    msg.width = len(points_xyzi)
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(
            name="intensity", offset=12, datatype=PointField.FLOAT32, count=1
        ),
        PointField(name="tag", offset=16, datatype=PointField.UINT8, count=1),
        PointField(name="line", offset=17, datatype=PointField.UINT8, count=1),
        PointField(
            name="timestamp", offset=18, datatype=PointField.FLOAT64, count=1
        ),
    ]
    msg.is_bigendian = False
    msg.point_step = 26
    msg.row_step = 26 * len(points_xyzi)
    msg.is_dense = False
    buf = bytearray()
    for idx, row in enumerate(points_xyzi):
        buf.extend(
            struct.pack(
                "<ffffBBd",
                float(row[0]),
                float(row[1]),
                float(row[2]),
                float(row[3]),
                0,
                idx % 4,
                float(stamp_ns),
            )
        )
    msg.data = bytes(buf)
    return msg


def _write_bag(bag_dir: str, records):
    """Write `(topic, msg_type_str, msg, stamp_ns)` entries to a sqlite3 ROS 2 bag."""
    writer = rosbag2_py.SequentialWriter()
    writer.open(
        rosbag2_py.StorageOptions(uri=bag_dir, storage_id="sqlite3"),
        rosbag2_py.ConverterOptions(
            input_serialization_format="cdr",
            output_serialization_format="cdr",
        ),
    )
    created_topics = set()
    for topic, type_str, msg, stamp_ns in records:
        if topic not in created_topics:
            writer.create_topic(
                rosbag2_py.TopicMetadata(
                    name=topic,
                    type=type_str,
                    serialization_format="cdr",
                )
            )
            created_topics.add(topic)
        writer.write(topic, serialize_message(msg), stamp_ns)
    del writer


@pytest.mark.skipif(not _HAS_ROSBAG2, reason=_skip_reason)
class TestExtractCaptureIntegration:
    """End-to-end synthetic bag extraction tests."""

    def test_aligned_depth_extraction_resolves_to_pelvis(self, tmp_path):
        from g1_scene_capture.extract_capture import main as extract_main

        bag_dir = tmp_path / "aligned_bag"
        out_dir = tmp_path / "raw_capture"

        t0 = 1_700_000_000_000_000_000
        t1 = t0 + 100_000_000  # +0.1 s
        t2 = t0 + 200_000_000  # +0.2 s

        # Rotation: 180 deg around X -> (x, y, z) -> (x, -y, -z)
        q_roll_pi = (1.0, 0.0, 0.0, 0.0)
        # Rotation: +90 deg around Z -> (x, y, z) -> (-y, x, z)
        s45 = math.sqrt(0.5)
        q_yaw_90 = (0.0, 0.0, s45, s45)

        tf_static_msg = TFMessage(
            transforms=[
                _make_tf("torso_link", "mid360_link", t0, xyz=(0.1, 0.0, 0.4), xyzw=q_roll_pi),
                _make_tf("torso_link", "d435_link", t0, xyz=(0.05, 0.02, 0.35)),
                _make_tf("d435_link", "d435_color_optical_frame", t0, xyz=(0.0, 0.0, 0.0)),
                _make_tf("pelvis", "left_ankle_roll_link", t0, xyz=(0.0, 0.12, -0.72)),
                _make_tf("pelvis", "right_ankle_roll_link", t0, xyz=(0.0, -0.12, -0.72)),
            ]
        )
        # Dynamic TF pelvis -> torso_link with +90 deg Z yaw and translation (0, 0, 0.25)
        tf_dyn_0 = TFMessage(
            transforms=[
                _make_tf("pelvis", "torso_link", t0, xyz=(0.0, 0.0, 0.25), xyzw=q_yaw_90)
            ]
        )
        tf_dyn_2 = TFMessage(
            transforms=[
                _make_tf("pelvis", "torso_link", t2, xyz=(0.0, 0.0, 0.25), xyzw=q_yaw_90)
            ]
        )

        # Joint states with an outlier to verify median aggregation
        js_names = ["waist_yaw_joint", "left_shoulder_pitch_joint", "right_elbow_joint"]
        js0 = JointState(name=js_names, position=[0.1, 0.2, -0.5])
        js0.header.stamp = _stamp_from_ns(t0)
        js1 = JointState(name=js_names, position=[0.12, 0.22, -0.48])
        js1.header.stamp = _stamp_from_ns(t1)
        js2 = JointState(name=js_names, position=[0.99, 9.99, 5.0])
        js2.header.stamp = _stamp_from_ns(t2)

        # LiDAR cloud in mid360_link at t1 (includes one NaN row)
        pts = np.array(
            [
                [1.0, 0.5, -0.2, 42.0],
                [0.2, -0.3, 0.1, 100.0],
                [float("nan"), 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        lidar_msg = _make_lidar_cloud("mid360_link", t1, pts)

        # IMU in mid360_link: proper acceleration (0, 0, -9.81) in upside-down frame
        # -> (0, 0, +9.81) in torso/pelvis -> gravity_direction_pelvis = (0, 0, -1)
        imu_msg = Imu()
        imu_msg.header.stamp = _stamp_from_ns(t1)
        imu_msg.header.frame_id = "mid360_link"
        imu_msg.linear_acceleration.x = 0.0
        imu_msg.linear_acceleration.y = 0.0
        imu_msg.linear_acceleration.z = -9.81
        imu_msg.angular_velocity.z = 0.05

        # Color & aligned depth (8x6)
        color_info = _make_camera_info(
            "d435_color_optical_frame",
            t0,
            width=8,
            height=6,
            fx=500.0,
            fy=500.0,
            cx=4.0,
            cy=3.0,
        )
        bgr = np.zeros((6, 8, 3), dtype=np.uint8)
        bgr[3, 4] = [10, 20, 200]  # B=10, G=20, R=200
        color_msg = _make_color_image("d435_color_optical_frame", t1, bgr)

        depth_mm = np.zeros((6, 8), dtype=np.uint16)
        depth_mm[3, 4] = 1500  # 1.5 m
        aligned_depth_msg = _make_depth_image_16uc1(
            "d435_color_optical_frame", t1 + 5_000_000, depth_mm
        )

        records = [
            ("/tf_static", "tf2_msgs/msg/TFMessage", tf_static_msg, t0),
            ("/tf", "tf2_msgs/msg/TFMessage", tf_dyn_0, t0),
            ("/tf", "tf2_msgs/msg/TFMessage", tf_dyn_2, t2),
            ("/joint_states", "sensor_msgs/msg/JointState", js0, t0),
            ("/joint_states", "sensor_msgs/msg/JointState", js1, t1),
            ("/joint_states", "sensor_msgs/msg/JointState", js2, t2),
            ("/livox/lidar", "sensor_msgs/msg/PointCloud2", lidar_msg, t1),
            ("/livox/imu", "sensor_msgs/msg/Imu", imu_msg, t1),
            ("/camera/d435/color/camera_info", "sensor_msgs/msg/CameraInfo", color_info, t0),
            ("/camera/d435/color/image_raw", "sensor_msgs/msg/Image", color_msg, t1),
            (
                "/camera/d435/aligned_depth_to_color/image_raw",
                "sensor_msgs/msg/Image",
                aligned_depth_msg,
                t1 + 5_000_000,
            ),
        ]
        _write_bag(str(bag_dir), records)

        rc = extract_main(
            [
                "--bag",
                str(bag_dir),
                "--output",
                str(out_dir),
                "--mode",
                "static",
                "--scene-name",
                "conveyor_cell",
            ]
        )
        assert rc == 0

        meta_path = out_dir / "metadata.yaml"
        assert meta_path.is_file()
        meta = yaml.safe_load(meta_path.read_text())

        assert meta["schema_version"] == 1
        assert meta["mode"] == "static"
        assert meta["scene_name"] == "conveyor_cell"
        assert meta["root_frame"] == "pelvis"
        assert meta["depth_source"] == "aligned"

        # Verify joint median aggregation
        assert meta["joint_states"]["sample_count"] == 3
        assert meta["joint_states"]["names"] == js_names
        np.testing.assert_allclose(
            meta["joint_states"]["median_positions"], [0.12, 0.22, -0.48], atol=1e-6
        )
        assert meta["joint_states"]["positions_by_name"][
            "waist_yaw_joint"
        ] == pytest.approx(0.12)

        # Verify camera intrinsics
        c_intr = meta["camera_intrinsics"]["color"]
        assert (c_intr["width"], c_intr["height"]) == (8, 6)
        assert c_intr["fx"] == pytest.approx(500.0)
        assert c_intr["cy"] == pytest.approx(3.0)

        # Verify key kinematic transforms exist
        kin = meta["kinematic_transforms"]
        for link in [
            "left_ankle_roll_link",
            "right_ankle_roll_link",
            "torso_link",
            "d435_link",
            "mid360_link",
        ]:
            assert link in kin, f"Missing kinematic transform for '{link}'"
        t_pelvis_torso = np.array(kin["torso_link"])
        np.testing.assert_allclose(t_pelvis_torso[:3, 3], [0.0, 0.0, 0.25], atol=1e-5)

        # Verify LiDAR points transformed through:
        # torso(yaw +90, z+0.25) * mid360(x+0.1, z+0.4, roll pi)
        # p_mid = (x, y, z) -> p_torso = (x + 0.1, -y, -z + 0.4)
        # -> p_pelvis = (y, x + 0.1, -z + 0.65)
        expected_pelvis_pts = np.array(
            [
                [0.5, 1.1, 0.85],
                [-0.3, 0.3, 0.55],
            ],
            dtype=np.float32,
        )
        points_all = np.load(out_dir / "lidar" / "points_pelvis.npy")
        assert points_all.shape == (2, 3)
        np.testing.assert_allclose(points_all, expected_pelvis_pts, atol=1e-4)

        intensities_all = np.load(out_dir / "lidar" / "intensities.npy")
        np.testing.assert_allclose(intensities_all, [42.0, 100.0], atol=1e-4)

        lidar_frame = np.load(out_dir / "lidar" / "frame_0000.npz")
        np.testing.assert_allclose(lidar_frame["points_pelvis"], expected_pelvis_pts, atol=1e-4)

        # Verify IMU gravity direction in pelvis
        imu_npz = np.load(out_dir / "imu" / "samples.npz")
        np.testing.assert_allclose(
            imu_npz["linear_acceleration_pelvis"][0], [0.0, 0.0, 9.81], atol=1e-4
        )
        np.testing.assert_allclose(
            meta["imu_summary"]["gravity_direction_pelvis"], [0.0, 0.0, -1.0], atol=1e-5
        )

        # Verify RGB-D bundle frame (BGR -> RGB + 16UC1 mm -> m + T_pelvis_camera)
        rgbd_frame = np.load(out_dir / "rgbd" / "frame_0000.npz")
        assert rgbd_frame["rgb"].shape == (6, 8, 3)
        assert tuple(rgbd_frame["rgb"][3, 4]) == (200, 20, 10)
        assert rgbd_frame["depth_m"].shape == (6, 8)
        assert rgbd_frame["depth_m"][3, 4] == pytest.approx(1.5, abs=1e-4)
        # T_pelvis_d435_color_optical = T_pelvis_torso(yaw+90, z+0.25) * (0.05, 0.02, 0.35)
        # = (-0.02, 0.05, 0.60)
        np.testing.assert_allclose(
            rgbd_frame["T_pelvis_camera"][:3, 3], [-0.02, 0.05, 0.60], atol=1e-5
        )

    def test_raw_depth_fallback_projection_and_z_buffer(self, tmp_path):
        from g1_scene_capture.extract_capture import main as extract_main

        bag_dir = tmp_path / "raw_depth_bag"
        out_dir = tmp_path / "raw_capture_fallback"
        t0 = 1_700_000_000_000_000_000
        t1 = t0 + 100_000_000

        tf_static_msg = TFMessage(
            transforms=[
                _make_tf("pelvis", "torso_link", t0, xyz=(0.0, 0.0, 0.25)),
                _make_tf("torso_link", "d435_link", t0, xyz=(0.05, 0.02, 0.35)),
                _make_tf("d435_link", "d435_color_optical_frame", t0, xyz=(0.0, 0.0, 0.0)),
                _make_tf(
                    "d435_color_optical_frame",
                    "d435_depth_optical_frame",
                    t0,
                    xyz=(-0.015, 0.0, 0.0),
                ),
            ]
        )

        color_info = _make_camera_info(
            "d435_color_optical_frame",
            t0,
            width=10,
            height=8,
            fx=500.0,
            fy=500.0,
            cx=5.0,
            cy=4.0,
        )
        depth_info = _make_camera_info(
            "d435_depth_optical_frame",
            t0,
            width=10,
            height=8,
            fx=500.0,
            fy=500.0,
            cx=5.0,
            cy=4.0,
        )

        bgr = np.zeros((8, 10, 3), dtype=np.uint8)
        bgr[4, 1] = [5, 150, 250]
        color_msg = _make_color_image("d435_color_optical_frame", t1, bgr)

        # Both (v=4, u=6, Z=1.5) and (v=4, u=5, Z=1.875) project to color pixel (v=4, u=1).
        # Z-buffering must retain the closer depth 1.5 m.
        raw_depth = np.zeros((8, 10), dtype=np.float32)
        raw_depth[4, 6] = 1.5
        raw_depth[4, 5] = 1.875
        raw_depth_msg = _make_depth_image_32fc1("d435_depth_optical_frame", t1, raw_depth)

        records = [
            ("/tf_static", "tf2_msgs/msg/TFMessage", tf_static_msg, t0),
            ("/camera/d435/color/camera_info", "sensor_msgs/msg/CameraInfo", color_info, t0),
            ("/camera/d435/depth/camera_info", "sensor_msgs/msg/CameraInfo", depth_info, t0),
            ("/camera/d435/color/image_raw", "sensor_msgs/msg/Image", color_msg, t1),
            ("/camera/d435/depth/image_rect_raw", "sensor_msgs/msg/Image", raw_depth_msg, t1),
        ]
        _write_bag(str(bag_dir), records)

        rc = extract_main(["--bag", str(bag_dir), "--output", str(out_dir)])
        assert rc == 0

        meta = yaml.safe_load((out_dir / "metadata.yaml").read_text())
        assert meta["depth_source"] == "raw_projected"
        assert "depth" in meta["camera_intrinsics"]
        assert "T_color_optical_depth_optical" in meta["rgbd_summary"]
        t_c_d = np.array(meta["rgbd_summary"]["T_color_optical_depth_optical"])
        np.testing.assert_allclose(t_c_d[:3, 3], [-0.015, 0.0, 0.0], atol=1e-6)

        rgbd_frame = np.load(out_dir / "rgbd" / "frame_0000.npz")
        assert rgbd_frame["depth_m"].shape == (8, 10)
        assert rgbd_frame["depth_m"][4, 1] == pytest.approx(1.5, abs=1e-4)
        assert rgbd_frame["depth_m"][0, 0] == 0.0

    def test_aligned_depth_preferred_over_raw_depth(self, tmp_path):
        from g1_scene_capture.extract_capture import main as extract_main

        bag_dir = tmp_path / "both_depth_bag"
        out_dir = tmp_path / "raw_capture_both"
        t0 = 1_700_000_000_000_000_000
        t1 = t0 + 100_000_000

        tf_static_msg = TFMessage(
            transforms=[
                _make_tf("pelvis", "d435_color_optical_frame", t0),
                _make_tf(
                    "d435_color_optical_frame",
                    "d435_depth_optical_frame",
                    t0,
                    xyz=(-0.015, 0.0, 0.0),
                ),
            ]
        )
        color_info = _make_camera_info(
            "d435_color_optical_frame", t0, 8, 6, 500.0, 500.0, 4.0, 3.0
        )
        depth_info = _make_camera_info(
            "d435_depth_optical_frame", t0, 8, 6, 500.0, 500.0, 4.0, 3.0
        )
        color_msg = _make_color_image(
            "d435_color_optical_frame", t1, np.zeros((6, 8, 3), dtype=np.uint8)
        )

        aligned_mm = np.zeros((6, 8), dtype=np.uint16)
        aligned_mm[3, 4] = 1200  # 1.2 m
        aligned_msg = _make_depth_image_16uc1("d435_color_optical_frame", t1, aligned_mm)

        raw_mm = np.zeros((6, 8), dtype=np.uint16)
        raw_mm[3, 4] = 2500  # 2.5 m
        raw_msg = _make_depth_image_16uc1("d435_depth_optical_frame", t1, raw_mm)

        _write_bag(
            str(bag_dir),
            [
                ("/tf_static", "tf2_msgs/msg/TFMessage", tf_static_msg, t0),
                ("/camera/d435/color/camera_info", "sensor_msgs/msg/CameraInfo", color_info, t0),
                ("/camera/d435/depth/camera_info", "sensor_msgs/msg/CameraInfo", depth_info, t0),
                ("/camera/d435/color/image_raw", "sensor_msgs/msg/Image", color_msg, t1),
                (
                    "/camera/d435/aligned_depth_to_color/image_raw",
                    "sensor_msgs/msg/Image",
                    aligned_msg,
                    t1,
                ),
                ("/camera/d435/depth/image_rect_raw", "sensor_msgs/msg/Image", raw_msg, t1),
            ],
        )

        assert extract_main(["--bag", str(bag_dir), "--output", str(out_dir)]) == 0
        meta = yaml.safe_load((out_dir / "metadata.yaml").read_text())
        assert meta["depth_source"] == "aligned"
        rgbd_frame = np.load(out_dir / "rgbd" / "frame_0000.npz")
        assert rgbd_frame["depth_m"][3, 4] == pytest.approx(1.2, abs=1e-4)

    def test_raw_depth_without_optical_tf_raises(self, tmp_path):
        from g1_scene_capture.extract_capture import main as extract_main

        bag_dir = tmp_path / "missing_tf_bag"
        out_dir = tmp_path / "raw_capture_missing_tf"
        t0 = 1_700_000_000_000_000_000
        t1 = t0 + 100_000_000

        tf_static_msg = TFMessage(
            transforms=[_make_tf("pelvis", "d435_color_optical_frame", t0)]
        )
        color_info = _make_camera_info(
            "d435_color_optical_frame", t0, 8, 6, 500.0, 500.0, 4.0, 3.0
        )
        depth_info = _make_camera_info(
            "d435_depth_optical_frame", t0, 8, 6, 500.0, 500.0, 4.0, 3.0
        )
        color_msg = _make_color_image(
            "d435_color_optical_frame", t1, np.zeros((6, 8, 3), dtype=np.uint8)
        )
        raw_msg = _make_depth_image_16uc1(
            "d435_depth_optical_frame", t1, np.ones((6, 8), dtype=np.uint16) * 1000
        )

        _write_bag(
            str(bag_dir),
            [
                ("/tf_static", "tf2_msgs/msg/TFMessage", tf_static_msg, t0),
                ("/camera/d435/color/camera_info", "sensor_msgs/msg/CameraInfo", color_info, t0),
                ("/camera/d435/depth/camera_info", "sensor_msgs/msg/CameraInfo", depth_info, t0),
                ("/camera/d435/color/image_raw", "sensor_msgs/msg/Image", color_msg, t1),
                ("/camera/d435/depth/image_rect_raw", "sensor_msgs/msg/Image", raw_msg, t1),
            ],
        )

        with pytest.raises(RuntimeError, match="d435_depth_optical_frame"):
            extract_main(["--bag", str(bag_dir), "--output", str(out_dir)])

    def test_lidar_frame_override_and_tf_latest_fallback(self, tmp_path):
        from g1_scene_capture.extract_capture import main as extract_main

        bag_dir = tmp_path / "override_bag"
        out_dir = tmp_path / "raw_capture_override"
        t_early = 1_700_000_000_000_000_000
        t_tf = t_early + 100_000_000
        t_late = t_early + 500_000_000

        # Wider TF edge [t_early, t_late] on another link while pelvis->torso
        # only exists at t_tf. Sensor messages at t_late with a non-empty
        # header.frame_id must still resolve via --lidar-frame + TF fallback.
        tf_static_msg = TFMessage(
            transforms=[_make_tf("torso_link", "mid360_link", t_early, xyz=(0.1, 0.0, 0.4))]
        )
        tf_dyn_early = TFMessage(
            transforms=[_make_tf("pelvis", "other_link", t_early, xyz=(1.0, 0.0, 0.0))]
        )
        tf_dyn_mid = TFMessage(
            transforms=[_make_tf("pelvis", "torso_link", t_tf, xyz=(0.0, 0.0, 0.25))]
        )
        tf_dyn_late = TFMessage(
            transforms=[_make_tf("pelvis", "other_link", t_late, xyz=(1.0, 0.0, 0.0))]
        )

        pts = np.array([[0.5, 0.0, 0.0, 10.0]], dtype=np.float32)
        lidar_msg = _make_lidar_cloud("unmapped_driver_frame", t_late, pts)

        imu_msg = Imu()
        imu_msg.header.stamp = _stamp_from_ns(t_late)
        imu_msg.header.frame_id = "unmapped_driver_frame"
        imu_msg.linear_acceleration.z = 9.81

        _write_bag(
            str(bag_dir),
            [
                ("/tf_static", "tf2_msgs/msg/TFMessage", tf_static_msg, t_early),
                ("/tf", "tf2_msgs/msg/TFMessage", tf_dyn_early, t_early),
                ("/tf", "tf2_msgs/msg/TFMessage", tf_dyn_mid, t_tf),
                ("/tf", "tf2_msgs/msg/TFMessage", tf_dyn_late, t_late),
                ("/livox/lidar", "sensor_msgs/msg/PointCloud2", lidar_msg, t_late),
                ("/livox/imu", "sensor_msgs/msg/Imu", imu_msg, t_late),
            ],
        )

        rc = extract_main(
            [
                "--bag",
                str(bag_dir),
                "--output",
                str(out_dir),
                "--lidar-frame",
                "mid360_link",
            ]
        )
        assert rc == 0

        meta = yaml.safe_load((out_dir / "metadata.yaml").read_text())
        assert meta["lidar_summary"]["point_count"] == 1
        assert meta["imu_summary"]["sample_count"] == 1
        assert meta["tf_diagnostics"]["tf_clamped_count"] >= 2
        points = np.load(out_dir / "lidar" / "points_pelvis.npy")
        np.testing.assert_allclose(points[0], [0.6, 0.0, 0.65], atol=1e-5)

    @pytest.mark.parametrize(
        "extra_args",
        [
            [],
            ["--item-name", ""],
            ["--item-name", "   "],
        ],
    )
    def test_item_mode_requires_non_empty_item_name(self, tmp_path, extra_args):
        from g1_scene_capture.extract_capture import main as extract_main

        bag_dir = tmp_path / "item_missing_name_bag"
        out_dir = tmp_path / "item_missing_name_out"
        t0 = 1_700_000_000_000_000_000

        tf_static_msg = TFMessage(
            transforms=[_make_tf("pelvis", "torso_link", t0)]
        )
        _write_bag(
            str(bag_dir),
            [("/tf_static", "tf2_msgs/msg/TFMessage", tf_static_msg, t0)],
        )

        with pytest.raises(ValueError, match="item_name"):
            extract_main(
                [
                    "--bag",
                    str(bag_dir),
                    "--output",
                    str(out_dir),
                    "--mode",
                    "item",
                    *extra_args,
                ]
            )
        assert not out_dir.exists()

    def test_item_mode_extraction_records_item_metadata_and_resolves_sensors(
        self, tmp_path
    ):
        from g1_scene_capture.extract_capture import main as extract_main

        bag_dir = tmp_path / "item_happy_bag"
        out_dir = tmp_path / "item_happy_out"
        t0 = 1_700_000_000_000_000_000
        t1 = t0 + 100_000_000

        tf_static_msg = TFMessage(
            transforms=[
                _make_tf("pelvis", "torso_link", t0, xyz=(0.0, 0.0, 0.25)),
                _make_tf("torso_link", "mid360_link", t0, xyz=(0.1, 0.0, 0.4)),
                _make_tf("torso_link", "d435_link", t0, xyz=(0.05, 0.02, 0.35)),
                _make_tf(
                    "d435_link",
                    "d435_color_optical_frame",
                    t0,
                    xyz=(0.0, 0.0, 0.0),
                ),
            ]
        )

        js_msg = JointState(name=["waist_yaw_joint"], position=[0.15])
        js_msg.header.stamp = _stamp_from_ns(t1)

        pts = np.array([[1.0, -0.5, 0.2, 55.0]], dtype=np.float32)
        lidar_msg = _make_lidar_cloud("mid360_link", t1, pts)

        imu_msg = Imu()
        imu_msg.header.stamp = _stamp_from_ns(t1)
        imu_msg.header.frame_id = "mid360_link"
        imu_msg.linear_acceleration.z = 9.81

        color_info = _make_camera_info(
            "d435_color_optical_frame",
            t0,
            width=8,
            height=6,
            fx=500.0,
            fy=500.0,
            cx=4.0,
            cy=3.0,
        )
        bgr = np.zeros((6, 8, 3), dtype=np.uint8)
        bgr[3, 4] = [15, 45, 210]
        color_msg = _make_color_image("d435_color_optical_frame", t1, bgr)

        depth_mm = np.zeros((6, 8), dtype=np.uint16)
        depth_mm[3, 4] = 1250
        aligned_depth_msg = _make_depth_image_16uc1(
            "d435_color_optical_frame", t1, depth_mm
        )

        _write_bag(
            str(bag_dir),
            [
                ("/tf_static", "tf2_msgs/msg/TFMessage", tf_static_msg, t0),
                ("/joint_states", "sensor_msgs/msg/JointState", js_msg, t1),
                ("/livox/lidar", "sensor_msgs/msg/PointCloud2", lidar_msg, t1),
                ("/livox/imu", "sensor_msgs/msg/Imu", imu_msg, t1),
                (
                    "/camera/d435/color/camera_info",
                    "sensor_msgs/msg/CameraInfo",
                    color_info,
                    t0,
                ),
                (
                    "/camera/d435/color/image_raw",
                    "sensor_msgs/msg/Image",
                    color_msg,
                    t1,
                ),
                (
                    "/camera/d435/aligned_depth_to_color/image_raw",
                    "sensor_msgs/msg/Image",
                    aligned_depth_msg,
                    t1,
                ),
            ],
        )

        rc = extract_main(
            [
                "--bag",
                str(bag_dir),
                "--output",
                str(out_dir),
                "--mode",
                "item",
                "--scene-name",
                "conveyor_cell",
                "--item-name",
                "bread_roll",
            ]
        )
        assert rc == 0

        meta = yaml.safe_load((out_dir / "metadata.yaml").read_text())
        assert meta["schema_version"] == 1
        assert meta["mode"] == "item"
        assert meta["scene_name"] == "conveyor_cell"
        assert meta["item_name"] == "bread_roll"
        assert meta["root_frame"] == "pelvis"
        assert meta["depth_source"] == "aligned"
        assert meta["joint_states"]["positions_by_name"][
            "waist_yaw_joint"
        ] == pytest.approx(0.15)

        points = np.load(out_dir / "lidar" / "points_pelvis.npy")
        np.testing.assert_allclose(points, [[1.1, -0.5, 0.85]], atol=1e-4)

        imu_npz = np.load(out_dir / "imu" / "samples.npz")
        np.testing.assert_allclose(
            imu_npz["linear_acceleration_pelvis"][0], [0.0, 0.0, 9.81], atol=1e-4
        )

        rgbd_frame = np.load(out_dir / "rgbd" / "frame_0000.npz")
        assert tuple(rgbd_frame["rgb"][3, 4]) == (210, 45, 15)
        assert rgbd_frame["depth_m"][3, 4] == pytest.approx(1.25, abs=1e-4)
        np.testing.assert_allclose(
            rgbd_frame["T_pelvis_camera"][:3, 3], [0.05, 0.02, 0.60], atol=1e-5
        )

    def test_static_mode_omits_item_name_in_metadata(self, tmp_path):
        from g1_scene_capture.extract_capture import main as extract_main

        bag_dir = tmp_path / "static_ignores_item_bag"
        out_dir = tmp_path / "static_ignores_item_out"
        t0 = 1_700_000_000_000_000_000
        t1 = t0 + 100_000_000

        tf_static_msg = TFMessage(
            transforms=[_make_tf("pelvis", "mid360_link", t0)]
        )
        pts = np.array([[1.0, 0.0, 0.0, 10.0]], dtype=np.float32)
        lidar_msg = _make_lidar_cloud("mid360_link", t1, pts)

        _write_bag(
            str(bag_dir),
            [
                ("/tf_static", "tf2_msgs/msg/TFMessage", tf_static_msg, t0),
                ("/livox/lidar", "sensor_msgs/msg/PointCloud2", lidar_msg, t1),
            ],
        )

        rc = extract_main(
            [
                "--bag",
                str(bag_dir),
                "--output",
                str(out_dir),
                "--mode",
                "static",
                "--scene-name",
                "conveyor_cell",
                "--item-name",
                "stale_item",
            ]
        )
        assert rc == 0

        meta = yaml.safe_load((out_dir / "metadata.yaml").read_text())
        assert meta["mode"] == "static"
        assert meta["scene_name"] == "conveyor_cell"
        assert meta["item_name"] is None

    def test_livox_mixed_dtype_pointcloud_extraction(self, tmp_path):
        from g1_scene_capture.extract_capture import main as extract_main

        bag_dir = tmp_path / "livox_mixed_bag"
        out_dir = tmp_path / "livox_mixed_out"
        t0 = 1_700_000_000_000_000_000
        t1 = t0 + 100_000_000
        t2 = t0 + 200_000_000

        tf_static_msg = TFMessage(
            transforms=[
                _make_tf("pelvis", "mid360_link", t0, xyz=(0.1, 0.0, 0.65)),
            ]
        )
        pts = np.array(
            [
                [1.0, 0.5, -0.2, 42.0],
                [float("nan"), 0.0, 0.0, 0.0],
                [0.2, -0.3, 0.1, 100.0],
            ],
            dtype=np.float32,
        )
        mixed_cloud = _make_livox_mixed_dtype_cloud("mid360_link", t1, pts)
        empty_cloud = _make_livox_mixed_dtype_cloud(
            "mid360_link", t2, np.empty((0, 4), dtype=np.float32)
        )

        _write_bag(
            str(bag_dir),
            [
                ("/tf_static", "tf2_msgs/msg/TFMessage", tf_static_msg, t0),
                ("/livox/lidar", "sensor_msgs/msg/PointCloud2", mixed_cloud, t1),
                ("/livox/lidar", "sensor_msgs/msg/PointCloud2", empty_cloud, t2),
            ],
        )

        rc = extract_main(["--bag", str(bag_dir), "--output", str(out_dir)])
        assert rc == 0

        meta = yaml.safe_load((out_dir / "metadata.yaml").read_text())
        assert meta["lidar_summary"]["frame_count"] == 2
        assert meta["lidar_summary"]["point_count"] == 2

        points_all = np.load(out_dir / "lidar" / "points_pelvis.npy")
        expected_pts = np.array(
            [
                [1.1, 0.5, 0.45],
                [0.3, -0.3, 0.75],
            ],
            dtype=np.float32,
        )
        np.testing.assert_allclose(points_all, expected_pts, atol=1e-4)
        intensities_all = np.load(out_dir / "lidar" / "intensities.npy")
        np.testing.assert_allclose(intensities_all, [42.0, 100.0], atol=1e-4)

    def test_imu_livox_frame_falls_back_to_mid360_link(self, tmp_path):
        from g1_scene_capture.extract_capture import main as extract_main

        bag_dir = tmp_path / "imu_fallback_bag"
        out_dir = tmp_path / "imu_fallback_out"
        t0 = 1_700_000_000_000_000_000
        t1 = t0 + 100_000_000

        # 180 deg roll around X on mid360_link; no livox_frame in TF.
        q_roll_pi = (1.0, 0.0, 0.0, 0.0)
        tf_static_msg = TFMessage(
            transforms=[
                _make_tf("pelvis", "torso_link", t0, xyz=(0.0, 0.0, 0.25)),
                _make_tf(
                    "torso_link",
                    "mid360_link",
                    t0,
                    xyz=(0.1, 0.0, 0.4),
                    xyzw=q_roll_pi,
                ),
            ]
        )

        imu_msg = Imu()
        imu_msg.header.stamp = _stamp_from_ns(t1)
        imu_msg.header.frame_id = "livox_frame"
        imu_msg.linear_acceleration.z = -9.81

        _write_bag(
            str(bag_dir),
            [
                ("/tf_static", "tf2_msgs/msg/TFMessage", tf_static_msg, t0),
                ("/livox/imu", "sensor_msgs/msg/Imu", imu_msg, t1),
            ],
        )

        rc = extract_main(["--bag", str(bag_dir), "--output", str(out_dir)])
        assert rc == 0

        meta = yaml.safe_load((out_dir / "metadata.yaml").read_text())
        assert meta["imu_summary"]["sample_count"] == 1
        np.testing.assert_allclose(
            meta["imu_summary"]["gravity_direction_pelvis"],
            [0.0, 0.0, -1.0],
            atol=1e-5,
        )
        assert "livox_frame" not in meta["tf_diagnostics"]["skipped_tf_frames"]

    def test_imu_livox_frame_uses_explicit_tf_when_present(self, tmp_path):
        from g1_scene_capture.extract_capture import main as extract_main

        bag_dir = tmp_path / "imu_explicit_bag"
        out_dir = tmp_path / "imu_explicit_out"
        t0 = 1_700_000_000_000_000_000
        t1 = t0 + 100_000_000

        q_roll_pi = (1.0, 0.0, 0.0, 0.0)
        tf_static_msg = TFMessage(
            transforms=[
                _make_tf("pelvis", "mid360_link", t0),
                _make_tf("pelvis", "livox_frame", t0, xyzw=q_roll_pi),
            ]
        )

        imu_msg = Imu()
        imu_msg.header.stamp = _stamp_from_ns(t1)
        imu_msg.header.frame_id = "livox_frame"
        imu_msg.linear_acceleration.z = -9.81

        _write_bag(
            str(bag_dir),
            [
                ("/tf_static", "tf2_msgs/msg/TFMessage", tf_static_msg, t0),
                ("/livox/imu", "sensor_msgs/msg/Imu", imu_msg, t1),
            ],
        )

        rc = extract_main(["--bag", str(bag_dir), "--output", str(out_dir)])
        assert rc == 0

        imu_npz = np.load(out_dir / "imu" / "samples.npz")
        np.testing.assert_allclose(
            imu_npz["linear_acceleration_pelvis"][0], [0.0, 0.0, 9.81], atol=1e-4
        )

    def test_aligned_depth_falls_back_to_aligned_camera_info(self, tmp_path):
        from g1_scene_capture.extract_capture import main as extract_main

        bag_dir = tmp_path / "aligned_info_fallback_bag"
        out_dir = tmp_path / "aligned_info_fallback_out"
        t0 = 1_700_000_000_000_000_000
        t1 = t0 + 100_000_000

        tf_static_msg = TFMessage(
            transforms=[_make_tf("pelvis", "d435_color_optical_frame", t0)]
        )
        aligned_info = _make_camera_info(
            "d435_color_optical_frame", t0, 8, 6, 520.0, 520.0, 4.0, 3.0
        )
        color_msg = _make_color_image(
            "d435_color_optical_frame", t1, np.zeros((6, 8, 3), dtype=np.uint8)
        )
        aligned_mm = np.zeros((6, 8), dtype=np.uint16)
        aligned_mm[2, 3] = 1750
        aligned_msg = _make_depth_image_16uc1(
            "d435_color_optical_frame", t1, aligned_mm
        )

        _write_bag(
            str(bag_dir),
            [
                ("/tf_static", "tf2_msgs/msg/TFMessage", tf_static_msg, t0),
                (
                    "/camera/d435/aligned_depth_to_color/camera_info",
                    "sensor_msgs/msg/CameraInfo",
                    aligned_info,
                    t0,
                ),
                (
                    "/camera/d435/color/image_raw",
                    "sensor_msgs/msg/Image",
                    color_msg,
                    t1,
                ),
                (
                    "/camera/d435/aligned_depth_to_color/image_raw",
                    "sensor_msgs/msg/Image",
                    aligned_msg,
                    t1,
                ),
            ],
        )

        rc = extract_main(["--bag", str(bag_dir), "--output", str(out_dir)])
        assert rc == 0

        meta = yaml.safe_load((out_dir / "metadata.yaml").read_text())
        assert meta["depth_source"] == "aligned"
        assert meta["camera_intrinsics"]["color"]["fx"] == pytest.approx(520.0)
        rgbd_frame = np.load(out_dir / "rgbd" / "frame_0000.npz")
        assert rgbd_frame["depth_m"][2, 3] == pytest.approx(1.75, abs=1e-4)

    def test_aligned_depth_without_camera_info_raises(self, tmp_path):
        from g1_scene_capture.extract_capture import main as extract_main

        bag_dir = tmp_path / "aligned_missing_info_bag"
        out_dir = tmp_path / "aligned_missing_info_out"
        t0 = 1_700_000_000_000_000_000
        t1 = t0 + 100_000_000

        tf_static_msg = TFMessage(
            transforms=[_make_tf("pelvis", "d435_color_optical_frame", t0)]
        )
        color_msg = _make_color_image(
            "d435_color_optical_frame", t1, np.zeros((6, 8, 3), dtype=np.uint8)
        )
        aligned_mm = np.ones((6, 8), dtype=np.uint16) * 1000
        aligned_msg = _make_depth_image_16uc1(
            "d435_color_optical_frame", t1, aligned_mm
        )

        _write_bag(
            str(bag_dir),
            [
                ("/tf_static", "tf2_msgs/msg/TFMessage", tf_static_msg, t0),
                (
                    "/camera/d435/color/image_raw",
                    "sensor_msgs/msg/Image",
                    color_msg,
                    t1,
                ),
                (
                    "/camera/d435/aligned_depth_to_color/image_raw",
                    "sensor_msgs/msg/Image",
                    aligned_msg,
                    t1,
                ),
            ],
        )

        with pytest.raises(RuntimeError, match="CameraInfo"):
            extract_main(["--bag", str(bag_dir), "--output", str(out_dir)])
        assert not out_dir.exists()

    def test_reextracting_shorter_bag_removes_stale_rgbd_and_lidar_frames(
        self, tmp_path
    ):
        from g1_scene_capture.extract_capture import main as extract_main

        bag_long = tmp_path / "bag_long"
        bag_short = tmp_path / "bag_short"
        out_dir = tmp_path / "raw_capture"

        t0 = 1_700_000_000_000_000_000
        dt = 100_000_000

        tf_static_msg = TFMessage(
            transforms=[
                _make_tf("pelvis", "mid360_link", t0),
                _make_tf("pelvis", "d435_color_optical_frame", t0),
            ]
        )
        color_info = _make_camera_info(
            "d435_color_optical_frame", t0, 8, 6, 500.0, 500.0, 4.0, 3.0
        )

        def _build_bag(bag_path, frame_count: int, depth_mm_val: int, lidar_x: float):
            records = [
                ("/tf_static", "tf2_msgs/msg/TFMessage", tf_static_msg, t0),
                (
                    "/camera/d435/color/camera_info",
                    "sensor_msgs/msg/CameraInfo",
                    color_info,
                    t0,
                ),
            ]
            bgr = np.zeros((6, 8, 3), dtype=np.uint8)
            depth_mm = np.zeros((6, 8), dtype=np.uint16)
            depth_mm[3, 4] = depth_mm_val
            pts = np.array([[lidar_x, 0.0, 0.0, 10.0]], dtype=np.float32)
            for idx in range(frame_count):
                stamp_ns = t0 + idx * dt
                records.append(
                    (
                        "/livox/lidar",
                        "sensor_msgs/msg/PointCloud2",
                        _make_lidar_cloud("mid360_link", stamp_ns, pts),
                        stamp_ns,
                    )
                )
                records.append(
                    (
                        "/camera/d435/color/image_raw",
                        "sensor_msgs/msg/Image",
                        _make_color_image("d435_color_optical_frame", stamp_ns, bgr),
                        stamp_ns,
                    )
                )
                records.append(
                    (
                        "/camera/d435/aligned_depth_to_color/image_raw",
                        "sensor_msgs/msg/Image",
                        _make_depth_image_16uc1(
                            "d435_color_optical_frame", stamp_ns, depth_mm
                        ),
                        stamp_ns,
                    )
                )
            _write_bag(str(bag_path), records)

        _build_bag(bag_long, frame_count=3, depth_mm_val=1500, lidar_x=1.0)
        _build_bag(bag_short, frame_count=1, depth_mm_val=2250, lidar_x=2.0)

        assert extract_main(["--bag", str(bag_long), "--output", str(out_dir)]) == 0
        assert sorted(p.name for p in (out_dir / "rgbd").glob("frame_*.npz")) == [
            "frame_0000.npz",
            "frame_0001.npz",
            "frame_0002.npz",
        ]
        assert sorted(p.name for p in (out_dir / "lidar").glob("frame_*.npz")) == [
            "frame_0000.npz",
            "frame_0001.npz",
            "frame_0002.npz",
        ]

        assert extract_main(["--bag", str(bag_short), "--output", str(out_dir)]) == 0
        assert sorted(p.name for p in (out_dir / "rgbd").glob("frame_*.npz")) == [
            "frame_0000.npz"
        ]
        assert sorted(p.name for p in (out_dir / "lidar").glob("frame_*.npz")) == [
            "frame_0000.npz"
        ]
        meta = yaml.safe_load((out_dir / "metadata.yaml").read_text())
        assert meta["rgbd_summary"]["frame_count"] == 1
        assert meta["lidar_summary"]["frame_count"] == 1
        assert np.load(out_dir / "rgbd" / "frame_0000.npz")["depth_m"][
            3, 4
        ] == pytest.approx(2.25, abs=1e-4)
        np.testing.assert_allclose(
            np.load(out_dir / "lidar" / "points_pelvis.npy"),
            [[2.0, 0.0, 0.0]],
            atol=1e-4,
        )

    def test_reextracting_bag_without_intensity_removes_stale_intensities(
        self, tmp_path
    ):
        from g1_scene_capture.extract_capture import main as extract_main

        bag_with_intensity = tmp_path / "bag_with_intensity"
        bag_xyz_only = tmp_path / "bag_xyz_only"
        out_dir = tmp_path / "raw_capture"

        t0 = 1_700_000_000_000_000_000
        t1 = t0 + 100_000_000
        tf_static_msg = TFMessage(transforms=[_make_tf("pelvis", "mid360_link", t0)])

        _write_bag(
            str(bag_with_intensity),
            [
                ("/tf_static", "tf2_msgs/msg/TFMessage", tf_static_msg, t0),
                (
                    "/livox/lidar",
                    "sensor_msgs/msg/PointCloud2",
                    _make_lidar_cloud(
                        "mid360_link",
                        t1,
                        np.array([[1.0, 0.0, 0.0, 50.0]], dtype=np.float32),
                    ),
                    t1,
                ),
            ],
        )
        _write_bag(
            str(bag_xyz_only),
            [
                ("/tf_static", "tf2_msgs/msg/TFMessage", tf_static_msg, t0),
                (
                    "/livox/lidar",
                    "sensor_msgs/msg/PointCloud2",
                    _make_lidar_xyz_only_cloud(
                        "mid360_link",
                        t1,
                        np.array([[2.0, 0.0, 0.0]], dtype=np.float32),
                    ),
                    t1,
                ),
            ],
        )

        assert (
            extract_main(
                ["--bag", str(bag_with_intensity), "--output", str(out_dir)]
            )
            == 0
        )
        assert (out_dir / "lidar" / "intensities.npy").is_file()

        assert extract_main(["--bag", str(bag_xyz_only), "--output", str(out_dir)]) == 0
        assert not (out_dir / "lidar" / "intensities.npy").exists()
        meta = yaml.safe_load((out_dir / "metadata.yaml").read_text())
        assert meta["lidar_summary"]["has_intensity"] is False

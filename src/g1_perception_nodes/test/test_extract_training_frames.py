"""Tests for extract_training_frames CLI across npz, bag, and live sources."""

import builtins
import threading
import time

import cv2
import numpy as np
import pytest

try:
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from rclpy.serialization import serialize_message
    import rosbag2_py
    from sensor_msgs.msg import Image

    _HAS_ROS = True
except ImportError:
    _HAS_ROS = False

_ROS_SKIP_REASON = "ROS 2 / rosbag2_py not installed (run inside container)"


def _make_color_msg(
    width: int,
    height: int,
    rgb_pixel: tuple,
    encoding: str = "rgb8",
    stamp_ns: int = 1_700_000_000_000_000_000,
) -> "Image":
    msg = Image()
    msg.header.stamp.sec = int(stamp_ns // 1_000_000_000)
    msg.header.stamp.nanosec = int(stamp_ns % 1_000_000_000)
    msg.header.frame_id = "d435_color_optical_frame"
    msg.height = height
    msg.width = width
    msg.encoding = encoding
    msg.is_bigendian = 0
    msg.step = width * 3
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, :] = rgb_pixel
    msg.data = arr.tobytes()
    return msg


def _write_color_bag(bag_dir, topic: str, messages) -> None:
    writer = rosbag2_py.SequentialWriter()
    writer.open(
        rosbag2_py.StorageOptions(uri=str(bag_dir), storage_id="sqlite3"),
        rosbag2_py.ConverterOptions(
            input_serialization_format="cdr",
            output_serialization_format="cdr",
        ),
    )
    writer.create_topic(
        rosbag2_py.TopicMetadata(
            name=topic,
            type="sensor_msgs/msg/Image",
            serialization_format="cdr",
        )
    )
    for idx, msg in enumerate(messages):
        stamp_ns = 1_700_000_000_000_000_000 + idx * 50_000_000
        writer.write(topic, serialize_message(msg), stamp_ns)
    del writer


def _write_npz_frame(path, rgb_array: np.ndarray) -> None:
    np.savez(path, rgb=rgb_array)


class TestNpzFrameExtraction:
    """Verify PNG extraction from .npz RGB-D capture bundles."""

    def test_extracts_npz_bundle_with_stride_max_frames_and_rgb_order_without_ros(
        self, tmp_path, monkeypatch
    ):
        real_import = builtins.__import__

        def _forbid_ros(name, globals=None, locals=None, fromlist=(), level=0):
            top = name.split(".", 1)[0]
            if top in ("rclpy", "rosbag2_py", "sensor_msgs", "rosidl_runtime_py"):
                raise AssertionError(
                    f"npz mode unexpectedly imported ROS module {name}"
                )
            return real_import(name, globals, locals, fromlist, level)

        monkeypatch.setattr(builtins, "__import__", _forbid_ros)

        from g1_perception_nodes.extract_training_frames import main as extract_main

        bundle_dir = tmp_path / "yellow_sponge"
        rgbd_dir = bundle_dir / "rgbd"
        rgbd_dir.mkdir(parents=True)

        # Create 5 frames with distinct R/G/B values to verify RGB->BGR conversion
        for idx in range(5):
            rgb = np.zeros((16, 24, 3), dtype=np.uint8)
            rgb[:, :] = (200 + idx, 50, 10)  # R=200+idx, G=50, B=10
            _write_npz_frame(rgbd_dir / f"frame_{idx:04d}.npz", rgb)

        out_dir = tmp_path / "out_frames"
        rc = extract_main(
            [
                "npz",
                "--input",
                str(bundle_dir),
                "--output",
                str(out_dir),
                "--stride",
                "2",
                "--max-frames",
                "2",
            ]
        )
        assert rc == 0

        saved = sorted(out_dir.glob("*.png"))
        assert [p.name for p in saved] == [
            "yellow_sponge_frame_0000.png",
            "yellow_sponge_frame_0002.png",
        ]

        img0 = cv2.imread(str(saved[0]), cv2.IMREAD_COLOR)
        img2 = cv2.imread(str(saved[1]), cv2.IMREAD_COLOR)
        assert img0.shape == (16, 24, 3)
        # OpenCV reads BGR: (B=10, G=50, R=200) and (B=10, G=50, R=202)
        assert tuple(img0[0, 0]) == (10, 50, 200)
        assert tuple(img2[0, 0]) == (10, 50, 202)

    def test_extracts_direct_rgbd_dir_and_single_npz_file(self, tmp_path):
        from g1_perception_nodes.extract_training_frames import main as extract_main

        # Direct rgbd directory uses parent directory name as default prefix
        rgbd_dir = tmp_path / "blue_box" / "rgbd"
        rgbd_dir.mkdir(parents=True)
        for idx in range(2):
            rgb = np.full((8, 10, 3), (10, 20, 240), dtype=np.uint8)
            _write_npz_frame(rgbd_dir / f"frame_{idx:04d}.npz", rgb)

        out_dir = tmp_path / "out_direct"
        assert (
            extract_main(["npz", "--input", str(rgbd_dir), "--output", str(out_dir)])
            == 0
        )
        assert sorted(p.name for p in out_dir.glob("*.png")) == [
            "blue_box_frame_0000.png",
            "blue_box_frame_0001.png",
        ]

        # Single .npz file with explicit prefix
        single_out = tmp_path / "out_single"
        assert (
            extract_main(
                [
                    "npz",
                    "--input",
                    str(rgbd_dir / "frame_0001.npz"),
                    "--output",
                    str(single_out),
                    "--prefix",
                    "custom_clip",
                ]
            )
            == 0
        )
        assert [p.name for p in single_out.glob("*.png")] == [
            "custom_clip_frame_0000.png"
        ]

    def test_npz_fails_on_missing_input_invalid_stride_or_missing_rgb(self, tmp_path):
        from g1_perception_nodes.extract_training_frames import main as extract_main

        out_dir = tmp_path / "out_err"

        assert (
            extract_main(
                ["npz", "--input", str(tmp_path / "missing"), "--output", str(out_dir)]
            )
            != 0
        )
        assert (
            extract_main(
                [
                    "npz",
                    "--input",
                    str(tmp_path),
                    "--output",
                    str(out_dir),
                    "--stride",
                    "0",
                ]
            )
            != 0
        )

        bad_npz = tmp_path / "bad.npz"
        np.savez(bad_npz, depth_m=np.zeros((8, 8), dtype=np.float32))
        assert (
            extract_main(["npz", "--input", str(bad_npz), "--output", str(out_dir)])
            != 0
        )


@pytest.mark.skipif(not _HAS_ROS, reason=_ROS_SKIP_REASON)
class TestBagFrameExtraction:
    """Verify PNG extraction from recorded ROS 2 bags."""

    def test_extracts_bag_color_topic_at_stride(self, tmp_path):
        from g1_perception_nodes.extract_training_frames import main as extract_main

        bag_dir = tmp_path / "demo_bag"
        messages = [
            _make_color_msg(20, 12, (180 + i, 40, 15), encoding="rgb8")
            for i in range(5)
        ]
        _write_color_bag(bag_dir, "/camera/d435/color/image_raw", messages)

        out_dir = tmp_path / "bag_frames"
        rc = extract_main(
            [
                "bag",
                "--input",
                str(bag_dir),
                "--output",
                str(out_dir),
                "--stride",
                "2",
                "--max-frames",
                "2",
            ]
        )
        assert rc == 0

        saved = sorted(out_dir.glob("*.png"))
        assert [p.name for p in saved] == [
            "demo_bag_frame_0000.png",
            "demo_bag_frame_0002.png",
        ]
        img0 = cv2.imread(str(saved[0]), cv2.IMREAD_COLOR)
        img2 = cv2.imread(str(saved[1]), cv2.IMREAD_COLOR)
        assert tuple(img0[0, 0]) == (15, 40, 180)
        assert tuple(img2[0, 0]) == (15, 40, 182)

    def test_bag_fails_on_missing_path_or_missing_topic(self, tmp_path):
        from g1_perception_nodes.extract_training_frames import main as extract_main

        bag_dir = tmp_path / "other_topic_bag"
        _write_color_bag(
            bag_dir,
            "/other/image",
            [_make_color_msg(16, 12, (10, 20, 30))],
        )
        out_dir = tmp_path / "bag_err"

        assert (
            extract_main(
                ["bag", "--input", str(tmp_path / "missing"), "--output", str(out_dir)]
            )
            != 0
        )
        assert (
            extract_main(["bag", "--input", str(bag_dir), "--output", str(out_dir)])
            != 0
        )

    def test_extracts_bag_color_topic_ignoring_uninstalled_unrelated_topic_types(
        self, tmp_path
    ):
        from g1_perception_nodes.extract_training_frames import main as extract_main

        bag_dir = tmp_path / "mixed_bag"
        writer = rosbag2_py.SequentialWriter()
        writer.open(
            rosbag2_py.StorageOptions(uri=str(bag_dir), storage_id="sqlite3"),
            rosbag2_py.ConverterOptions(
                input_serialization_format="cdr",
                output_serialization_format="cdr",
            ),
        )
        writer.create_topic(
            rosbag2_py.TopicMetadata(
                name="/unitree/custom_uninstalled",
                type="nonexistent_custom_pkg/msg/FakeTelemetry",
                serialization_format="cdr",
            )
        )
        writer.create_topic(
            rosbag2_py.TopicMetadata(
                name="/camera/d435/color/image_raw",
                type="sensor_msgs/msg/Image",
                serialization_format="cdr",
            )
        )
        base_ns = 1_700_000_000_000_000_000
        writer.write("/unitree/custom_uninstalled", b"\x00\x01\x02\x03", base_ns)
        for i in range(3):
            msg = _make_color_msg(20, 12, (180 + i, 40, 15), encoding="rgb8")
            writer.write(
                "/camera/d435/color/image_raw",
                serialize_message(msg),
                base_ns + (i + 1) * 50_000_000,
            )
        del writer

        out_dir = tmp_path / "mixed_frames"
        rc = extract_main(
            [
                "bag",
                "--input",
                str(bag_dir),
                "--output",
                str(out_dir),
                "--stride",
                "2",
            ]
        )
        assert rc == 0

        saved = sorted(out_dir.glob("*.png"))
        assert [p.name for p in saved] == [
            "mixed_bag_frame_0000.png",
            "mixed_bag_frame_0002.png",
        ]
        img0 = cv2.imread(str(saved[0]), cv2.IMREAD_COLOR)
        img2 = cv2.imread(str(saved[1]), cv2.IMREAD_COLOR)
        assert tuple(img0[0, 0]) == (15, 40, 180)
        assert tuple(img2[0, 0]) == (15, 40, 182)


@pytest.mark.skipif(not _HAS_ROS, reason=_ROS_SKIP_REASON)
class TestLiveFrameExtraction:
    """Verify PNG burst capture from a live ROS 2 color image topic."""

    def test_extracts_live_burst_at_stride_and_times_out_when_silent(self, tmp_path):
        from g1_perception_nodes.extract_training_frames import main as extract_main

        if not rclpy.ok():
            rclpy.init()

        topic = "/test_extract_live/color/image_raw"
        pub_node = rclpy.create_node("test_live_frame_publisher")
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        publisher = pub_node.create_publisher(Image, topic, qos)
        executor = SingleThreadedExecutor()
        executor.add_node(pub_node)

        stop_pub = threading.Event()
        published_count = 0

        def _publish_loop():
            nonlocal published_count
            idx = 0
            while not stop_pub.is_set():
                if publisher.get_subscription_count() >= 1:
                    publisher.publish(
                        _make_color_msg(
                            16, 12, (10 + (idx % 240), 60, 25), encoding="rgb8"
                        )
                    )
                    idx += 1
                    published_count = idx
                executor.spin_once(timeout_sec=0.02)
                time.sleep(0.03)

        thread = threading.Thread(target=_publish_loop, daemon=True)
        thread.start()
        try:
            out_dir = tmp_path / "live_frames"
            rc = extract_main(
                [
                    "live",
                    "--topic",
                    topic,
                    "--output",
                    str(out_dir),
                    "--stride",
                    "2",
                    "--count",
                    "3",
                    "--timeout",
                    "5.0",
                    "--prefix",
                    "belt_burst",
                ]
            )
            assert rc == 0
            saved = sorted(out_dir.glob("*.png"))
            assert len(saved) == 3
            assert all(p.name.startswith("belt_burst_frame_") for p in saved)
            r_vals = []
            for path in saved:
                img = cv2.imread(str(path), cv2.IMREAD_COLOR)
                assert img.shape == (12, 16, 3)
                assert tuple(img[0, 0])[:2] == (25, 60)
                r_vals.append(int(img[0, 0, 2]))
            assert r_vals[0] >= 10
            assert r_vals[1] - r_vals[0] >= 2
            assert r_vals[2] - r_vals[1] >= 2
            assert published_count >= 5

            # Silent topic should fail cleanly with exit code != 0
            silent_out = tmp_path / "silent_frames"
            rc_silent = extract_main(
                [
                    "live",
                    "--topic",
                    "/test_extract_live/silent",
                    "--output",
                    str(silent_out),
                    "--count",
                    "1",
                    "--timeout",
                    "0.25",
                ]
            )
            assert rc_silent != 0
        finally:
            stop_pub.set()
            thread.join(timeout=2.0)
            executor.remove_node(pub_node)
            executor.shutdown()
            pub_node.destroy_node()

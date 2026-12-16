"""Integration tests for YoloDetectorNode and DetectorBackend seams."""

import builtins
import sys
import threading
import time
import types
from typing import Sequence

import numpy as np
import pytest
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray

from g1_perception_nodes.detector_backend import (
    DetectorBackend,
    InferenceOptions,
    ItemDetection,
    UltralyticsYoloBackend,
)
from g1_perception_nodes.yolo_detector_node import (
    ANNOTATED_IMAGE_TOPIC,
    DETECTIONS_RELIABLE_QOS,
    DETECTIONS_TOPIC,
    IMAGE_BEST_EFFORT_QOS,
    INPUT_IMAGE_TOPIC,
    YoloDetectorNode,
)


def _make_rgb_image(
    width: int = 160,
    height: int = 120,
    stamp_sec: int = 1700000000,
    stamp_nanosec: int = 123456789,
    frame_id: str = "d435_color_optical_frame",
    encoding: str = "rgb8",
    fill_rgb: tuple = (30, 60, 90),
) -> Image:
    """Construct a synthetic RGB/BGR ROS 2 Image message."""
    msg = Image()
    msg.header.stamp.sec = stamp_sec
    msg.header.stamp.nanosec = stamp_nanosec
    msg.header.frame_id = frame_id
    msg.height = height
    msg.width = width
    msg.encoding = encoding
    msg.is_bigendian = 0
    channels = 4 if encoding in ("rgba8", "bgra8") else 3
    msg.step = width * channels
    arr = np.zeros((height, width, channels), dtype=np.uint8)
    arr[:, :, :3] = fill_rgb
    if channels == 4:
        arr[:, :, 3] = 255
    msg.data = arr.tobytes()
    return msg


class _StubDetectorBackend(DetectorBackend):
    """Injectable stub detector backend recording calls at the node boundary."""

    def __init__(self, detections: Sequence[ItemDetection] = ()):
        self._detections = list(detections)
        self.calls = []
        self._lock = threading.Lock()
        self.entered_first: threading.Event | None = None
        self.release_first: threading.Event | None = None

    def set_detections(self, detections: Sequence[ItemDetection]) -> None:
        with self._lock:
            self._detections = list(detections)

    def detect(
        self,
        image_bgr: np.ndarray,
        options: InferenceOptions,
    ) -> Sequence[ItemDetection]:
        with self._lock:
            call_index = len(self.calls)
            self.calls.append(
                {
                    "shape": image_bgr.shape,
                    "conf_threshold": options.conf_threshold,
                    "iou_threshold": options.iou_threshold,
                    "imgsz": options.imgsz,
                    "device": options.device,
                }
            )
            result = list(self._detections)

        if call_index == 0 and self.entered_first is not None:
            self.entered_first.set()
            if self.release_first is not None:
                self.release_first.wait(timeout=5.0)

        return result


class _PerceptionTestHarness:
    """ROS 2 pub/sub test harness around YoloDetectorNode."""

    def __init__(self, node: YoloDetectorNode):
        self.node = node
        self.helper = rclpy.create_node("test_perception_helper")
        self.image_pub = self.helper.create_publisher(
            Image, INPUT_IMAGE_TOPIC, IMAGE_BEST_EFFORT_QOS
        )
        self.received_detections: list[Detection2DArray] = []
        self.received_annotated: list[Image] = []
        self._lock = threading.Lock()

        self.detections_sub = self.helper.create_subscription(
            Detection2DArray,
            DETECTIONS_TOPIC,
            self._detections_cb,
            DETECTIONS_RELIABLE_QOS,
        )
        self.annotated_sub = self.helper.create_subscription(
            Image,
            ANNOTATED_IMAGE_TOPIC,
            self._annotated_cb,
            IMAGE_BEST_EFFORT_QOS,
        )

        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.executor.add_node(self.helper)

    def _detections_cb(self, msg: Detection2DArray) -> None:
        with self._lock:
            self.received_detections.append(msg)

    def _annotated_cb(self, msg: Image) -> None:
        with self._lock:
            self.received_annotated.append(msg)

    def wait_for_match(self, timeout_sec: float = 2.0) -> None:
        """Spin until DDS endpoints are matched."""
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            self.executor.spin_once(timeout_sec=0.02)
            if (
                self.image_pub.get_subscription_count() >= 1
                and self.node.detections_publisher.get_subscription_count() >= 1
                and self.node.annotated_publisher.get_subscription_count() >= 1
            ):
                return
        raise AssertionError("Timed out waiting for DDS endpoint matching")

    def spin_until(self, predicate, timeout_sec: float = 2.0) -> None:
        """Spin executor until predicate() returns True or timeout expires."""
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            self.executor.spin_once(timeout_sec=0.02)
            if predicate():
                return
        raise AssertionError("Timed out waiting for expected ROS 2 messages")

    def spin_for(self, duration_sec: float) -> None:
        """Spin executor for a fixed duration."""
        deadline = time.monotonic() + duration_sec
        while time.monotonic() < deadline:
            self.executor.spin_once(timeout_sec=0.02)

    def __enter__(self) -> "_PerceptionTestHarness":
        """Match DDS endpoints on context entry and clean up if matching fails."""
        try:
            self.wait_for_match()
        except Exception:
            self.close()
            raise
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        """Close the test harness on context exit."""
        self.close()

    def close(self) -> None:
        """Clean up executor and ROS 2 nodes."""
        self.executor.remove_node(self.node)
        self.executor.remove_node(self.helper)
        self.executor.shutdown()
        self.node.destroy_node()
        self.helper.destroy_node()


class TestCorePubSubContract:
    """Slice 1: Core pub/sub, header preservation, bbox geometry, lazy import."""

    def test_node_imports_and_runs_without_ultralytics_or_torch(self, monkeypatch):
        real_import = builtins.__import__

        def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
            top = name.split(".", 1)[0]
            if top in ("torch", "ultralytics"):
                raise AssertionError(f"Unexpected eager import of {name}")
            return real_import(name, globals, locals, fromlist, level)

        monkeypatch.setattr(builtins, "__import__", _guarded_import)
        stub = _StubDetectorBackend(
            detections=[
                ItemDetection(0, "yellow_sponge", 0.9, 10.0, 10.0, 30.0, 30.0),
            ]
        )
        node = YoloDetectorNode(backend=stub)
        with _PerceptionTestHarness(node) as harness:
            harness.image_pub.publish(_make_rgb_image())
            harness.spin_until(lambda: len(harness.received_detections) >= 1)
            assert "ultralytics" not in sys.modules
            assert "torch" not in sys.modules

    def test_publishes_detection_preserving_header_and_pixel_bbox(self):
        stub = _StubDetectorBackend(
            detections=[
                ItemDetection(
                    class_id=0,
                    item_class="yellow_sponge",
                    score=0.92,
                    x1=10.0,
                    y1=20.0,
                    x2=50.0,
                    y2=80.0,
                )
            ]
        )
        node = YoloDetectorNode(backend=stub)
        with _PerceptionTestHarness(node) as harness:
            img = _make_rgb_image(
                width=160,
                height=120,
                stamp_sec=1700000000,
                stamp_nanosec=123456789,
                frame_id="d435_color_optical_frame",
                encoding="rgb8",
            )
            harness.image_pub.publish(img)
            harness.spin_until(lambda: len(harness.received_detections) >= 1)

            msg = harness.received_detections[-1]
            assert msg.header.stamp.sec == 1700000000
            assert msg.header.stamp.nanosec == 123456789
            assert msg.header.frame_id == "d435_color_optical_frame"
            assert len(msg.detections) == 1

            det = msg.detections[0]
            assert det.header.stamp.sec == 1700000000
            assert det.header.stamp.nanosec == 123456789
            assert det.header.frame_id == "d435_color_optical_frame"
            assert det.bbox.center.position.x == pytest.approx(30.0)
            assert det.bbox.center.position.y == pytest.approx(50.0)
            assert det.bbox.center.theta == pytest.approx(0.0)
            assert det.bbox.size_x == pytest.approx(40.0)
            assert det.bbox.size_y == pytest.approx(60.0)
            assert len(det.results) == 1
            assert det.results[0].hypothesis.class_id == "yellow_sponge"
            assert det.results[0].hypothesis.score == pytest.approx(0.92)

    def test_publishes_detection_with_integer_bbox_coordinates(self):
        stub = _StubDetectorBackend(
            detections=[
                ItemDetection(
                    class_id=0,
                    item_class="yellow_sponge",
                    score=0.94,
                    x1=60,
                    y1=80,
                    x2=220,
                    y2=200,
                )
            ]
        )
        node = YoloDetectorNode(backend=stub)
        with _PerceptionTestHarness(node) as harness:
            harness.image_pub.publish(_make_rgb_image(width=320, height=240))
            harness.spin_until(
                lambda: (
                    len(harness.received_detections) >= 1
                    and len(harness.received_annotated) >= 1
                )
            )

            msg = harness.received_detections[-1]
            assert len(msg.detections) == 1
            det = msg.detections[0]
            assert det.bbox.center.position.x == pytest.approx(140.0)
            assert det.bbox.center.position.y == pytest.approx(140.0)
            assert det.bbox.center.theta == pytest.approx(0.0)
            assert det.bbox.size_x == pytest.approx(160.0)
            assert det.bbox.size_y == pytest.approx(120.0)

    def test_empty_belt_frame_publishes_valid_empty_detection_array(self):
        stub = _StubDetectorBackend(detections=[])
        node = YoloDetectorNode(backend=stub)
        with _PerceptionTestHarness(node) as harness:
            img = _make_rgb_image(
                stamp_sec=1700000100,
                stamp_nanosec=987654321,
                frame_id="d435_color_optical_frame",
            )
            harness.image_pub.publish(img)
            harness.spin_until(lambda: len(harness.received_detections) >= 1)

            msg = harness.received_detections[-1]
            assert msg.header.stamp.sec == 1700000100
            assert msg.header.stamp.nanosec == 987654321
            assert msg.header.frame_id == "d435_color_optical_frame"
            assert len(msg.detections) == 0


class TestConfidenceAndItemClassMapping:
    """Slice 2: Confidence filtering, parameter forwarding, and Item Class mapping."""

    def test_default_conf_threshold_filters_below_half_and_keeps_boundary(self):
        stub = _StubDetectorBackend(
            detections=[
                ItemDetection(0, "yellow_sponge", 0.85, 10.0, 10.0, 30.0, 30.0),
                ItemDetection(1, "blue_box", 0.50, 40.0, 10.0, 60.0, 30.0),
                ItemDetection(2, "yellow_box", 0.49, 70.0, 10.0, 90.0, 30.0),
            ]
        )
        node = YoloDetectorNode(backend=stub)
        with _PerceptionTestHarness(node) as harness:
            harness.image_pub.publish(_make_rgb_image())
            harness.spin_until(lambda: len(harness.received_detections) >= 1)

            msg = harness.received_detections[-1]
            classes = [d.results[0].hypothesis.class_id for d in msg.detections]
            scores = [d.results[0].hypothesis.score for d in msg.detections]
            assert classes == ["yellow_sponge", "blue_box"]
            assert scores == pytest.approx([0.85, 0.50])

    def test_custom_thresholds_and_imgsz_forwarded_and_filtered(self):
        stub = _StubDetectorBackend(
            detections=[
                ItemDetection(0, "yellow_sponge", 0.85, 10.0, 10.0, 30.0, 30.0),
                ItemDetection(3, "medicine_bag", 0.60, 40.0, 10.0, 60.0, 30.0),
            ]
        )
        node = YoloDetectorNode(
            backend=stub,
            parameter_overrides=[
                Parameter("conf_threshold", value=0.70),
                Parameter("iou_threshold", value=0.33),
                Parameter("imgsz", value=320),
            ],
        )
        with _PerceptionTestHarness(node) as harness:
            harness.image_pub.publish(_make_rgb_image())
            harness.spin_until(lambda: len(harness.received_detections) >= 1)

            assert stub.calls[-1]["conf_threshold"] == pytest.approx(0.70)
            assert stub.calls[-1]["iou_threshold"] == pytest.approx(0.33)
            assert stub.calls[-1]["imgsz"] == 320

            msg = harness.received_detections[-1]
            assert [d.results[0].hypothesis.class_id for d in msg.detections] == [
                "yellow_sponge"
            ]

    def test_canonical_item_class_fallback_when_backend_omits_name(self):
        stub = _StubDetectorBackend(
            detections=[
                ItemDetection(1, "", 0.88, 15.0, 15.0, 45.0, 45.0),
                ItemDetection(3, "", 0.77, 55.0, 15.0, 85.0, 45.0),
            ]
        )
        node = YoloDetectorNode(backend=stub)
        with _PerceptionTestHarness(node) as harness:
            harness.image_pub.publish(_make_rgb_image())
            harness.spin_until(lambda: len(harness.received_detections) >= 1)

            msg = harness.received_detections[-1]
            assert [d.results[0].hypothesis.class_id for d in msg.detections] == [
                "blue_box",
                "medicine_bag",
            ]

    @pytest.mark.parametrize(
        "override_value,expected_first,expected_second",
        [
            ("sponge_a,box_b,box_c,bag_d", "sponge_a", "box_b"),
            ('{"0": "custom_sponge"}', "custom_sponge", "blue_box"),
        ],
    )
    def test_item_class_names_override_supports_csv_and_json(
        self, override_value, expected_first, expected_second
    ):
        stub = _StubDetectorBackend(
            detections=[
                ItemDetection(0, "yellow_sponge", 0.90, 10.0, 10.0, 30.0, 30.0),
                ItemDetection(1, "blue_box", 0.85, 40.0, 10.0, 60.0, 30.0),
            ]
        )
        node = YoloDetectorNode(
            backend=stub,
            parameter_overrides=[
                Parameter("item_class_names", value=override_value),
            ],
        )
        with _PerceptionTestHarness(node) as harness:
            harness.image_pub.publish(_make_rgb_image())
            harness.spin_until(lambda: len(harness.received_detections) >= 1)

            msg = harness.received_detections[-1]
            assert [d.results[0].hypothesis.class_id for d in msg.detections] == [
                expected_first,
                expected_second,
            ]

    def test_item_class_names_override_rejects_json_list(self):
        stub = _StubDetectorBackend()
        node = YoloDetectorNode(backend=stub)
        try:
            results = node.set_parameters(
                [Parameter("item_class_names", value='["list_sponge", "list_box"]')]
            )
            assert len(results) == 1
            assert results[0].successful is False
        finally:
            node.destroy_node()


class TestAnnotatedImagePublication:
    """Slice 3: Conditional /perception/annotated_image pub and runtime toggle."""

    def test_publishes_annotated_image_by_default_with_header_and_drawn_box(self):
        stub = _StubDetectorBackend(
            detections=[
                ItemDetection(0, "yellow_sponge", 0.91, 20.0, 20.0, 100.0, 90.0),
            ]
        )
        node = YoloDetectorNode(backend=stub)
        with _PerceptionTestHarness(node) as harness:
            src_img = _make_rgb_image(
                width=160,
                height=120,
                stamp_sec=1700000200,
                stamp_nanosec=42,
                frame_id="d435_color_optical_frame",
                encoding="rgb8",
                fill_rgb=(10, 20, 30),
            )
            harness.image_pub.publish(src_img)
            harness.spin_until(
                lambda: len(harness.received_detections) >= 1
                and len(harness.received_annotated) >= 1
            )

            ann = harness.received_annotated[-1]
            assert ann.header.stamp.sec == 1700000200
            assert ann.header.stamp.nanosec == 42
            assert ann.header.frame_id == "d435_color_optical_frame"
            assert ann.height == 120
            assert ann.width == 160
            assert ann.encoding == "bgr8"

            ann_arr = np.frombuffer(ann.data, dtype=np.uint8).reshape((120, 160, 3))
            # Expected uniform BGR frame if nothing was drawn would be (30, 20, 10)
            baseline_bgr = np.full((120, 160, 3), (30, 20, 10), dtype=np.uint8)
            assert not np.array_equal(ann_arr, baseline_bgr)

    def test_publish_annotated_image_false_suppresses_annotated_topic(self):
        stub = _StubDetectorBackend(
            detections=[
                ItemDetection(0, "yellow_sponge", 0.91, 20.0, 20.0, 100.0, 90.0),
            ]
        )
        node = YoloDetectorNode(
            backend=stub,
            parameter_overrides=[
                Parameter("publish_annotated_image", value=False),
            ],
        )
        with _PerceptionTestHarness(node) as harness:
            harness.image_pub.publish(_make_rgb_image())
            harness.spin_until(lambda: len(harness.received_detections) >= 1)
            harness.spin_for(0.15)

            assert len(harness.received_detections) == 1
            assert len(harness.received_annotated) == 0

    def test_runtime_parameter_toggle_controls_annotated_image_publishing(self):
        stub = _StubDetectorBackend(
            detections=[
                ItemDetection(1, "blue_box", 0.88, 25.0, 25.0, 80.0, 80.0),
            ]
        )
        node = YoloDetectorNode(backend=stub)
        with _PerceptionTestHarness(node) as harness:
            # Initially enabled
            harness.image_pub.publish(_make_rgb_image(stamp_sec=1))
            harness.spin_until(
                lambda: len(harness.received_detections) >= 1
                and len(harness.received_annotated) >= 1
            )

            # Toggle off at runtime
            results = node.set_parameters(
                [Parameter("publish_annotated_image", value=False)]
            )
            assert all(r.successful for r in results)

            harness.image_pub.publish(_make_rgb_image(stamp_sec=2))
            harness.spin_until(lambda: len(harness.received_detections) >= 2)
            harness.spin_for(0.15)
            assert len(harness.received_annotated) == 1

            # Toggle back on at runtime
            results = node.set_parameters(
                [Parameter("publish_annotated_image", value=True)]
            )
            assert all(r.successful for r in results)

            # Reject runtime model_path change
            model_results = node.set_parameters(
                [Parameter("model_path", value="/models/other.pt")]
            )
            assert len(model_results) == 1
            assert model_results[0].successful is False

            harness.image_pub.publish(_make_rgb_image(stamp_sec=3))
            harness.spin_until(
                lambda: len(harness.received_detections) >= 3
                and len(harness.received_annotated) >= 2
            )
            assert harness.received_annotated[-1].header.stamp.sec == 3


class TestLatestFrameWinsAndThrottling:
    """Slice 4: Latest-frame-wins drop semantics and max_fps throttling."""

    def test_latest_frame_wins_drops_stale_intermediate_frames(self):
        stub = _StubDetectorBackend(
            detections=[
                ItemDetection(0, "yellow_sponge", 0.9, 10.0, 10.0, 30.0, 30.0),
            ]
        )
        stub.entered_first = threading.Event()
        stub.release_first = threading.Event()

        node = YoloDetectorNode(backend=stub)
        with _PerceptionTestHarness(node) as harness:
            try:
                # Frame 1 enters backend and blocks
                harness.image_pub.publish(_make_rgb_image(stamp_sec=1))
                harness.spin_until(lambda: stub.entered_first.is_set())

                # Frames 2, 3, 4 arrive while frame 1 is still running inference
                for sec in (2, 3, 4):
                    harness.image_pub.publish(_make_rgb_image(stamp_sec=sec))
                    harness.spin_for(0.03)

                # Release frame 1; worker should skip 2 & 3 and process 4
                stub.release_first.set()
                harness.spin_until(lambda: len(harness.received_detections) >= 2)
                harness.spin_for(0.10)

                stamps = [m.header.stamp.sec for m in harness.received_detections]
                assert stamps == [1, 4]
                assert len(stub.calls) == 2
            finally:
                stub.release_first.set()

    def test_max_fps_throttling_skips_frames_within_period(self):
        stub = _StubDetectorBackend(
            detections=[
                ItemDetection(2, "yellow_box", 0.9, 10.0, 10.0, 30.0, 30.0),
            ]
        )
        fake_now = [10.0]
        node = YoloDetectorNode(
            backend=stub,
            clock_fn=lambda: fake_now[0],
            parameter_overrides=[Parameter("max_fps", value=2.0)],
        )
        with _PerceptionTestHarness(node) as harness:
            # t=10.0 -> processed
            harness.image_pub.publish(_make_rgb_image(stamp_sec=1))
            harness.spin_until(lambda: len(harness.received_detections) >= 1)

            # t=10.1 (< 0.5s elapsed) -> dropped
            fake_now[0] = 10.1
            harness.image_pub.publish(_make_rgb_image(stamp_sec=2))
            harness.spin_for(0.08)

            # t=10.3 (< 0.5s elapsed) -> dropped
            fake_now[0] = 10.3
            harness.image_pub.publish(_make_rgb_image(stamp_sec=3))
            harness.spin_for(0.08)

            # t=10.6 (>= 0.5s elapsed) -> processed
            fake_now[0] = 10.6
            harness.image_pub.publish(_make_rgb_image(stamp_sec=4))
            harness.spin_until(lambda: len(harness.received_detections) >= 2)
            harness.spin_for(0.08)

            stamps = [m.header.stamp.sec for m in harness.received_detections]
            assert stamps == [1, 4]
            assert len(stub.calls) == 2


class TestDeviceResolutionAndLazyUltralyticsAdapter:
    """Slice 5: device=auto resolution and lazy UltralyticsYoloBackend."""

    @pytest.mark.parametrize(
        "requested_device,gpu_available,expected_device,expect_probe",
        [
            ("auto", True, "0", True),
            ("auto", False, "cpu", True),
            ("cuda:0", True, "cuda:0", False),
        ],
    )
    def test_device_resolution(
        self,
        monkeypatch,
        requested_device,
        gpu_available,
        expected_device,
        expect_probe,
    ):
        probe_calls = []
        predict_calls = []

        def _gpu_probe():
            probe_calls.append(True)
            return gpu_available

        class _FakeYolo:
            def __init__(self, model_path, task="detect"):
                self.names = {}

            def predict(self, **kwargs):
                predict_calls.append(kwargs)
                return []

        fake_ultralytics = types.ModuleType("ultralytics")
        fake_ultralytics.YOLO = _FakeYolo
        monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)

        # Direct backend seam check
        backend = UltralyticsYoloBackend(
            "/models/yolo26s.pt", gpu_available_fn=_gpu_probe
        )
        assert probe_calls == []
        backend.detect(
            np.zeros((120, 160, 3), dtype=np.uint8),
            InferenceOptions(
                conf_threshold=0.50,
                iou_threshold=0.45,
                imgsz=640,
                device=requested_device,
            ),
        )
        assert predict_calls[-1]["device"] == expected_device
        assert bool(probe_calls) is expect_probe

        # End-to-end YoloDetectorNode seam check with default backend
        probe_calls.clear()
        predict_calls.clear()
        node = YoloDetectorNode(
            gpu_available_fn=_gpu_probe,
            parameter_overrides=[
                Parameter("model_path", value="/models/yolo26s.pt"),
                Parameter("device", value=requested_device),
            ],
        )
        assert probe_calls == []
        with _PerceptionTestHarness(node) as harness:
            harness.image_pub.publish(_make_rgb_image())
            harness.spin_until(lambda: len(harness.received_detections) >= 1)

            assert predict_calls[-1]["device"] == expected_device
            assert bool(probe_calls) is expect_probe

    def test_ultralytics_backend_imports_lazily_and_adapts_detections(
        self, monkeypatch
    ):
        backend = UltralyticsYoloBackend("/models/yolo26s.pt")
        assert "ultralytics" not in sys.modules

        created = {}
        predict_calls = []

        class _FakeBoxes:
            xyxy = np.array([[10.0, 20.0, 50.0, 80.0]], dtype=np.float32)
            conf = np.array([0.94], dtype=np.float32)
            cls = np.array([2.0], dtype=np.float32)

            def __len__(self):
                return 1

        class _FakeYolo:
            def __init__(self, model_path, task="detect"):
                created["model_path"] = model_path
                created["task"] = task
                self.names = {
                    0: "yellow_sponge",
                    1: "blue_box",
                    2: "yellow_box",
                    3: "medicine_bag",
                }

            def predict(self, **kwargs):
                predict_calls.append(kwargs)
                return [
                    types.SimpleNamespace(
                        boxes=_FakeBoxes(),
                        names=self.names,
                    )
                ]

        fake_ultralytics = types.ModuleType("ultralytics")
        fake_ultralytics.YOLO = _FakeYolo
        monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)

        img_bgr = np.zeros((120, 160, 3), dtype=np.uint8)
        detections = backend.detect(
            img_bgr,
            InferenceOptions(
                conf_threshold=0.55,
                iou_threshold=0.40,
                imgsz=640,
                device="0",
            ),
        )

        assert created == {"model_path": "/models/yolo26s.pt", "task": "detect"}
        assert len(predict_calls) == 1
        assert predict_calls[0]["conf"] == pytest.approx(0.55)
        assert predict_calls[0]["iou"] == pytest.approx(0.40)
        assert predict_calls[0]["imgsz"] == 640
        assert predict_calls[0]["device"] == "0"
        assert predict_calls[0]["verbose"] is False
        assert detections == [
            ItemDetection(
                class_id=2,
                item_class="yellow_box",
                score=pytest.approx(0.94),
                x1=pytest.approx(10.0),
                y1=pytest.approx(20.0),
                x2=pytest.approx(50.0),
                y2=pytest.approx(80.0),
            )
        ]

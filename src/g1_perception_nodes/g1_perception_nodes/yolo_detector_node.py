"""ROS 2 Humble perception node for portable 2D Item detection."""

import json
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import rclpy
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from vision_msgs.msg import (
    Detection2D,
    Detection2DArray,
    ObjectHypothesisWithPose,
)

from g1_perception_nodes.detector_backend import (
    CANONICAL_ITEM_CLASSES,
    DetectorBackend,
    ItemDetection,
    UltralyticsYoloBackend,
    resolve_device,
)
from g1_perception_nodes.image_utils import (
    bgr_to_ros_image,
    draw_detections,
    ros_image_to_bgr,
)

INPUT_IMAGE_TOPIC = "/camera/d435/color/image_raw"
DETECTIONS_TOPIC = "/perception/detections"
ANNOTATED_IMAGE_TOPIC = "/perception/annotated_image"

_IMAGE_BEST_EFFORT_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)
_DETECTIONS_RELIABLE_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    history=HistoryPolicy.KEEP_LAST,
    depth=10,
)


def parse_item_class_override(raw: str) -> Dict[int, str]:
    """Parse optional Item Class name overrides from JSON or comma-separated text."""
    text = str(raw).strip()
    if not text:
        return {}
    if text.startswith("{"):
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError("item_class_names JSON override must be an object")
        return {int(k): str(v).strip() for k, v in parsed.items()}
    if text.startswith("["):
        parsed = json.loads(text)
        if not isinstance(parsed, list):
            raise ValueError("item_class_names JSON override must be a list")
        return {idx: str(name).strip() for idx, name in enumerate(parsed)}

    parts = [part.strip() for part in text.split(",") if part.strip()]
    return {idx: name for idx, name in enumerate(parts)}


def resolve_item_class(
    det: ItemDetection, override_map: Dict[int, str]
) -> str:
    """Resolve the canonical Item Class name for a detection."""
    if det.class_id in override_map:
        return override_map[det.class_id]
    if 0 <= det.class_id < len(CANONICAL_ITEM_CLASSES):
        if not det.item_class or det.item_class == CANONICAL_ITEM_CLASSES[det.class_id]:
            return CANONICAL_ITEM_CLASSES[det.class_id]
    if det.item_class:
        return det.item_class
    return f"class_{det.class_id}"


def _build_detection_array(
    header, detections: Sequence[ItemDetection]
) -> Detection2DArray:
    """Convert ItemDetection sequence into a header-preserving Detection2DArray."""
    array_msg = Detection2DArray()
    array_msg.header = header
    for det in detections:
        det_msg = Detection2D()
        det_msg.header = header
        det_msg.bbox.center.position.x = 0.5 * (det.x1 + det.x2)
        det_msg.bbox.center.position.y = 0.5 * (det.y1 + det.y2)
        det_msg.bbox.center.theta = 0.0
        det_msg.bbox.size_x = max(0.0, det.x2 - det.x1)
        det_msg.bbox.size_y = max(0.0, det.y2 - det.y1)

        hypothesis = ObjectHypothesisWithPose()
        hypothesis.hypothesis.class_id = det.item_class
        hypothesis.hypothesis.score = float(det.score)
        det_msg.results.append(hypothesis)
        array_msg.detections.append(det_msg)
    return array_msg


class YoloDetectorNode(Node):
    """ROS 2 Humble node running latest-frame-wins 2D Item detection."""

    def __init__(
        self,
        *,
        backend: Optional[DetectorBackend] = None,
        gpu_available_fn: Optional[Callable[[], bool]] = None,
        clock_fn: Callable[[], float] = time.monotonic,
        node_name: str = "yolo_detector_node",
        parameter_overrides: Optional[Sequence[Parameter]] = None,
    ) -> None:
        """Initialise parameters, QoS endpoints, and inference worker thread."""
        super().__init__(node_name, parameter_overrides=parameter_overrides)
        self._gpu_available_fn = gpu_available_fn
        self._clock_fn = clock_fn

        self.declare_parameter("model_path", "")
        self.declare_parameter("device", "auto")
        self.declare_parameter("conf_threshold", 0.50)
        self.declare_parameter("iou_threshold", 0.45)
        self.declare_parameter("imgsz", 640)
        self.declare_parameter("max_fps", 0.0)
        self.declare_parameter("publish_annotated_image", True)
        self.declare_parameter("item_class_names", "")

        self._config_lock = threading.Lock()
        self._model_path = ""
        self._requested_device = "auto"
        self._resolved_device = "cpu"
        self._conf_threshold = 0.50
        self._iou_threshold = 0.45
        self._imgsz = 640
        self._max_fps = 0.0
        self._publish_annotated_image = True
        self._item_class_override_map: Dict[int, str] = {}
        self._refresh_config_from_params()

        if backend is not None:
            self._backend = backend
        else:
            self._backend = UltralyticsYoloBackend(self._model_path)

        self.add_on_set_parameters_callback(self._on_set_parameters)

        self.detections_publisher = self.create_publisher(
            Detection2DArray, DETECTIONS_TOPIC, _DETECTIONS_RELIABLE_QOS
        )
        self.annotated_publisher = self.create_publisher(
            Image, ANNOTATED_IMAGE_TOPIC, _IMAGE_BEST_EFFORT_QOS
        )
        self.image_subscription = self.create_subscription(
            Image,
            INPUT_IMAGE_TOPIC,
            self._image_callback,
            _IMAGE_BEST_EFFORT_QOS,
        )

        self._frame_lock = threading.Lock()
        self._pending_frame: Optional[Image] = None
        self._frame_event = threading.Event()
        self._stop_event = threading.Event()
        self._last_processed_time: Optional[float] = None

        self._worker = threading.Thread(
            target=self._inference_loop,
            name=f"{node_name}_worker",
            daemon=True,
        )
        self._worker.start()

    def _refresh_config_from_params(self) -> None:
        """Read all declared parameters into thread-safe attributes."""
        model_path = str(self.get_parameter("model_path").value)
        requested_device = str(self.get_parameter("device").value)
        conf_threshold = float(self.get_parameter("conf_threshold").value)
        iou_threshold = float(self.get_parameter("iou_threshold").value)
        imgsz = int(self.get_parameter("imgsz").value)
        max_fps = float(self.get_parameter("max_fps").value)
        publish_annotated = bool(self.get_parameter("publish_annotated_image").value)
        raw_override = str(self.get_parameter("item_class_names").value)
        override_map = parse_item_class_override(raw_override)
        resolved_device = resolve_device(
            requested_device, gpu_available_fn=self._gpu_available_fn
        )

        with self._config_lock:
            self._model_path = model_path
            self._requested_device = requested_device
            self._resolved_device = resolved_device
            self._conf_threshold = conf_threshold
            self._iou_threshold = iou_threshold
            self._imgsz = imgsz
            self._max_fps = max_fps
            self._publish_annotated_image = publish_annotated
            self._item_class_override_map = override_map

    def _on_set_parameters(
        self, params: List[Parameter]
    ) -> SetParametersResult:
        """Validate and apply runtime parameter updates."""
        with self._config_lock:
            model_path = self._model_path
            requested_device = self._requested_device
            conf_threshold = self._conf_threshold
            iou_threshold = self._iou_threshold
            imgsz = self._imgsz
            max_fps = self._max_fps
            publish_annotated = self._publish_annotated_image
            override_map = dict(self._item_class_override_map)

        try:
            for param in params:
                if param.name == "model_path":
                    if str(param.value) != model_path:
                        return SetParametersResult(
                            successful=False,
                            reason=(
                                "model_path cannot be changed at runtime; "
                                "restart node to swap models"
                            ),
                        )
                elif param.name == "device":
                    requested_device = str(param.value)
                elif param.name == "conf_threshold":
                    conf_threshold = float(param.value)
                    if not 0.0 <= conf_threshold <= 1.0:
                        return SetParametersResult(
                            successful=False,
                            reason="conf_threshold must be between 0.0 and 1.0",
                        )
                elif param.name == "iou_threshold":
                    iou_threshold = float(param.value)
                    if not 0.0 <= iou_threshold <= 1.0:
                        return SetParametersResult(
                            successful=False,
                            reason="iou_threshold must be between 0.0 and 1.0",
                        )
                elif param.name == "imgsz":
                    imgsz = int(param.value)
                    if imgsz <= 0:
                        return SetParametersResult(
                            successful=False,
                            reason="imgsz must be greater than 0",
                        )
                elif param.name == "max_fps":
                    max_fps = float(param.value)
                    if max_fps < 0.0:
                        return SetParametersResult(
                            successful=False,
                            reason="max_fps must be >= 0.0",
                        )
                elif param.name == "publish_annotated_image":
                    publish_annotated = bool(param.value)
                elif param.name == "item_class_names":
                    override_map = parse_item_class_override(str(param.value))
        except (TypeError, ValueError) as exc:
            return SetParametersResult(successful=False, reason=str(exc))

        resolved_device = resolve_device(
            requested_device, gpu_available_fn=self._gpu_available_fn
        )
        with self._config_lock:
            self._model_path = model_path
            self._requested_device = requested_device
            self._resolved_device = resolved_device
            self._conf_threshold = conf_threshold
            self._iou_threshold = iou_threshold
            self._imgsz = imgsz
            self._max_fps = max_fps
            self._publish_annotated_image = publish_annotated
            self._item_class_override_map = override_map
        return SetParametersResult(successful=True)

    def _snapshot_config(
        self,
    ) -> Tuple[str, float, float, int, float, bool, Dict[int, str]]:
        """Capture a consistent snapshot of runtime inference parameters."""
        with self._config_lock:
            return (
                self._resolved_device,
                self._conf_threshold,
                self._iou_threshold,
                self._imgsz,
                self._max_fps,
                self._publish_annotated_image,
                dict(self._item_class_override_map),
            )

    def _image_callback(self, msg: Image) -> None:
        """Store only the latest incoming frame for the worker thread."""
        with self._frame_lock:
            self._pending_frame = msg
            self._frame_event.set()

    def _inference_loop(self) -> None:
        """Process the latest available frame on the background worker thread."""
        while not self._stop_event.is_set():
            self._frame_event.wait(timeout=0.05)
            if self._stop_event.is_set():
                break

            with self._frame_lock:
                msg = self._pending_frame
                self._pending_frame = None
                self._frame_event.clear()

            if msg is None:
                continue

            (
                device,
                conf_threshold,
                iou_threshold,
                imgsz,
                max_fps,
                publish_annotated,
                override_map,
            ) = self._snapshot_config()

            now = self._clock_fn()
            if max_fps > 0.0 and self._last_processed_time is not None:
                if (now - self._last_processed_time) < (1.0 / max_fps):
                    continue
            self._last_processed_time = now

            try:
                image_bgr = ros_image_to_bgr(msg)
                raw_detections = self._backend.detect(
                    image_bgr,
                    conf_threshold=conf_threshold,
                    iou_threshold=iou_threshold,
                    imgsz=imgsz,
                    device=device,
                )
            except Exception as exc:  # noqa: BLE001
                self.get_logger().error(f"Perception inference failed: {exc}")
                continue

            filtered: List[ItemDetection] = []
            for det in raw_detections:
                if det.score < conf_threshold:
                    continue
                canonical_name = resolve_item_class(det, override_map)
                filtered.append(
                    ItemDetection(
                        class_id=det.class_id,
                        item_class=canonical_name,
                        score=det.score,
                        x1=det.x1,
                        y1=det.y1,
                        x2=det.x2,
                        y2=det.y2,
                    )
                )

            detections_msg = _build_detection_array(msg.header, filtered)
            self.detections_publisher.publish(detections_msg)

            if publish_annotated:
                annotated_bgr = draw_detections(image_bgr, filtered)
                annotated_msg = bgr_to_ros_image(annotated_bgr, msg.header)
                self.annotated_publisher.publish(annotated_msg)

    def destroy_node(self) -> bool:
        """Stop the inference worker thread before destroying the ROS 2 node."""
        self._stop_event.set()
        self._frame_event.set()
        if self._worker.is_alive():
            self._worker.join(timeout=2.0)
        return super().destroy_node()


def main(args=None) -> None:
    """Run the YOLO detector node until interrupted."""
    rclpy.init(args=args)
    node = YoloDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

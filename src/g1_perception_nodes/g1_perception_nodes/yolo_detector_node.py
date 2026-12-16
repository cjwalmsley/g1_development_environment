"""ROS 2 Humble perception node for portable 2D Item detection."""

from dataclasses import dataclass
import json
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence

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

IMAGE_BEST_EFFORT_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)
DETECTIONS_RELIABLE_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    history=HistoryPolicy.KEEP_LAST,
    depth=10,
)


@dataclass(frozen=True)
class DetectorConfig:
    """Validated runtime configuration snapshot for YoloDetectorNode."""

    model_path: str
    requested_device: str
    resolved_device: str
    conf_threshold: float
    iou_threshold: float
    imgsz: int
    max_fps: float
    publish_annotated_image: bool
    item_class_override_map: Dict[int, str]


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
        self._config = self._build_validated_config(
            model_path=str(self.get_parameter("model_path").value),
            requested_device=str(self.get_parameter("device").value),
            conf_threshold=float(self.get_parameter("conf_threshold").value),
            iou_threshold=float(self.get_parameter("iou_threshold").value),
            imgsz=int(self.get_parameter("imgsz").value),
            max_fps=float(self.get_parameter("max_fps").value),
            publish_annotated_image=bool(
                self.get_parameter("publish_annotated_image").value
            ),
            raw_override=str(self.get_parameter("item_class_names").value),
        )

        if backend is not None:
            self._backend = backend
        else:
            self._backend = UltralyticsYoloBackend(self._config.model_path)

        self.add_on_set_parameters_callback(self._on_set_parameters)

        self.detections_publisher = self.create_publisher(
            Detection2DArray, DETECTIONS_TOPIC, DETECTIONS_RELIABLE_QOS
        )
        self.annotated_publisher = self.create_publisher(
            Image, ANNOTATED_IMAGE_TOPIC, IMAGE_BEST_EFFORT_QOS
        )
        self.image_subscription = self.create_subscription(
            Image,
            INPUT_IMAGE_TOPIC,
            self._image_callback,
            IMAGE_BEST_EFFORT_QOS,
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

    def _build_validated_config(
        self,
        *,
        model_path: str,
        requested_device: str,
        conf_threshold: float,
        iou_threshold: float,
        imgsz: int,
        max_fps: float,
        publish_annotated_image: bool,
        raw_override: Optional[str] = None,
        override_map: Optional[Dict[int, str]] = None,
    ) -> DetectorConfig:
        """Validate parameter bounds and resolve device and Item Class overrides."""
        if not 0.0 <= conf_threshold <= 1.0:
            raise ValueError("conf_threshold must be between 0.0 and 1.0")
        if not 0.0 <= iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be between 0.0 and 1.0")
        if imgsz <= 0:
            raise ValueError("imgsz must be greater than 0")
        if max_fps < 0.0:
            raise ValueError("max_fps must be >= 0.0")

        resolved_override = (
            parse_item_class_override(raw_override)
            if raw_override is not None
            else dict(override_map or {})
        )
        resolved_device = resolve_device(
            requested_device, gpu_available_fn=self._gpu_available_fn
        )
        return DetectorConfig(
            model_path=model_path,
            requested_device=requested_device,
            resolved_device=resolved_device,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            imgsz=imgsz,
            max_fps=max_fps,
            publish_annotated_image=publish_annotated_image,
            item_class_override_map=resolved_override,
        )

    def _on_set_parameters(
        self, params: List[Parameter]
    ) -> SetParametersResult:
        """Validate and apply runtime parameter updates."""
        current = self._snapshot_config()
        updates = {
            "requested_device": current.requested_device,
            "conf_threshold": current.conf_threshold,
            "iou_threshold": current.iou_threshold,
            "imgsz": current.imgsz,
            "max_fps": current.max_fps,
            "publish_annotated_image": current.publish_annotated_image,
        }
        raw_override: Optional[str] = None

        try:
            for param in params:
                if param.name == "model_path":
                    if str(param.value) != current.model_path:
                        return SetParametersResult(
                            successful=False,
                            reason=(
                                "model_path cannot be changed at runtime; "
                                "restart node to swap models"
                            ),
                        )
                elif param.name == "device":
                    updates["requested_device"] = str(param.value)
                elif param.name in ("conf_threshold", "iou_threshold", "max_fps"):
                    updates[param.name] = float(param.value)
                elif param.name == "imgsz":
                    updates["imgsz"] = int(param.value)
                elif param.name == "publish_annotated_image":
                    updates["publish_annotated_image"] = bool(param.value)
                elif param.name == "item_class_names":
                    raw_override = str(param.value)

            new_config = self._build_validated_config(
                model_path=current.model_path,
                raw_override=raw_override,
                override_map=current.item_class_override_map,
                **updates,
            )
        except (TypeError, ValueError) as exc:
            return SetParametersResult(successful=False, reason=str(exc))

        with self._config_lock:
            self._config = new_config
        return SetParametersResult(successful=True)

    def _snapshot_config(self) -> DetectorConfig:
        """Capture a consistent snapshot of runtime inference parameters."""
        with self._config_lock:
            return self._config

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

            config = self._snapshot_config()

            now = self._clock_fn()
            if config.max_fps > 0.0 and self._last_processed_time is not None:
                if (now - self._last_processed_time) < (1.0 / config.max_fps):
                    continue
            self._last_processed_time = now

            try:
                image_bgr = ros_image_to_bgr(msg)
                raw_detections = self._backend.detect(
                    image_bgr,
                    conf_threshold=config.conf_threshold,
                    iou_threshold=config.iou_threshold,
                    imgsz=config.imgsz,
                    device=config.resolved_device,
                )
            except Exception as exc:  # noqa: BLE001
                self.get_logger().error(f"Perception inference failed: {exc}")
                continue

            filtered: List[ItemDetection] = []
            for det in raw_detections:
                if det.score < config.conf_threshold:
                    continue
                canonical_name = resolve_item_class(
                    det, config.item_class_override_map
                )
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

            if config.publish_annotated_image:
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

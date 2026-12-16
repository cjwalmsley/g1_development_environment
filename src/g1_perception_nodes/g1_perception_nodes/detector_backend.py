"""Detector backend interface and lazy Ultralytics YOLO26 adapter."""

from dataclasses import dataclass
from typing import Callable, Optional, Protocol, Sequence, runtime_checkable

import numpy as np

CANONICAL_ITEM_CLASSES = (
    "yellow_sponge",
    "blue_box",
    "yellow_box",
    "medicine_bag",
)


@dataclass(frozen=True)
class ItemDetection:
    """Single 2D Item detection in pixel coordinates."""

    class_id: int
    item_class: str
    score: float
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True)
class InferenceOptions:
    """Inference options passed from the ROS 2 node to a DetectorBackend."""

    conf_threshold: float
    iou_threshold: float
    imgsz: int
    device: str


@runtime_checkable
class DetectorBackend(Protocol):
    """Injectable detector protocol isolating inference libraries from ROS 2."""

    def detect(
        self,
        image_bgr: np.ndarray,
        options: InferenceOptions,
    ) -> Sequence[ItemDetection]:
        """Run 2D Item detection on a BGR uint8 image."""


def _default_gpu_available() -> bool:
    """Check whether PyTorch reports CUDA or ROCm GPU availability."""
    try:
        import torch  # noqa: PLC0415

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def resolve_device(
    requested_device: str = "auto",
    gpu_available_fn: Optional[Callable[[], bool]] = None,
) -> str:
    """Resolve the compute device string, expanding 'auto' to '0' or 'cpu'."""
    normalized = str(requested_device).strip()
    if not normalized or normalized.lower() == "auto":
        check_gpu = gpu_available_fn or _default_gpu_available
        return "0" if check_gpu() else "cpu"
    return normalized


class UltralyticsYoloBackend:
    """Lazy-loading Ultralytics YOLO26 detector adapter."""

    def __init__(
        self,
        model_path: str,
        *,
        gpu_available_fn: Optional[Callable[[], bool]] = None,
    ) -> None:
        """Store model path and optional GPU probe without importing ultralytics/torch."""
        self._model_path = model_path
        self._gpu_available_fn = gpu_available_fn
        self._model = None

    def _load_model(self):
        """Lazily import ultralytics and instantiate the YOLO model."""
        if self._model is None:
            if not self._model_path:
                raise ValueError("model_path must be set before running inference")
            from ultralytics import YOLO  # noqa: PLC0415

            self._model = YOLO(self._model_path, task="detect")
        return self._model

    def detect(
        self,
        image_bgr: np.ndarray,
        options: InferenceOptions,
    ) -> Sequence[ItemDetection]:
        """Run YOLO26 inference on image_bgr and return ItemDetection instances."""
        model = self._load_model()
        resolved_device = resolve_device(
            options.device, gpu_available_fn=self._gpu_available_fn
        )
        results = model.predict(
            source=image_bgr,
            conf=options.conf_threshold,
            iou=options.iou_threshold,
            imgsz=options.imgsz,
            device=resolved_device,
            verbose=False,
        )
        if not results:
            return []

        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        names = getattr(result, "names", None) or getattr(model, "names", None) or {}
        xyxy_list = boxes.xyxy.tolist()
        conf_list = boxes.conf.tolist()
        cls_list = boxes.cls.tolist()

        detections = []
        for coords, conf, cls_val in zip(xyxy_list, conf_list, cls_list):
            cls_idx = int(cls_val)
            if isinstance(names, dict):
                item_class = str(names.get(cls_idx, ""))
            elif isinstance(names, (list, tuple)) and 0 <= cls_idx < len(names):
                item_class = str(names[cls_idx])
            else:
                item_class = ""
            detections.append(
                ItemDetection(
                    class_id=cls_idx,
                    item_class=item_class,
                    score=float(conf),
                    x1=float(coords[0]),
                    y1=float(coords[1]),
                    x2=float(coords[2]),
                    y2=float(coords[3]),
                )
            )
        return detections

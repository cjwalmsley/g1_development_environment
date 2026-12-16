"""Shared parameter specifications and validated configuration for Item detection."""

from dataclasses import dataclass, replace
import json
from typing import Any, Dict, Mapping, Tuple

from g1_perception_nodes.detector_backend import InferenceOptions


@dataclass(frozen=True)
class ParameterSpec:
    """Single-source specification for a YoloDetectorNode ROS 2 parameter."""

    name: str
    value_type: type
    default: Any
    launch_default: str
    description: str


PARAMETER_SPECS: Tuple[ParameterSpec, ...] = (
    ParameterSpec(
        name="model_path",
        value_type=str,
        default="",
        launch_default="",
        description="Path to the YOLO26 model (.engine, .pt, or .onnx) inside models/",
    ),
    ParameterSpec(
        name="device",
        value_type=str,
        default="auto",
        launch_default="auto",
        description="Compute device ('auto', '0', 'cpu', etc.)",
    ),
    ParameterSpec(
        name="conf_threshold",
        value_type=float,
        default=0.50,
        launch_default="0.50",
        description="Minimum confidence score threshold for published Detections",
    ),
    ParameterSpec(
        name="iou_threshold",
        value_type=float,
        default=0.45,
        launch_default="0.45",
        description="IoU threshold passed to the detector backend",
    ),
    ParameterSpec(
        name="imgsz",
        value_type=int,
        default=640,
        launch_default="640",
        description="Square inference image size in pixels",
    ),
    ParameterSpec(
        name="max_fps",
        value_type=float,
        default=0.0,
        launch_default="0.0",
        description="Optional maximum inference rate in Hz (0.0 means uncapped)",
    ),
    ParameterSpec(
        name="publish_annotated_image",
        value_type=bool,
        default=True,
        launch_default="true",
        description="Whether to publish /perception/annotated_image for RViz2",
    ),
    ParameterSpec(
        name="item_class_names",
        value_type=str,
        default="",
        launch_default="",
        description="Optional JSON dict or CSV override for Item Class names",
    ),
)

PARAMETER_SPECS_BY_NAME: Dict[str, ParameterSpec] = {
    spec.name: spec for spec in PARAMETER_SPECS
}


def parse_item_class_override(raw: str) -> Dict[int, str]:
    """Parse optional Item Class name overrides from JSON dict or CSV text."""
    text = str(raw).strip()
    if not text:
        return {}
    if text.startswith("{"):
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError("item_class_names JSON override must be an object")
        return {int(k): str(v).strip() for k, v in parsed.items()}
    if text.startswith("["):
        raise ValueError(
            "item_class_names override must be a JSON object or comma-separated string"
        )

    parts = [part.strip() for part in text.split(",") if part.strip()]
    return {idx: name for idx, name in enumerate(parts)}


@dataclass(frozen=True)
class DetectorConfig:
    """Validated runtime configuration snapshot for YoloDetectorNode."""

    model_path: str
    device: str
    conf_threshold: float
    iou_threshold: float
    imgsz: int
    max_fps: float
    publish_annotated_image: bool
    item_class_override_map: Dict[int, str]

    def __post_init__(self) -> None:
        """Validate parameter bounds on construction."""
        if not 0.0 <= self.conf_threshold <= 1.0:
            raise ValueError("conf_threshold must be between 0.0 and 1.0")
        if not 0.0 <= self.iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be between 0.0 and 1.0")
        if self.imgsz <= 0:
            raise ValueError("imgsz must be greater than 0")
        if self.max_fps < 0.0:
            raise ValueError("max_fps must be >= 0.0")

    @classmethod
    def from_values(cls, values: Mapping[str, Any]) -> "DetectorConfig":
        """Build a validated DetectorConfig from a mapping of parameter values."""
        resolved = {
            spec.name: spec.value_type(values.get(spec.name, spec.default))
            for spec in PARAMETER_SPECS
        }
        return cls(
            model_path=resolved["model_path"],
            device=resolved["device"],
            conf_threshold=resolved["conf_threshold"],
            iou_threshold=resolved["iou_threshold"],
            imgsz=resolved["imgsz"],
            max_fps=resolved["max_fps"],
            publish_annotated_image=resolved["publish_annotated_image"],
            item_class_override_map=parse_item_class_override(
                resolved["item_class_names"]
            ),
        )

    def with_updates(self, updates: Mapping[str, Any]) -> "DetectorConfig":
        """Return a new validated DetectorConfig with runtime parameter updates."""
        if "model_path" in updates and str(updates["model_path"]) != self.model_path:
            raise ValueError(
                "model_path cannot be changed at runtime; restart node to swap models"
            )

        kwargs: Dict[str, Any] = {}
        for name in (
            "device",
            "conf_threshold",
            "iou_threshold",
            "imgsz",
            "max_fps",
            "publish_annotated_image",
        ):
            if name in updates:
                kwargs[name] = PARAMETER_SPECS_BY_NAME[name].value_type(updates[name])

        if "item_class_names" in updates:
            kwargs["item_class_override_map"] = parse_item_class_override(
                str(updates["item_class_names"])
            )

        return replace(self, **kwargs)

    def inference_options(self) -> InferenceOptions:
        """Build InferenceOptions for the detector backend."""
        return InferenceOptions(
            conf_threshold=self.conf_threshold,
            iou_threshold=self.iou_threshold,
            imgsz=self.imgsz,
            device=self.device,
        )

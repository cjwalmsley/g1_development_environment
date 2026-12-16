"""Image conversion and annotation helpers for g1_perception_nodes."""

from typing import Sequence

import cv2
import numpy as np
from sensor_msgs.msg import Image

from g1_perception_nodes.detector_backend import ItemDetection

_CLASS_PALETTE_BGR = (
    (0, 215, 255),
    (255, 140, 0),
    (0, 255, 180),
    (200, 80, 255),
)


def ros_image_to_bgr(msg: Image) -> np.ndarray:
    """Decode a ROS 2 sensor_msgs/Image into an (H, W, 3) uint8 BGR array."""
    height = int(msg.height)
    width = int(msg.width)
    encoding = str(msg.encoding).lower()

    if encoding in ("rgb8", "bgr8"):
        channels = 3
    elif encoding in ("rgba8", "bgra8"):
        channels = 4
    else:
        raise ValueError(f"Unsupported color image encoding: '{msg.encoding}'")

    step = int(msg.step) if msg.step else width * channels
    raw = np.frombuffer(msg.data, dtype=np.uint8)
    rows = raw.reshape((height, step))
    img = rows[:, : width * channels].reshape((height, width, channels))

    if encoding in ("rgb8", "rgba8"):
        bgr = img[:, :, [2, 1, 0]]
    else:
        bgr = img[:, :, :3]
    return np.ascontiguousarray(bgr, dtype=np.uint8)


def bgr_to_ros_image(image_bgr: np.ndarray, header) -> Image:
    """Encode an (H, W, 3) uint8 BGR array into a ROS 2 sensor_msgs/Image."""
    contiguous = np.ascontiguousarray(image_bgr, dtype=np.uint8)
    height, width = contiguous.shape[:2]
    msg = Image()
    msg.header = header
    msg.height = height
    msg.width = width
    msg.encoding = "bgr8"
    msg.is_bigendian = 0
    msg.step = width * 3
    msg.data = contiguous.tobytes()
    return msg


def draw_detections(
    image_bgr: np.ndarray, detections: Sequence[ItemDetection]
) -> np.ndarray:
    """Draw 2D bounding boxes and Item Class annotations onto a copy of image_bgr."""
    annotated = image_bgr.copy()
    height, width = annotated.shape[:2]
    for det in detections:
        x1 = max(0, min(width - 1, int(round(det.x1))))
        y1 = max(0, min(height - 1, int(round(det.y1))))
        x2 = max(0, min(width - 1, int(round(det.x2))))
        y2 = max(0, min(height - 1, int(round(det.y2))))
        color = _CLASS_PALETTE_BGR[det.class_id % len(_CLASS_PALETTE_BGR)]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        caption = f"{det.item_class} {det.score:.2f}"
        text_y = max(16, y1 - 6)
        cv2.putText(
            annotated,
            caption,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
    return annotated

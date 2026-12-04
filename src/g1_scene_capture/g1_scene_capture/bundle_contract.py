"""Shared bundle constants and path helpers for g1_scene_capture."""

from datetime import datetime
import os
from typing import Optional

RAW_CAPTURE_SCHEMA_VERSION = 1
MOVEIT_SCENE_SCHEMA_VERSION = 1

DEFAULT_SCENES_ROOT = "/workspace/captures"
WORLD_FRAME = "world"
TARGET_ROOT_FRAME = "pelvis"
DEFAULT_LIDAR_FRAME = "mid360_link"
LIVOX_DRIVER_IMU_FRAME = "livox_frame"
DEFAULT_COLOR_OPTICAL_FRAME = "d435_color_optical_frame"
DEFAULT_DEPTH_OPTICAL_FRAME = "d435_depth_optical_frame"

VALID_CAPTURE_MODES = ("static", "item")

TOPIC_LIDAR = "/livox/lidar"
TOPIC_IMU = "/livox/imu"
TOPIC_JOINT_STATES = "/joint_states"
TOPIC_TF = "/tf"
TOPIC_TF_STATIC = "/tf_static"
TOPIC_PLANNING_SCENE = "/planning_scene"
TOPIC_COLOR_IMAGE = "/camera/d435/color/image_raw"
TOPIC_COLOR_INFO = "/camera/d435/color/camera_info"
TOPIC_ALIGNED_DEPTH_IMAGE = "/camera/d435/aligned_depth_to_color/image_raw"
TOPIC_ALIGNED_DEPTH_INFO = "/camera/d435/aligned_depth_to_color/camera_info"
TOPIC_RAW_DEPTH_IMAGE = "/camera/d435/depth/image_rect_raw"
TOPIC_RAW_DEPTH_INFO = "/camera/d435/depth/camera_info"

CAPTURE_TOPICS = (
    TOPIC_LIDAR,
    TOPIC_IMU,
    TOPIC_COLOR_IMAGE,
    TOPIC_COLOR_INFO,
    TOPIC_ALIGNED_DEPTH_IMAGE,
    TOPIC_ALIGNED_DEPTH_INFO,
    TOPIC_RAW_DEPTH_IMAGE,
    TOPIC_RAW_DEPTH_INFO,
    TOPIC_JOINT_STATES,
    TOPIC_TF,
    TOPIC_TF_STATIC,
)

KEY_KINEMATIC_FRAMES = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_ankle_pitch_link",
    "right_ankle_pitch_link",
    "torso_link",
    "d435_link",
    "d435_color_optical_frame",
    "d435_depth_optical_frame",
    "mid360_link",
)


def resolve_bag_output_path(
    output_root: str,
    scene_name: str,
    mode: str,
    item_name: str,
    bag_path: str,
    timestamp: Optional[str] = None,
) -> str:
    """Validate capture mode and resolve the ROS 2 bag output directory path."""
    if mode not in VALID_CAPTURE_MODES:
        raise ValueError(
            f"Invalid capture mode '{mode}'; expected one of {VALID_CAPTURE_MODES}"
        )
    if bag_path:
        return bag_path

    stamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    if mode == "static":
        bag_name = f"static_{stamp}"
    else:
        bag_name = f"item_{item_name}_{stamp}"
    return os.path.join(output_root, scene_name, "bags", bag_name)

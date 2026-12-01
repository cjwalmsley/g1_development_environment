"""Extract a ROS 2 bag into a self-contained, ROS-free raw_capture bundle."""

import argparse
from bisect import bisect_left
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from rclpy.duration import Duration
from rclpy.serialization import deserialize_message
from rclpy.time import Time
import rosbag2_py
from rosidl_runtime_py.utilities import get_message
from sensor_msgs_py import point_cloud2 as pc2
import tf2_ros
import yaml

from g1_scene_capture.bundle_contract import (
    DEFAULT_COLOR_OPTICAL_FRAME,
    DEFAULT_DEPTH_OPTICAL_FRAME,
    DEFAULT_LIDAR_FRAME,
    KEY_KINEMATIC_FRAMES,
    RAW_CAPTURE_SCHEMA_VERSION,
    TARGET_ROOT_FRAME,
    VALID_CAPTURE_MODES,
)
from g1_scene_capture.tf_math import (
    decode_color_image,
    decode_depth_image,
    project_depth_to_color_frame,
    rotate_vectors,
    transform_points,
    transform_stamped_to_matrix,
)

TOPIC_LIDAR = "/livox/lidar"
TOPIC_IMU = "/livox/imu"
TOPIC_JOINT_STATES = "/joint_states"
TOPIC_TF = "/tf"
TOPIC_TF_STATIC = "/tf_static"
TOPIC_COLOR_IMAGE = "/camera/d435/color/image_raw"
TOPIC_COLOR_INFO = "/camera/d435/color/camera_info"
TOPIC_ALIGNED_DEPTH_IMAGE = "/camera/d435/aligned_depth_to_color/image_raw"
TOPIC_ALIGNED_DEPTH_INFO = "/camera/d435/aligned_depth_to_color/camera_info"
TOPIC_RAW_DEPTH_IMAGE = "/camera/d435/depth/image_rect_raw"
TOPIC_RAW_DEPTH_INFO = "/camera/d435/depth/camera_info"


def _stamp_to_ns(stamp) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def _camera_info_to_dict(msg) -> Dict[str, object]:
    k_vals = [float(x) for x in msg.k]
    d_vals = [float(x) for x in msg.d]
    return {
        "width": int(msg.width),
        "height": int(msg.height),
        "fx": k_vals[0],
        "fy": k_vals[4],
        "cx": k_vals[2],
        "cy": k_vals[5],
        "K": k_vals,
        "D": d_vals,
        "distortion_model": str(msg.distortion_model),
        "frame_id": str(msg.header.frame_id),
    }


def _open_bag_reader(bag_path: Path) -> Tuple[rosbag2_py.SequentialReader, Dict[str, type]]:
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag_path), storage_id=""),
        rosbag2_py.ConverterOptions(
            input_serialization_format="cdr",
            output_serialization_format="cdr",
        ),
    )
    topic_types = {
        meta.name: get_message(meta.type)
        for meta in reader.get_all_topics_and_types()
    }
    return reader, topic_types


def _lookup_transform_matrix(
    tf_buffer: tf2_ros.Buffer,
    target_frame: str,
    source_frame: str,
    stamp_ns: int,
    tf_min_ns: Optional[int],
    tf_max_ns: Optional[int],
    diagnostics: Dict[str, object],
) -> Optional[np.ndarray]:
    if source_frame == target_frame:
        return np.eye(4, dtype=np.float64)

    try:
        tf_stamped = tf_buffer.lookup_transform(
            target_frame,
            source_frame,
            Time(nanoseconds=int(stamp_ns)),
        )
        return transform_stamped_to_matrix(tf_stamped)
    except tf2_ros.ExtrapolationException:
        if tf_min_ns is not None and tf_max_ns is not None:
            clamped_ns = min(max(int(stamp_ns), tf_min_ns), tf_max_ns)
            lookup_time = Time(nanoseconds=clamped_ns)
        else:
            lookup_time = Time(nanoseconds=0)
        try:
            tf_stamped = tf_buffer.lookup_transform(
                target_frame, source_frame, lookup_time
            )
            diagnostics["tf_clamped_count"] = int(diagnostics["tf_clamped_count"]) + 1
            return transform_stamped_to_matrix(tf_stamped)
        except tf2_ros.TransformException:
            pass
    except tf2_ros.TransformException:
        pass

    skipped = diagnostics["skipped_tf_frames"]
    if source_frame not in skipped:
        skipped.append(source_frame)
    return None


def _extract_pointcloud_xyz_intensity(msg) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    xyz = pc2.read_points_numpy(msg, field_names=["x", "y", "z"], skip_nans=False)
    xyz = np.asarray(xyz, dtype=np.float32).reshape((-1, 3))
    finite_mask = np.all(np.isfinite(xyz), axis=1)
    xyz = xyz[finite_mask]

    field_names = {f.name for f in msg.fields}
    intensity = None
    if "intensity" in field_names:
        raw_intensity = pc2.read_points_numpy(
            msg, field_names=["intensity"], skip_nans=False
        )
        raw_intensity = np.asarray(raw_intensity, dtype=np.float32).reshape(-1)
        intensity = raw_intensity[finite_mask]
    return xyz, intensity


def _find_nearest_color_frame(
    depth_stamp_ns: int,
    color_stamps_ns: List[int],
    color_frames: List[Tuple[int, object]],
    max_delta_ns: int,
) -> Optional[Tuple[int, object]]:
    if not color_stamps_ns:
        return None
    idx = bisect_left(color_stamps_ns, depth_stamp_ns)
    candidates = []
    if idx < len(color_stamps_ns):
        candidates.append(idx)
    if idx > 0:
        candidates.append(idx - 1)
    best_idx = min(candidates, key=lambda i: abs(color_stamps_ns[i] - depth_stamp_ns))
    if abs(color_stamps_ns[best_idx] - depth_stamp_ns) > max_delta_ns:
        return None
    return color_frames[best_idx]


def extract_capture_bundle(
    bag_path: str,
    output_dir: str,
    mode: str = "static",
    scene_name: Optional[str] = None,
    item_name: Optional[str] = None,
    lidar_frame_override: Optional[str] = None,
    max_sync_delta_sec: float = 0.05,
    rgbd_stride: int = 1,
) -> Path:
    """Extract a recorded ROS 2 bag into a ROS-free raw_capture bundle."""
    if mode not in VALID_CAPTURE_MODES:
        raise ValueError(
            f"Invalid capture mode '{mode}'; expected one of {VALID_CAPTURE_MODES}"
        )
    if rgbd_stride < 1:
        raise ValueError(f"rgbd_stride must be >= 1, got {rgbd_stride}")

    bag_dir = Path(bag_path)
    out_dir = Path(output_dir)
    if not bag_dir.exists():
        raise FileNotFoundError(f"Bag path does not exist: {bag_dir}")

    # Pass 1: build TF2 buffer, count depth messages, and capture CameraInfo
    reader1, topic_types = _open_bag_reader(bag_dir)
    tf_buffer = tf2_ros.Buffer(cache_time=Duration(seconds=86400))
    tf_min_ns: Optional[int] = None
    tf_max_ns: Optional[int] = None
    bag_min_ns: Optional[int] = None
    bag_max_ns: Optional[int] = None

    aligned_depth_count = 0
    raw_depth_count = 0
    color_info_msg = None
    depth_info_msg = None

    while reader1.has_next():
        topic, raw_data, bag_t_ns = reader1.read_next()
        bag_min_ns = bag_t_ns if bag_min_ns is None else min(bag_min_ns, bag_t_ns)
        bag_max_ns = bag_t_ns if bag_max_ns is None else max(bag_max_ns, bag_t_ns)

        msg_cls = topic_types.get(topic)
        if msg_cls is None:
            continue

        if topic in (TOPIC_TF_STATIC, TOPIC_TF):
            tf_msg = deserialize_message(raw_data, msg_cls)
            for transform in tf_msg.transforms:
                if topic == TOPIC_TF_STATIC:
                    tf_buffer.set_transform_static(transform, "bag_extractor")
                else:
                    tf_buffer.set_transform(transform, "bag_extractor")
                    t_ns = _stamp_to_ns(transform.header.stamp)
                    tf_min_ns = t_ns if tf_min_ns is None else min(tf_min_ns, t_ns)
                    tf_max_ns = t_ns if tf_max_ns is None else max(tf_max_ns, t_ns)
        elif topic == TOPIC_ALIGNED_DEPTH_IMAGE:
            aligned_depth_count += 1
        elif topic == TOPIC_RAW_DEPTH_IMAGE:
            raw_depth_count += 1
        elif topic == TOPIC_COLOR_INFO:
            color_info_msg = deserialize_message(raw_data, msg_cls)
        elif topic == TOPIC_RAW_DEPTH_INFO:
            depth_info_msg = deserialize_message(raw_data, msg_cls)
    del reader1

    if aligned_depth_count > 0:
        depth_source = "aligned"
        active_depth_topic = TOPIC_ALIGNED_DEPTH_IMAGE
    elif raw_depth_count > 0:
        depth_source = "raw_projected"
        active_depth_topic = TOPIC_RAW_DEPTH_IMAGE
    else:
        depth_source = "none"
        active_depth_topic = None

    diagnostics: Dict[str, object] = {
        "tf_clamped_count": 0,
        "skipped_tf_frames": [],
    }

    camera_intrinsics: Dict[str, Dict[str, object]] = {}
    if color_info_msg is not None:
        camera_intrinsics["color"] = _camera_info_to_dict(color_info_msg)
    if depth_info_msg is not None:
        camera_intrinsics["depth"] = _camera_info_to_dict(depth_info_msg)

    t_color_depth: Optional[np.ndarray] = None
    if depth_source == "raw_projected":
        if "color" not in camera_intrinsics or "depth" not in camera_intrinsics:
            raise RuntimeError(
                "Raw depth projection requires both color and depth CameraInfo messages"
            )
        color_opt_frame = (
            str(camera_intrinsics["color"]["frame_id"]) or DEFAULT_COLOR_OPTICAL_FRAME
        )
        depth_opt_frame = (
            str(camera_intrinsics["depth"]["frame_id"]) or DEFAULT_DEPTH_OPTICAL_FRAME
        )
        t_color_depth = _lookup_transform_matrix(
            tf_buffer,
            color_opt_frame,
            depth_opt_frame,
            0,
            tf_min_ns,
            tf_max_ns,
            diagnostics,
        )
        if t_color_depth is None:
            raise RuntimeError(
                f"Missing TF transform from '{depth_opt_frame}' to "
                f"'{color_opt_frame}' required for raw depth projection"
            )

    # Pass 2: extract sensor data resolved into pelvis
    lidar_dir = out_dir / "lidar"
    rgbd_dir = out_dir / "rgbd"
    imu_dir = out_dir / "imu"
    lidar_dir.mkdir(parents=True, exist_ok=True)
    rgbd_dir.mkdir(parents=True, exist_ok=True)
    imu_dir.mkdir(parents=True, exist_ok=True)

    reader2, topic_types = _open_bag_reader(bag_dir)

    lidar_points_chunks: List[np.ndarray] = []
    lidar_intensity_chunks: List[np.ndarray] = []
    lidar_frame_count = 0

    imu_stamps: List[int] = []
    imu_accel_sensor: List[np.ndarray] = []
    imu_accel_pelvis: List[np.ndarray] = []
    imu_gyro_sensor: List[np.ndarray] = []

    joint_order: List[str] = []
    joint_samples: Dict[str, List[float]] = {}
    joint_sample_count = 0

    color_frames: List[Tuple[int, object]] = []
    depth_frames: List[Tuple[int, object]] = []

    while reader2.has_next():
        topic, raw_data, bag_t_ns = reader2.read_next()
        msg_cls = topic_types.get(topic)
        if msg_cls is None:
            continue

        if topic == TOPIC_LIDAR:
            msg = deserialize_message(raw_data, msg_cls)
            stamp_ns = _stamp_to_ns(msg.header.stamp) or bag_t_ns
            src_frame = lidar_frame_override or msg.header.frame_id or DEFAULT_LIDAR_FRAME
            t_pelvis_lidar = _lookup_transform_matrix(
                tf_buffer,
                TARGET_ROOT_FRAME,
                src_frame,
                stamp_ns,
                tf_min_ns,
                tf_max_ns,
                diagnostics,
            )
            if t_pelvis_lidar is None:
                continue
            xyz_sensor, intensity = _extract_pointcloud_xyz_intensity(msg)
            pts_pelvis = transform_points(xyz_sensor, t_pelvis_lidar)

            save_kwargs = {
                "points_pelvis": pts_pelvis,
                "T_pelvis_lidar": t_pelvis_lidar,
                "stamp_ns": np.int64(stamp_ns),
            }
            if intensity is not None:
                save_kwargs["intensity"] = intensity.astype(np.float32)
                lidar_intensity_chunks.append(intensity.astype(np.float32))
            np.savez(lidar_dir / f"frame_{lidar_frame_count:04d}.npz", **save_kwargs)
            lidar_points_chunks.append(pts_pelvis)
            lidar_frame_count += 1

        elif topic == TOPIC_IMU:
            msg = deserialize_message(raw_data, msg_cls)
            stamp_ns = _stamp_to_ns(msg.header.stamp) or bag_t_ns
            src_frame = (
                msg.header.frame_id or lidar_frame_override or DEFAULT_LIDAR_FRAME
            )
            t_pelvis_imu = _lookup_transform_matrix(
                tf_buffer,
                TARGET_ROOT_FRAME,
                src_frame,
                stamp_ns,
                tf_min_ns,
                tf_max_ns,
                diagnostics,
            )
            if t_pelvis_imu is None:
                continue
            acc_s = np.array(
                [
                    msg.linear_acceleration.x,
                    msg.linear_acceleration.y,
                    msg.linear_acceleration.z,
                ],
                dtype=np.float64,
            )
            gyro_s = np.array(
                [
                    msg.angular_velocity.x,
                    msg.angular_velocity.y,
                    msg.angular_velocity.z,
                ],
                dtype=np.float64,
            )
            acc_p = rotate_vectors(acc_s.reshape((1, 3)), t_pelvis_imu)[0]
            imu_stamps.append(stamp_ns)
            imu_accel_sensor.append(acc_s)
            imu_accel_pelvis.append(acc_p)
            imu_gyro_sensor.append(gyro_s)

        elif topic == TOPIC_JOINT_STATES:
            msg = deserialize_message(raw_data, msg_cls)
            joint_sample_count += 1
            for name, pos in zip(msg.name, msg.position):
                if name not in joint_samples:
                    joint_order.append(name)
                    joint_samples[name] = []
                joint_samples[name].append(float(pos))

        elif topic == TOPIC_COLOR_IMAGE:
            msg = deserialize_message(raw_data, msg_cls)
            stamp_ns = _stamp_to_ns(msg.header.stamp) or bag_t_ns
            color_frames.append((stamp_ns, msg))

        elif active_depth_topic is not None and topic == active_depth_topic:
            msg = deserialize_message(raw_data, msg_cls)
            stamp_ns = _stamp_to_ns(msg.header.stamp) or bag_t_ns
            depth_frames.append((stamp_ns, msg))
    del reader2

    # Save accumulated LiDAR arrays
    if lidar_points_chunks:
        all_points = np.concatenate(lidar_points_chunks, axis=0)
    else:
        all_points = np.empty((0, 3), dtype=np.float32)
    np.save(lidar_dir / "points_pelvis.npy", all_points)
    has_intensities = bool(lidar_intensity_chunks)
    if has_intensities:
        np.save(
            lidar_dir / "intensities.npy",
            np.concatenate(lidar_intensity_chunks, axis=0),
        )

    # Save IMU samples & summary
    if imu_stamps:
        acc_pelvis_arr = np.stack(imu_accel_pelvis, axis=0)
        mean_acc_pelvis = np.mean(acc_pelvis_arr, axis=0)
        norm = float(np.linalg.norm(mean_acc_pelvis))
        gravity_dir = (
            (-mean_acc_pelvis / norm).tolist() if norm > 1e-9 else [0.0, 0.0, -1.0]
        )
        np.savez(
            imu_dir / "samples.npz",
            timestamps_ns=np.asarray(imu_stamps, dtype=np.int64),
            linear_acceleration_sensor=np.stack(imu_accel_sensor, axis=0),
            linear_acceleration_pelvis=acc_pelvis_arr,
            angular_velocity_sensor=np.stack(imu_gyro_sensor, axis=0),
        )
        imu_summary = {
            "sample_count": len(imu_stamps),
            "mean_linear_accel_pelvis": [float(v) for v in mean_acc_pelvis],
            "gravity_direction_pelvis": [float(v) for v in gravity_dir],
        }
    else:
        np.savez(
            imu_dir / "samples.npz",
            timestamps_ns=np.empty((0,), dtype=np.int64),
            linear_acceleration_sensor=np.empty((0, 3), dtype=np.float64),
            linear_acceleration_pelvis=np.empty((0, 3), dtype=np.float64),
            angular_velocity_sensor=np.empty((0, 3), dtype=np.float64),
        )
        imu_summary = {
            "sample_count": 0,
            "mean_linear_accel_pelvis": None,
            "gravity_direction_pelvis": None,
        }

    # Pair and save RGB-D frames
    color_frames.sort(key=lambda item: item[0])
    depth_frames.sort(key=lambda item: item[0])
    color_stamps_ns = [item[0] for item in color_frames]
    max_delta_ns = int(max_sync_delta_sec * 1_000_000_000)

    rgbd_frame_count = 0
    for depth_stamp_ns, depth_msg in depth_frames[::rgbd_stride]:
        paired = _find_nearest_color_frame(
            depth_stamp_ns, color_stamps_ns, color_frames, max_delta_ns
        )
        if paired is None:
            continue
        color_stamp_ns, color_msg = paired
        color_frame_id = (
            color_msg.header.frame_id
            or (color_info_msg.header.frame_id if color_info_msg else "")
            or DEFAULT_COLOR_OPTICAL_FRAME
        )
        t_pelvis_camera = _lookup_transform_matrix(
            tf_buffer,
            TARGET_ROOT_FRAME,
            color_frame_id,
            depth_stamp_ns,
            tf_min_ns,
            tf_max_ns,
            diagnostics,
        )
        if t_pelvis_camera is None:
            continue

        rgb = decode_color_image(color_msg)
        depth_m = decode_depth_image(depth_msg)
        if depth_source == "raw_projected" and t_color_depth is not None:
            depth_m = project_depth_to_color_frame(
                depth_m,
                camera_intrinsics["depth"],
                camera_intrinsics["color"],
                t_color_depth,
            )
        np.savez(
            rgbd_dir / f"frame_{rgbd_frame_count:04d}.npz",
            rgb=rgb,
            depth_m=depth_m,
            T_pelvis_camera=t_pelvis_camera,
            color_stamp_ns=np.int64(color_stamp_ns),
            depth_stamp_ns=np.int64(depth_stamp_ns),
        )
        rgbd_frame_count += 1

    # Aggregate median joint positions
    median_positions = [float(np.median(joint_samples[name])) for name in joint_order]
    positions_by_name = dict(zip(joint_order, median_positions))

    # Capture key kinematic transforms at median bag timestamp
    if bag_min_ns is not None and bag_max_ns is not None:
        ref_stamp_ns = (bag_min_ns + bag_max_ns) // 2
    else:
        ref_stamp_ns = 0

    kinematic_transforms: Dict[str, List[List[float]]] = {}
    for frame in KEY_KINEMATIC_FRAMES:
        mat = _lookup_transform_matrix(
            tf_buffer,
            TARGET_ROOT_FRAME,
            frame,
            ref_stamp_ns,
            tf_min_ns,
            tf_max_ns,
            diagnostics,
        )
        if mat is not None:
            kinematic_transforms[frame] = mat.tolist()

    rgbd_summary: Dict[str, object] = {
        "frame_count": rgbd_frame_count,
        "aligned_depth_msg_count": aligned_depth_count,
        "raw_depth_msg_count": raw_depth_count,
    }
    if t_color_depth is not None:
        rgbd_summary["T_color_optical_depth_optical"] = t_color_depth.tolist()

    metadata = {
        "schema_version": RAW_CAPTURE_SCHEMA_VERSION,
        "mode": mode,
        "scene_name": scene_name,
        "item_name": item_name if mode == "item" else None,
        "root_frame": TARGET_ROOT_FRAME,
        "depth_source": depth_source,
        "camera_intrinsics": camera_intrinsics,
        "kinematic_transforms": kinematic_transforms,
        "joint_states": {
            "sample_count": joint_sample_count,
            "names": joint_order,
            "median_positions": median_positions,
            "positions_by_name": positions_by_name,
        },
        "imu_summary": imu_summary,
        "lidar_summary": {
            "frame_count": lidar_frame_count,
            "point_count": int(len(all_points)),
            "has_intensity": has_intensities,
        },
        "rgbd_summary": rgbd_summary,
        "tf_diagnostics": diagnostics,
    }

    with open(out_dir / "metadata.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(metadata, handle, sort_keys=False)

    return out_dir


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract a ROS 2 capture bag into a ROS-free raw_capture bundle."
    )
    parser.add_argument("--bag", required=True, help="Path to the ROS 2 bag directory")
    parser.add_argument(
        "--output", required=True, help="Destination raw_capture bundle directory"
    )
    parser.add_argument(
        "--mode",
        choices=VALID_CAPTURE_MODES,
        default="static",
        help="Capture mode metadata label",
    )
    parser.add_argument("--scene-name", default=None, help="Optional scene name label")
    parser.add_argument("--item-name", default=None, help="Optional item name label")
    parser.add_argument(
        "--lidar-frame",
        default=None,
        help="Optional LiDAR frame_id override (defaults to message header / mid360_link)",
    )
    parser.add_argument(
        "--max-sync-delta-sec",
        type=float,
        default=0.05,
        help="Maximum allowed timestamp delta (seconds) when pairing depth and color",
    )
    parser.add_argument(
        "--rgbd-stride",
        type=int,
        default=1,
        help="Extract every Nth depth frame (default: 1)",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for extract_capture."""
    args = _build_parser().parse_args(argv)
    extract_capture_bundle(
        bag_path=args.bag,
        output_dir=args.output,
        mode=args.mode,
        scene_name=args.scene_name,
        item_name=args.item_name,
        lidar_frame_override=args.lidar_frame,
        max_sync_delta_sec=args.max_sync_delta_sec,
        rgbd_stride=args.rgbd_stride,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

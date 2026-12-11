"""Extract a ROS 2 bag into a self-contained, ROS-free raw_capture bundle."""

import argparse
from bisect import bisect_left
from dataclasses import dataclass, field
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
    LIVOX_DRIVER_IMU_FRAME,
    RAW_CAPTURE_SCHEMA_VERSION,
    TARGET_ROOT_FRAME,
    TOPIC_ALIGNED_DEPTH_IMAGE,
    TOPIC_ALIGNED_DEPTH_INFO,
    TOPIC_COLOR_IMAGE,
    TOPIC_COLOR_INFO,
    TOPIC_IMU,
    TOPIC_JOINT_STATES,
    TOPIC_LIDAR,
    TOPIC_RAW_DEPTH_IMAGE,
    TOPIC_RAW_DEPTH_INFO,
    TOPIC_TF,
    TOPIC_TF_STATIC,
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


@dataclass
class TfResolver:
    """Resolve TF2 transforms from a populated buffer with clamping fallback."""

    tf_buffer: tf2_ros.Buffer
    tf_min_ns: Optional[int] = None
    tf_max_ns: Optional[int] = None
    clamped_count: int = 0
    skipped_frames: List[str] = field(default_factory=list)

    def lookup(
        self,
        target_frame: str,
        source_frame: str,
        stamp_ns: int,
        *,
        record_skip: bool = True,
    ) -> Optional[np.ndarray]:
        """Look up target<-source transform, clamping or falling back on edge cases."""
        if source_frame == target_frame:
            return np.eye(4, dtype=np.float64)

        try:
            tf_stamped = self.tf_buffer.lookup_transform(
                target_frame, source_frame, Time(nanoseconds=int(stamp_ns))
            )
            return transform_stamped_to_matrix(tf_stamped)
        except tf2_ros.ExtrapolationException:
            fallback_times: List[Time] = []
            if self.tf_min_ns is not None and self.tf_max_ns is not None:
                clamped_ns = min(max(int(stamp_ns), self.tf_min_ns), self.tf_max_ns)
                fallback_times.append(Time(nanoseconds=clamped_ns))
            fallback_times.append(Time(nanoseconds=0))

            for lookup_time in fallback_times:
                try:
                    tf_stamped = self.tf_buffer.lookup_transform(
                        target_frame, source_frame, lookup_time
                    )
                    self.clamped_count += 1
                    return transform_stamped_to_matrix(tf_stamped)
                except tf2_ros.TransformException:
                    continue
        except tf2_ros.TransformException:
            pass

        if record_skip and source_frame not in self.skipped_frames:
            self.skipped_frames.append(source_frame)
        return None

    def to_diagnostics(self) -> Dict[str, object]:
        """Serialize TF lookup diagnostics for metadata.yaml."""
        return {
            "tf_clamped_count": self.clamped_count,
            "skipped_tf_frames": list(self.skipped_frames),
        }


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


def _open_bag_reader(
    bag_path: Path,
) -> Tuple[rosbag2_py.SequentialReader, Dict[str, type]]:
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


def _scan_bag_metadata(bag_dir: Path):
    """Populate TF2 buffer, count depth messages, and read CameraInfo from bag."""
    reader, topic_types = _open_bag_reader(bag_dir)
    tf_buffer = tf2_ros.Buffer(cache_time=Duration(seconds=86400))
    tf_min_ns: Optional[int] = None
    tf_max_ns: Optional[int] = None
    bag_min_ns: Optional[int] = None
    bag_max_ns: Optional[int] = None
    aligned_depth_count = 0
    raw_depth_count = 0
    color_info_msg = None
    aligned_depth_info_msg = None
    depth_info_msg = None

    while reader.has_next():
        topic, raw_data, bag_t_ns = reader.read_next()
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
        elif topic == TOPIC_ALIGNED_DEPTH_INFO:
            aligned_depth_info_msg = deserialize_message(raw_data, msg_cls)
        elif topic == TOPIC_RAW_DEPTH_INFO:
            depth_info_msg = deserialize_message(raw_data, msg_cls)
    del reader

    resolver = TfResolver(tf_buffer=tf_buffer, tf_min_ns=tf_min_ns, tf_max_ns=tf_max_ns)
    ref_stamp_ns = (
        (bag_min_ns + bag_max_ns) // 2
        if bag_min_ns is not None and bag_max_ns is not None
        else 0
    )
    return (
        resolver,
        ref_stamp_ns,
        aligned_depth_count,
        raw_depth_count,
        color_info_msg,
        aligned_depth_info_msg,
        depth_info_msg,
    )


def _select_depth_source(
    aligned_count: int,
    raw_count: int,
    camera_intrinsics: Dict[str, Dict[str, object]],
    resolver: TfResolver,
) -> Tuple[str, Optional[str], Optional[np.ndarray]]:
    if aligned_count > 0:
        if "color" not in camera_intrinsics:
            raise RuntimeError(
                "Aligned depth extraction requires color or "
                "aligned_depth_to_color CameraInfo messages"
            )
        return "aligned", TOPIC_ALIGNED_DEPTH_IMAGE, None
    if raw_count == 0:
        return "none", None, None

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
    t_color_depth = resolver.lookup(color_opt_frame, depth_opt_frame, 0)
    if t_color_depth is None:
        raise RuntimeError(
            f"Missing TF transform from '{depth_opt_frame}' to "
            f"'{color_opt_frame}' required for raw depth projection"
        )
    return "raw_projected", TOPIC_RAW_DEPTH_IMAGE, t_color_depth


def _extract_pointcloud_xyz_intensity(msg) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    field_names = {f.name for f in msg.fields}
    has_intensity = "intensity" in field_names
    requested_fields = (
        ["x", "y", "z", "intensity"] if has_intensity else ["x", "y", "z"]
    )

    structured = pc2.read_points(msg, field_names=requested_fields, skip_nans=False)
    if len(structured) == 0:
        empty_xyz = np.empty((0, 3), dtype=np.float32)
        empty_intensity = np.empty((0,), dtype=np.float32) if has_intensity else None
        return empty_xyz, empty_intensity

    xyz = np.column_stack(
        [
            np.asarray(structured["x"], dtype=np.float32),
            np.asarray(structured["y"], dtype=np.float32),
            np.asarray(structured["z"], dtype=np.float32),
        ]
    )
    finite_mask = np.all(np.isfinite(xyz), axis=1)
    xyz = xyz[finite_mask]

    intensity = None
    if has_intensity:
        raw_intensity = np.asarray(structured["intensity"], dtype=np.float32).reshape(
            -1
        )
        intensity = raw_intensity[finite_mask]
    return xyz, intensity


def _resolve_livox_imu_transform(
    resolver: TfResolver,
    msg_frame_id: str,
    lidar_frame_override: Optional[str],
    stamp_ns: int,
) -> Optional[np.ndarray]:
    if lidar_frame_override:
        return resolver.lookup(TARGET_ROOT_FRAME, lidar_frame_override, stamp_ns)

    src_frame = msg_frame_id or DEFAULT_LIDAR_FRAME
    if src_frame == LIVOX_DRIVER_IMU_FRAME:
        t_pelvis_imu = resolver.lookup(
            TARGET_ROOT_FRAME, src_frame, stamp_ns, record_skip=False
        )
        if t_pelvis_imu is not None:
            return t_pelvis_imu
        return resolver.lookup(TARGET_ROOT_FRAME, DEFAULT_LIDAR_FRAME, stamp_ns)

    return resolver.lookup(TARGET_ROOT_FRAME, src_frame, stamp_ns)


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


def _save_lidar_outputs(
    lidar_dir: Path,
    points_chunks: List[np.ndarray],
    intensity_chunks: List[np.ndarray],
    frame_count: int,
) -> Dict[str, object]:
    all_points = (
        np.concatenate(points_chunks, axis=0)
        if points_chunks
        else np.empty((0, 3), dtype=np.float32)
    )
    np.save(lidar_dir / "points_pelvis.npy", all_points)
    has_intensities = bool(intensity_chunks)
    if has_intensities:
        np.save(
            lidar_dir / "intensities.npy", np.concatenate(intensity_chunks, axis=0)
        )
    return {
        "frame_count": frame_count,
        "point_count": int(len(all_points)),
        "has_intensity": has_intensities,
    }


def _save_imu_outputs(
    imu_dir: Path,
    stamps: List[int],
    accel_sensor: List[np.ndarray],
    accel_pelvis: List[np.ndarray],
    gyro_sensor: List[np.ndarray],
) -> Dict[str, object]:
    if not stamps:
        np.savez(
            imu_dir / "samples.npz",
            timestamps_ns=np.empty((0,), dtype=np.int64),
            linear_acceleration_sensor=np.empty((0, 3), dtype=np.float64),
            linear_acceleration_pelvis=np.empty((0, 3), dtype=np.float64),
            angular_velocity_sensor=np.empty((0, 3), dtype=np.float64),
        )
        return {
            "sample_count": 0,
            "mean_linear_accel_pelvis": None,
            "gravity_direction_pelvis": None,
        }

    acc_pelvis_arr = np.stack(accel_pelvis, axis=0)
    mean_acc_pelvis = np.mean(acc_pelvis_arr, axis=0)
    norm = float(np.linalg.norm(mean_acc_pelvis))
    gravity_dir = (
        (-mean_acc_pelvis / norm).tolist() if norm > 1e-9 else [0.0, 0.0, -1.0]
    )
    np.savez(
        imu_dir / "samples.npz",
        timestamps_ns=np.asarray(stamps, dtype=np.int64),
        linear_acceleration_sensor=np.stack(accel_sensor, axis=0),
        linear_acceleration_pelvis=acc_pelvis_arr,
        angular_velocity_sensor=np.stack(gyro_sensor, axis=0),
    )
    return {
        "sample_count": len(stamps),
        "mean_linear_accel_pelvis": [float(v) for v in mean_acc_pelvis],
        "gravity_direction_pelvis": [float(v) for v in gravity_dir],
    }


def _save_rgbd_outputs(
    rgbd_dir: Path,
    color_frames: List[Tuple[int, object]],
    depth_frames: List[Tuple[int, object]],
    color_info_msg,
    depth_source: str,
    camera_intrinsics: Dict[str, Dict[str, object]],
    t_color_depth: Optional[np.ndarray],
    resolver: TfResolver,
    max_sync_delta_sec: float,
    rgbd_stride: int,
) -> int:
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
        t_pelvis_camera = resolver.lookup(
            TARGET_ROOT_FRAME, color_frame_id, depth_stamp_ns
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
    return rgbd_frame_count


def _clean_previous_bundle_outputs(
    out_dir: Path,
    lidar_dir: Path,
    rgbd_dir: Path,
    imu_dir: Path,
) -> None:
    """Remove stale bundle artifacts before writing a new extraction."""
    for directory in (lidar_dir, rgbd_dir):
        for stale_frame in directory.glob("frame_*.npz"):
            stale_frame.unlink(missing_ok=True)
    for stale_file in (
        lidar_dir / "points_pelvis.npy",
        lidar_dir / "intensities.npy",
        imu_dir / "samples.npz",
        out_dir / "metadata.yaml",
    ):
        stale_file.unlink(missing_ok=True)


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
    normalized_item_name = item_name.strip() if item_name is not None else ""
    if mode == "item" and not normalized_item_name:
        raise ValueError(
            "item_name must be a non-empty string when mode is 'item'"
        )
    if rgbd_stride < 1:
        raise ValueError(f"rgbd_stride must be >= 1, got {rgbd_stride}")

    bag_dir = Path(bag_path)
    out_dir = Path(output_dir)
    if not bag_dir.exists():
        raise FileNotFoundError(f"Bag path does not exist: {bag_dir}")

    (
        resolver,
        ref_stamp_ns,
        aligned_depth_count,
        raw_depth_count,
        color_info_msg,
        aligned_depth_info_msg,
        depth_info_msg,
    ) = _scan_bag_metadata(bag_dir)

    effective_color_info_msg = color_info_msg
    if effective_color_info_msg is None and aligned_depth_count > 0:
        effective_color_info_msg = aligned_depth_info_msg

    camera_intrinsics: Dict[str, Dict[str, object]] = {}
    if effective_color_info_msg is not None:
        camera_intrinsics["color"] = _camera_info_to_dict(effective_color_info_msg)
    if depth_info_msg is not None:
        camera_intrinsics["depth"] = _camera_info_to_dict(depth_info_msg)

    depth_source, active_depth_topic, t_color_depth = _select_depth_source(
        aligned_depth_count, raw_depth_count, camera_intrinsics, resolver
    )

    lidar_dir = out_dir / "lidar"
    rgbd_dir = out_dir / "rgbd"
    imu_dir = out_dir / "imu"
    lidar_dir.mkdir(parents=True, exist_ok=True)
    rgbd_dir.mkdir(parents=True, exist_ok=True)
    imu_dir.mkdir(parents=True, exist_ok=True)
    _clean_previous_bundle_outputs(out_dir, lidar_dir, rgbd_dir, imu_dir)

    reader, topic_types = _open_bag_reader(bag_dir)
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

    while reader.has_next():
        topic, raw_data, bag_t_ns = reader.read_next()
        msg_cls = topic_types.get(topic)
        if msg_cls is None:
            continue

        if topic == TOPIC_LIDAR:
            msg = deserialize_message(raw_data, msg_cls)
            stamp_ns = _stamp_to_ns(msg.header.stamp) or bag_t_ns
            src_frame = (
                lidar_frame_override or msg.header.frame_id or DEFAULT_LIDAR_FRAME
            )
            t_pelvis_lidar = resolver.lookup(TARGET_ROOT_FRAME, src_frame, stamp_ns)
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
            t_pelvis_imu = _resolve_livox_imu_transform(
                resolver, msg.header.frame_id, lidar_frame_override, stamp_ns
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
            imu_stamps.append(stamp_ns)
            imu_accel_sensor.append(acc_s)
            acc_pelvis = rotate_vectors(acc_s.reshape((1, 3)), t_pelvis_imu)[0]
            imu_accel_pelvis.append(acc_pelvis)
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
            color_frames.append((_stamp_to_ns(msg.header.stamp) or bag_t_ns, msg))

        elif active_depth_topic is not None and topic == active_depth_topic:
            msg = deserialize_message(raw_data, msg_cls)
            depth_frames.append((_stamp_to_ns(msg.header.stamp) or bag_t_ns, msg))
    del reader

    lidar_summary = _save_lidar_outputs(
        lidar_dir, lidar_points_chunks, lidar_intensity_chunks, lidar_frame_count
    )
    imu_summary = _save_imu_outputs(
        imu_dir, imu_stamps, imu_accel_sensor, imu_accel_pelvis, imu_gyro_sensor
    )
    rgbd_frame_count = _save_rgbd_outputs(
        rgbd_dir,
        color_frames,
        depth_frames,
        effective_color_info_msg,
        depth_source,
        camera_intrinsics,
        t_color_depth,
        resolver,
        max_sync_delta_sec,
        rgbd_stride,
    )

    median_positions = [float(np.median(joint_samples[name])) for name in joint_order]
    kinematic_transforms: Dict[str, List[List[float]]] = {}
    for frame in KEY_KINEMATIC_FRAMES:
        mat = resolver.lookup(TARGET_ROOT_FRAME, frame, ref_stamp_ns)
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
        "item_name": normalized_item_name if mode == "item" else None,
        "root_frame": TARGET_ROOT_FRAME,
        "depth_source": depth_source,
        "camera_intrinsics": camera_intrinsics,
        "kinematic_transforms": kinematic_transforms,
        "joint_states": {
            "sample_count": joint_sample_count,
            "names": joint_order,
            "median_positions": median_positions,
            "positions_by_name": dict(zip(joint_order, median_positions)),
        },
        "imu_summary": imu_summary,
        "lidar_summary": lidar_summary,
        "rgbd_summary": rgbd_summary,
        "tf_diagnostics": resolver.to_diagnostics(),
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
    parser.add_argument(
        "--item-name",
        default=None,
        help="Item name label (required when --mode is 'item')",
    )
    parser.add_argument(
        "--lidar-frame",
        default=None,
        help="Optional LiDAR frame_id override (defaults to message / mid360_link)",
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

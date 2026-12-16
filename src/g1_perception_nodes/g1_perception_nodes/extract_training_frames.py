"""Extract PNG training frames from .npz bundles, ROS 2 bags, or live topics."""

import argparse
from pathlib import Path
import re
import sys
import time
from typing import List, Optional, Sequence

import cv2
import numpy as np

DEFAULT_COLOR_TOPIC = "/camera/d435/color/image_raw"


def _sanitize_prefix(raw: str) -> str:
    """Normalize a filename prefix to safe alphanumeric/underscore/dash tokens."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", raw.strip()).strip("_")
    return cleaned or "capture"


def _default_prefix_for_path(input_path: Path) -> str:
    """Derive a descriptive default filename prefix from an input path."""
    if input_path.is_file():
        return _sanitize_prefix(input_path.stem)
    if input_path.name == "rgbd" and input_path.parent != input_path:
        return _sanitize_prefix(input_path.parent.name)
    return _sanitize_prefix(input_path.name)


def _resolve_npz_files(input_path: Path) -> List[Path]:
    """Resolve an input file, bundle directory, or rgbd directory into .npz files."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")
    if input_path.is_file():
        if input_path.suffix.lower() != ".npz":
            raise ValueError(f"Expected a .npz file, got: {input_path}")
        return [input_path]

    rgbd_subdir = input_path / "rgbd"
    search_dir = rgbd_subdir if rgbd_subdir.is_dir() else input_path
    files = sorted(search_dir.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No .npz files found under: {search_dir}")
    return files


def _validate_stride_and_max(stride: int, max_frames: int) -> None:
    """Validate common frame-sampling arguments."""
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if max_frames < 0:
        raise ValueError(f"max_frames must be >= 0, got {max_frames}")


def _write_bgr_png(path: Path, bgr: np.ndarray) -> None:
    """Write a uint8 BGR image to disk as PNG, raising on failure."""
    if not cv2.imwrite(str(path), bgr):
        raise RuntimeError(f"Failed to write PNG image: {path}")


def extract_frames_from_npz(
    input_path: Path,
    output_dir: Path,
    *,
    stride: int = 1,
    max_frames: int = 0,
    prefix: Optional[str] = None,
) -> List[Path]:
    """Extract RGB frames from .npz RGB-D capture files to PNG images."""
    _validate_stride_and_max(stride, max_frames)
    src_path = Path(input_path)
    npz_files = _resolve_npz_files(src_path)

    effective_prefix = (
        _sanitize_prefix(prefix)
        if prefix is not None and prefix.strip()
        else _default_prefix_for_path(src_path)
    )
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    written: List[Path] = []
    for idx, npz_file in enumerate(npz_files):
        if idx % stride != 0:
            continue
        if max_frames > 0 and len(written) >= max_frames:
            break

        with np.load(npz_file) as bundle:
            if "rgb" not in bundle.files:
                raise KeyError(f"NPZ archive is missing 'rgb' array: {npz_file}")
            rgb = bundle["rgb"]
            if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
                raise ValueError(
                    f"Expected (H, W, 3) uint8 'rgb' array in {npz_file}, "
                    f"got shape={rgb.shape} dtype={rgb.dtype}"
                )
            bgr = np.ascontiguousarray(rgb[:, :, ::-1])

        out_path = out_dir / f"{effective_prefix}_frame_{idx:04d}.png"
        _write_bgr_png(out_path, bgr)
        written.append(out_path)

    if not written:
        raise RuntimeError(f"No frames extracted from {src_path}")
    return written


def extract_frames_from_bag(
    bag_path: Path,
    output_dir: Path,
    *,
    topic: str = DEFAULT_COLOR_TOPIC,
    stride: int = 1,
    max_frames: int = 0,
    prefix: Optional[str] = None,
) -> List[Path]:
    """Extract color frames from a recorded ROS 2 bag into PNG images."""
    _validate_stride_and_max(stride, max_frames)
    src_bag = Path(bag_path)
    if not src_bag.exists():
        raise FileNotFoundError(f"Bag path does not exist: {src_bag}")

    from rclpy.serialization import deserialize_message  # noqa: PLC0415
    import rosbag2_py  # noqa: PLC0415
    from rosidl_runtime_py.utilities import get_message  # noqa: PLC0415

    from g1_perception_nodes.image_utils import ros_image_to_bgr  # noqa: PLC0415

    effective_prefix = (
        _sanitize_prefix(prefix)
        if prefix is not None and prefix.strip()
        else _sanitize_prefix(src_bag.name)
    )
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(src_bag), storage_id=""),
        rosbag2_py.ConverterOptions(
            input_serialization_format="cdr",
            output_serialization_format="cdr",
        ),
    )
    topic_types = {
        meta.name: get_message(meta.type) for meta in reader.get_all_topics_and_types()
    }
    if topic not in topic_types:
        del reader
        raise RuntimeError(f"Topic '{topic}' not found in bag: {src_bag}")

    msg_cls = topic_types[topic]
    written: List[Path] = []
    seen_idx = 0
    try:
        while reader.has_next():
            msg_topic, raw_data, _ = reader.read_next()
            if msg_topic != topic:
                continue
            if seen_idx % stride == 0:
                msg = deserialize_message(raw_data, msg_cls)
                bgr = ros_image_to_bgr(msg)
                out_path = out_dir / f"{effective_prefix}_frame_{seen_idx:04d}.png"
                _write_bgr_png(out_path, bgr)
                written.append(out_path)
                if max_frames > 0 and len(written) >= max_frames:
                    break
            seen_idx += 1
    finally:
        del reader

    if not written:
        raise RuntimeError(f"No frames extracted from topic '{topic}' in {src_bag}")
    return written


def extract_frames_from_live(
    output_dir: Path,
    *,
    topic: str = DEFAULT_COLOR_TOPIC,
    stride: int = 1,
    count: int = 20,
    timeout_sec: float = 30.0,
    prefix: Optional[str] = None,
) -> List[Path]:
    """Capture a burst of color frames from a live ROS 2 topic into PNG images."""
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if count < 1:
        raise ValueError(f"count must be >= 1, got {count}")
    if timeout_sec <= 0.0:
        raise ValueError(f"timeout_sec must be > 0.0, got {timeout_sec}")

    import rclpy  # noqa: PLC0415
    from rclpy.executors import SingleThreadedExecutor  # noqa: PLC0415
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy  # noqa: PLC0415
    from sensor_msgs.msg import Image  # noqa: PLC0415

    from g1_perception_nodes.image_utils import ros_image_to_bgr  # noqa: PLC0415

    effective_prefix = (
        _sanitize_prefix(prefix)
        if prefix is not None and prefix.strip()
        else "live_capture"
    )
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    owns_rclpy = not rclpy.ok()
    if owns_rclpy:
        rclpy.init()

    node = rclpy.create_node("extract_training_frames_live")
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    written: List[Path] = []
    seen_count = 0

    def _on_image(msg: Image) -> None:
        nonlocal seen_count
        if len(written) >= count:
            return
        current_idx = seen_count
        seen_count += 1
        if current_idx % stride != 0:
            return
        bgr = ros_image_to_bgr(msg)
        out_path = out_dir / f"{effective_prefix}_frame_{len(written):04d}.png"
        _write_bgr_png(out_path, bgr)
        written.append(out_path)

    qos = QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        history=HistoryPolicy.KEEP_LAST,
        depth=10,
    )
    node.create_subscription(Image, topic, _on_image, qos)

    try:
        deadline = time.monotonic() + timeout_sec
        while len(written) < count and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.05)
    finally:
        executor.remove_node(node)
        executor.shutdown()
        node.destroy_node()
        if owns_rclpy and rclpy.ok():
            rclpy.shutdown()

    if not written:
        raise RuntimeError(
            f"Timed out after {timeout_sec:.2f}s with 0 frames received on '{topic}'"
        )
    return written


def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for extract_training_frames."""
    parser = argparse.ArgumentParser(
        description=(
            "Extract PNG training frames from .npz bundles, ROS 2 bags, or live topics."
        )
    )
    subparsers = parser.add_subparsers(dest="source", required=True)

    npz_parser = subparsers.add_parser(
        "npz", help="Extract PNG frames from .npz RGB-D capture bundles."
    )
    npz_parser.add_argument(
        "--input", required=True, help="Bundle directory, rgbd/ directory, or .npz file"
    )
    npz_parser.add_argument(
        "--output", required=True, help="Destination directory for extracted PNGs"
    )
    npz_parser.add_argument(
        "--stride", type=int, default=1, help="Keep every Nth frame (default: 1)"
    )
    npz_parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Maximum frames to save (0 means unlimited)",
    )
    npz_parser.add_argument(
        "--prefix", default=None, help="Output filename prefix override"
    )

    bag_parser = subparsers.add_parser(
        "bag", help="Extract PNG frames from a recorded ROS 2 bag."
    )
    bag_parser.add_argument(
        "--input", required=True, help="Path to ROS 2 bag directory"
    )
    bag_parser.add_argument(
        "--output", required=True, help="Destination directory for extracted PNGs"
    )
    bag_parser.add_argument(
        "--topic",
        default=DEFAULT_COLOR_TOPIC,
        help=f"Color image topic (default: {DEFAULT_COLOR_TOPIC})",
    )
    bag_parser.add_argument(
        "--stride", type=int, default=1, help="Keep every Nth frame (default: 1)"
    )
    bag_parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Maximum frames to save (0 means unlimited)",
    )
    bag_parser.add_argument(
        "--prefix", default=None, help="Output filename prefix override"
    )

    live_parser = subparsers.add_parser(
        "live", help="Capture a burst of PNG frames from a live ROS 2 color topic."
    )
    live_parser.add_argument(
        "--output", required=True, help="Destination directory for extracted PNGs"
    )
    live_parser.add_argument(
        "--topic",
        default=DEFAULT_COLOR_TOPIC,
        help=f"Color image topic (default: {DEFAULT_COLOR_TOPIC})",
    )
    live_parser.add_argument(
        "--stride", type=int, default=1, help="Keep every Nth frame (default: 1)"
    )
    live_parser.add_argument(
        "--count", type=int, default=20, help="Number of frames to save (default: 20)"
    )
    live_parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Capture timeout in seconds (default: 30.0)",
    )
    live_parser.add_argument(
        "--prefix", default=None, help="Output filename prefix override"
    )

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for extract_training_frames."""
    args = _build_parser().parse_args(argv)
    try:
        if args.source == "npz":
            written = extract_frames_from_npz(
                Path(args.input),
                Path(args.output),
                stride=args.stride,
                max_frames=args.max_frames,
                prefix=args.prefix,
            )
        elif args.source == "bag":
            written = extract_frames_from_bag(
                Path(args.input),
                Path(args.output),
                topic=args.topic,
                stride=args.stride,
                max_frames=args.max_frames,
                prefix=args.prefix,
            )
        elif args.source == "live":
            written = extract_frames_from_live(
                Path(args.output),
                topic=args.topic,
                stride=args.stride,
                count=args.count,
                timeout_sec=args.timeout,
                prefix=args.prefix,
            )
        else:
            raise ValueError(f"Unsupported extraction source: {args.source}")
        print(f"Extracted {len(written)} frame(s) to {args.output}")
        return 0
    except (FileNotFoundError, KeyError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

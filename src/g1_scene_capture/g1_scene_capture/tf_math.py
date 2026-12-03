"""SE(3) math and ROS image decoding helpers for g1_scene_capture."""

from typing import Mapping, Tuple

import numpy as np


def rotation_matrix_to_quaternion_xyzw(
    rot: np.ndarray,
) -> Tuple[float, float, float, float]:
    """Convert a 3x3 rotation matrix into a unit (qx, qy, qz, qw) quaternion."""
    r = np.asarray(rot, dtype=np.float64)
    if r.shape != (3, 3):
        raise ValueError(f"Expected 3x3 rotation matrix, got {r.shape}")

    trace = float(r[0, 0] + r[1, 1] + r[2, 2])
    if trace > 0.0:
        s = 2.0 * float(np.sqrt(1.0 + trace))
        qw = 0.25 * s
        qx = float(r[2, 1] - r[1, 2]) / s
        qy = float(r[0, 2] - r[2, 0]) / s
        qz = float(r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * float(np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]))
        qw = float(r[2, 1] - r[1, 2]) / s
        qx = 0.25 * s
        qy = float(r[0, 1] + r[1, 0]) / s
        qz = float(r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * float(np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]))
        qw = float(r[0, 2] - r[2, 0]) / s
        qx = float(r[0, 1] + r[1, 0]) / s
        qy = 0.25 * s
        qz = float(r[1, 2] + r[2, 1]) / s
    else:
        s = 2.0 * float(np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]))
        qw = float(r[1, 0] - r[0, 1]) / s
        qx = float(r[0, 2] + r[2, 0]) / s
        qy = float(r[1, 2] + r[2, 1]) / s
        qz = 0.25 * s

    norm = float(np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw))
    if norm <= 0.0:
        return (0.0, 0.0, 0.0, 1.0)
    return (qx / norm, qy / norm, qz / norm, qw / norm)


def transform_stamped_to_matrix(transform_stamped) -> np.ndarray:
    """Convert a geometry_msgs/TransformStamped into a 4x4 float64 matrix."""
    tr = transform_stamped.transform.translation
    rot = transform_stamped.transform.rotation

    qx = float(rot.x)
    qy = float(rot.y)
    qz = float(rot.z)
    qw = float(rot.w)
    norm = float(np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw))

    mat = np.eye(4, dtype=np.float64)
    if norm > 0.0:
        qx /= norm
        qy /= norm
        qz /= norm
        qw /= norm
        mat[0, 0] = 1.0 - 2.0 * (qy * qy + qz * qz)
        mat[0, 1] = 2.0 * (qx * qy - qz * qw)
        mat[0, 2] = 2.0 * (qx * qz + qy * qw)
        mat[1, 0] = 2.0 * (qx * qy + qz * qw)
        mat[1, 1] = 1.0 - 2.0 * (qx * qx + qz * qz)
        mat[1, 2] = 2.0 * (qy * qz - qx * qw)
        mat[2, 0] = 2.0 * (qx * qz - qy * qw)
        mat[2, 1] = 2.0 * (qy * qz + qx * qw)
        mat[2, 2] = 1.0 - 2.0 * (qx * qx + qy * qy)

    mat[0, 3] = float(tr.x)
    mat[1, 3] = float(tr.y)
    mat[2, 3] = float(tr.z)
    return mat


def transform_points(points_xyz: np.ndarray, matrix_4x4: np.ndarray) -> np.ndarray:
    """Apply a 4x4 SE(3) transform to an (N, 3) array of points, returning float32."""
    if len(points_xyz) == 0:
        return np.empty((0, 3), dtype=np.float32)
    pts64 = np.asarray(points_xyz, dtype=np.float64)
    rot = matrix_4x4[:3, :3]
    trans = matrix_4x4[:3, 3]
    return (pts64 @ rot.T + trans).astype(np.float32)


def rotate_vectors(vectors_xyz: np.ndarray, matrix_4x4: np.ndarray) -> np.ndarray:
    """Rotate (N, 3) free vectors using the upper-left 3x3 rotation of matrix_4x4."""
    if len(vectors_xyz) == 0:
        return np.empty((0, 3), dtype=np.float64)
    vecs64 = np.asarray(vectors_xyz, dtype=np.float64)
    return vecs64 @ matrix_4x4[:3, :3].T


def decode_color_image(msg) -> np.ndarray:
    """Decode a ROS sensor_msgs/Image into an (H, W, 3) uint8 RGB array."""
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

    if encoding in ("bgr8", "bgra8"):
        rgb = img[:, :, [2, 1, 0]]
    else:
        rgb = img[:, :, :3]
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def decode_depth_image(msg) -> np.ndarray:
    """Decode a ROS sensor_msgs/Image (16UC1 or 32FC1) into float32 meters."""
    height = int(msg.height)
    width = int(msg.width)
    encoding = str(msg.encoding).upper()
    endian = ">" if msg.is_bigendian else "<"

    if encoding == "16UC1":
        dtype = np.dtype(endian + "u2")
        bytes_per_px = 2
        scale = 0.001
    elif encoding == "32FC1":
        dtype = np.dtype(endian + "f4")
        bytes_per_px = 4
        scale = 1.0
    else:
        raise ValueError(f"Unsupported depth image encoding: '{msg.encoding}'")

    step = int(msg.step) if msg.step else width * bytes_per_px
    raw = np.frombuffer(msg.data, dtype=np.uint8)
    rows = raw.reshape((height, step))
    depth_raw = np.frombuffer(
        np.ascontiguousarray(rows[:, : width * bytes_per_px]).tobytes(),
        dtype=dtype,
    ).reshape((height, width))

    depth_m = depth_raw.astype(np.float32) * np.float32(scale)
    invalid = ~np.isfinite(depth_m) | (depth_m <= 0.0)
    depth_m[invalid] = 0.0
    return np.ascontiguousarray(depth_m, dtype=np.float32)


def project_depth_to_color_frame(
    depth_m: np.ndarray,
    depth_intrinsics: Mapping[str, float],
    color_intrinsics: Mapping[str, float],
    t_color_from_depth: np.ndarray,
) -> np.ndarray:
    """Reproject a raw depth map into the color optical frame using Z-buffering."""
    color_w = int(color_intrinsics["width"])
    color_h = int(color_intrinsics["height"])
    out = np.full((color_h, color_w), np.inf, dtype=np.float32)

    v_idx, u_idx = np.nonzero(depth_m > 0.0)
    if len(v_idx) == 0:
        return np.zeros((color_h, color_w), dtype=np.float32)

    z_d = depth_m[v_idx, u_idx].astype(np.float64)
    x_d = (
        (u_idx.astype(np.float64) - float(depth_intrinsics["cx"]))
        * z_d
        / float(depth_intrinsics["fx"])
    )
    y_d = (
        (v_idx.astype(np.float64) - float(depth_intrinsics["cy"]))
        * z_d
        / float(depth_intrinsics["fy"])
    )
    pts_depth = np.column_stack((x_d, y_d, z_d))

    pts_color = pts_depth @ t_color_from_depth[:3, :3].T + t_color_from_depth[:3, 3]
    z_c = pts_color[:, 2]
    front = z_c > 0.0
    if not np.any(front):
        return np.zeros((color_h, color_w), dtype=np.float32)

    pts_color = pts_color[front]
    z_c = z_c[front]

    u_c = np.rint(
        float(color_intrinsics["fx"]) * (pts_color[:, 0] / z_c)
        + float(color_intrinsics["cx"])
    ).astype(np.int64)
    v_c = np.rint(
        float(color_intrinsics["fy"]) * (pts_color[:, 1] / z_c)
        + float(color_intrinsics["cy"])
    ).astype(np.int64)

    in_bounds = (u_c >= 0) & (u_c < color_w) & (v_c >= 0) & (v_c < color_h)
    if not np.any(in_bounds):
        return np.zeros((color_h, color_w), dtype=np.float32)

    np.minimum.at(
        out,
        (v_c[in_bounds], u_c[in_bounds]),
        z_c[in_bounds].astype(np.float32),
    )
    out[np.isinf(out)] = 0.0
    return out

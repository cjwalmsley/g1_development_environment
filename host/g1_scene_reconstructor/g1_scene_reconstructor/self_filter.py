"""Conservative G1 self-return filtering using kinematic exclusion volumes."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from g1_scene_reconstructor.types import SelfFilterConfig


@dataclass(frozen=True)
class CapsuleVolume:
    """Line-segment capsule exclusion volume in pelvis frame."""

    name: str
    p0: np.ndarray
    p1: np.ndarray
    radius: float


@dataclass(frozen=True)
class BoxVolume:
    """Oriented bounding box exclusion volume in pelvis frame."""

    name: str
    center: np.ndarray
    rotation: np.ndarray
    half_extents: np.ndarray


def _link_point(tf: np.ndarray, local_xyz: Tuple[float, float, float]) -> np.ndarray:
    pt = tf[:3, :3] @ np.asarray(local_xyz, dtype=np.float64) + tf[:3, 3]
    return np.asarray(pt, dtype=np.float64)


def _make_capsule(
    volumes: List[CapsuleVolume],
    link_transforms: Dict[str, np.ndarray],
    name: str,
    link_a: str,
    offset_a: Tuple[float, float, float],
    link_b: str,
    offset_b: Tuple[float, float, float],
    radius: float,
) -> None:
    tf_a = link_transforms.get(link_a)
    tf_b = link_transforms.get(link_b)
    if tf_a is None or tf_b is None:
        return
    volumes.append(
        CapsuleVolume(
            name=name,
            p0=_link_point(tf_a, offset_a),
            p1=_link_point(tf_b, offset_b),
            radius=float(radius),
        )
    )


def build_g1_exclusion_volumes(
    link_transforms: Dict[str, np.ndarray],
    padding_m: float = 0.03,
) -> Tuple[List[CapsuleVolume], List[BoxVolume]]:
    """Construct conservative capsule and OBB exclusion volumes around G1 links."""
    capsules: List[CapsuleVolume] = []
    boxes: List[BoxVolume] = []
    pad = float(padding_m)

    # Pelvis & hip core
    _make_capsule(
        capsules,
        link_transforms,
        "pelvis_core",
        "pelvis",
        (0.0, -0.07, -0.05),
        "pelvis",
        (0.0, 0.07, -0.05),
        0.11 + pad,
    )

    # Torso chest/backpack + head/sensor mast
    torso_tf = link_transforms.get("torso_link")
    if torso_tf is not None:
        boxes.append(
            BoxVolume(
                name="torso_box",
                center=_link_point(torso_tf, (-0.01, 0.0, 0.19)),
                rotation=torso_tf[:3, :3].copy(),
                half_extents=np.array(
                    [0.13 + pad, 0.14 + pad, 0.17 + pad], dtype=np.float64
                ),
            )
        )
        _make_capsule(
            capsules,
            link_transforms,
            "head_sensor_mast",
            "torso_link",
            (0.0, 0.0, 0.34),
            "torso_link",
            (0.01, 0.0, 0.49),
            0.105 + pad,
        )

    # Legs (thighs, shins, and feet kept 1 cm above sole so floor Z=0 stays intact)
    for side in ("left", "right"):
        _make_capsule(
            capsules,
            link_transforms,
            f"{side}_thigh",
            f"{side}_hip_roll_link",
            (0.0, 0.0, -0.02),
            f"{side}_knee_link",
            (0.0, 0.0, 0.02),
            0.095 + pad,
        )
        _make_capsule(
            capsules,
            link_transforms,
            f"{side}_shin",
            f"{side}_knee_link",
            (0.0, 0.0, -0.02),
            f"{side}_ankle_pitch_link",
            (0.0, 0.0, 0.02),
            0.075 + pad,
        )
        ankle_tf = link_transforms.get(f"{side}_ankle_roll_link")
        if ankle_tf is not None:
            # Sole sits at z=-0.035; box spans z=[-0.022, +0.055] to avoid floor.
            boxes.append(
                BoxVolume(
                    name=f"{side}_foot",
                    center=_link_point(ankle_tf, (0.035, 0.0, 0.016)),
                    rotation=ankle_tf[:3, :3].copy(),
                    half_extents=np.array(
                        [0.115 + pad, 0.055 + pad, 0.038], dtype=np.float64
                    ),
                )
            )

        # Shoulders (generous volume for Mid-360 returns), upper/lower arms, hands
        _make_capsule(
            capsules,
            link_transforms,
            f"{side}_shoulder_cluster",
            f"{side}_shoulder_pitch_link",
            (0.0, 0.0, 0.0),
            f"{side}_shoulder_roll_link",
            (0.0, 0.0, -0.04),
            0.085 + pad,
        )
        _make_capsule(
            capsules,
            link_transforms,
            f"{side}_upper_arm",
            f"{side}_shoulder_roll_link",
            (0.0, 0.0, -0.02),
            f"{side}_elbow_link",
            (0.0, 0.0, 0.0),
            0.070 + pad,
        )
        _make_capsule(
            capsules,
            link_transforms,
            f"{side}_forearm",
            f"{side}_elbow_link",
            (0.02, 0.0, 0.0),
            f"{side}_wrist_yaw_link",
            (0.02, 0.0, 0.0),
            0.060 + pad,
        )
        _make_capsule(
            capsules,
            link_transforms,
            f"{side}_hand",
            f"{side}_hand_palm_link",
            (0.0, 0.0, 0.0),
            f"{side}_hand_palm_link",
            (0.11, 0.0, 0.0),
            0.065 + pad,
        )

    return capsules, boxes


def _points_in_capsule_mask(pts: np.ndarray, cap: CapsuleVolume) -> np.ndarray:
    seg = cap.p1 - cap.p0
    seg_len_sq = float(np.dot(seg, seg))
    diff = pts - cap.p0
    if seg_len_sq <= 1e-12:
        dist_sq = np.sum(diff * diff, axis=1)
    else:
        t = np.clip((diff @ seg) / seg_len_sq, 0.0, 1.0)
        closest = cap.p0 + np.outer(t, seg)
        delta = pts - closest
        dist_sq = np.sum(delta * delta, axis=1)
    return dist_sq <= (cap.radius * cap.radius)


def _points_in_box_mask(pts: np.ndarray, box: BoxVolume) -> np.ndarray:
    local = (pts - box.center) @ box.rotation
    return np.all(np.abs(local) <= box.half_extents, axis=1)


def compute_self_exclusion_mask(
    points_pelvis: np.ndarray,
    link_transforms: Dict[str, np.ndarray],
    config: Optional[SelfFilterConfig] = None,
) -> np.ndarray:
    """Return boolean mask where True indicates a point outside G1 self volumes."""
    n_pts = len(points_pelvis)
    if n_pts == 0:
        return np.ones((0,), dtype=bool)

    cfg = config or SelfFilterConfig()
    if not cfg.enabled:
        return np.ones((n_pts,), dtype=bool)

    pts = np.asarray(points_pelvis, dtype=np.float64)
    capsules, boxes = build_g1_exclusion_volumes(
        link_transforms, padding_m=cfg.padding_m
    )

    inside = np.zeros((n_pts,), dtype=bool)
    for cap in capsules:
        inside |= _points_in_capsule_mask(pts, cap)
    for box in boxes:
        inside |= _points_in_box_mask(pts, box)
    return ~inside


def filter_g1_self_returns(
    points_pelvis: np.ndarray,
    link_transforms: Dict[str, np.ndarray],
    config: Optional[SelfFilterConfig] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Remove points intersecting G1 self-exclusion volumes in pelvis frame."""
    keep_mask = compute_self_exclusion_mask(points_pelvis, link_transforms, config)
    return points_pelvis[keep_mask], keep_mask

"""ROS-free MoveIt 2 scene.yaml manifest schema, validation, and path resolution."""

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import yaml

from g1_scene_capture.bundle_contract import (
    DEFAULT_SCENES_ROOT,
    MOVEIT_SCENE_SCHEMA_VERSION,
    TARGET_ROOT_FRAME,
    WORLD_FRAME,
)


def _parse_finite_floats(
    raw: Any, expected_len: int, field_name: str
) -> Tuple[float, ...]:
    """Parse and validate a fixed-length sequence of finite floats."""
    if not isinstance(raw, (list, tuple)) or len(raw) != expected_len:
        raise ValueError(f"{field_name} must be a {expected_len}-element sequence")
    values = tuple(float(v) for v in raw)
    if not all(math.isfinite(v) for v in values):
        raise ValueError(f"{field_name} must contain finite numbers")
    return values


def _parse_rgba(raw: Any) -> Optional[Tuple[float, float, float, float]]:
    """Parse an optional [r, g, b] or [r, g, b, a] color sequence."""
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) not in (3, 4):
        raise ValueError("color_rgba must be a 3- or 4-element sequence")
    vals = [float(v) for v in raw]
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("color_rgba must contain finite numbers")
    if len(vals) == 3:
        vals.append(1.0)
    return (vals[0], vals[1], vals[2], vals[3])


def _parse_standing_joints(raw: Any) -> Dict[str, float]:
    """Parse an optional mapping of joint names to finite radians."""
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError("standing_joints must be a mapping")
    parsed: Dict[str, float] = {}
    for joint_name, raw_val in raw.items():
        val = float(raw_val)
        if not math.isfinite(val):
            raise ValueError(
                f"standing_joints['{joint_name}'] must contain a finite number"
            )
        parsed[str(joint_name)] = val
    return parsed


@dataclass(frozen=True)
class MoveItPose:
    """SE(3) pose parsed from a MoveIt scene manifest entry."""

    position: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    orientation_xyzw: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MoveItPose":
        """Construct MoveItPose from position and orientation_xyzw fields."""
        pos = _parse_finite_floats(
            data.get("position", (0.0, 0.0, 0.0)), 3, "pose.position"
        )
        quat = _parse_finite_floats(
            data.get("orientation_xyzw", (0.0, 0.0, 0.0, 1.0)),
            4,
            "pose.orientation_xyzw",
        )
        return cls(
            position=(pos[0], pos[1], pos[2]),
            orientation_xyzw=(quat[0], quat[1], quat[2], quat[3]),
        )


@dataclass(frozen=True)
class MoveItBoxPrimitive:
    """Box collision primitive defined in a MoveIt scene manifest."""

    object_id: str
    dimensions: Tuple[float, float, float]
    pose: MoveItPose = field(default_factory=MoveItPose)
    color_rgba: Optional[Tuple[float, float, float, float]] = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MoveItBoxPrimitive":
        """Construct and validate a box primitive entry from YAML data."""
        prim_type = str(data.get("type", "")).lower()
        if prim_type != "box":
            raise ValueError(f"Unsupported primitive type '{prim_type}'")
        object_id = str(data["id"])
        dims = _parse_finite_floats(
            data["dimensions"], 3, f"Box primitive '{object_id}' dimensions"
        )
        if any(d <= 0.0 for d in dims):
            raise ValueError(
                f"Box primitive '{object_id}' requires 3 positive dimensions"
            )
        pose_raw = data.get("pose") or {}
        if not isinstance(pose_raw, Mapping):
            raise ValueError(f"Box primitive '{object_id}' pose must be a mapping")
        return cls(
            object_id=object_id,
            dimensions=(dims[0], dims[1], dims[2]),
            pose=MoveItPose.from_dict(pose_raw),
            color_rgba=_parse_rgba(data.get("color_rgba")),
        )


def _parse_pose_scale_color(data: Mapping[str, Any], label: str) -> Tuple[
    MoveItPose,
    Tuple[float, float, float],
    Optional[Tuple[float, float, float, float]],
]:
    """Parse pose, scale, and optional color_rgba fields for a mesh entry."""
    scale = _parse_finite_floats(
        data.get("scale", (1.0, 1.0, 1.0)),
        3,
        f"{label} scale",
    )
    pose_raw = data.get("pose") or {}
    if not isinstance(pose_raw, Mapping):
        raise ValueError(f"{label} pose must be a mapping")
    return (
        MoveItPose.from_dict(pose_raw),
        (scale[0], scale[1], scale[2]),
        _parse_rgba(data.get("color_rgba")),
    )


@dataclass(frozen=True)
class MoveItMeshAsset:
    """Collision mesh asset referenced by a MoveIt scene manifest."""

    object_id: str
    file_rel: Path
    pose: MoveItPose = field(default_factory=MoveItPose)
    scale: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    color_rgba: Optional[Tuple[float, float, float, float]] = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MoveItMeshAsset":
        """Construct and validate a mesh asset entry from YAML data."""
        object_id = str(data.get("id", "")).strip()
        if not object_id:
            raise ValueError("Mesh id must be a non-empty string")
        file_rel = Path(str(data["file"]))
        pose, scale, color_rgba = _parse_pose_scale_color(data, f"Mesh '{object_id}'")
        return cls(
            object_id=object_id,
            file_rel=file_rel,
            pose=pose,
            scale=scale,
            color_rgba=color_rgba,
        )


@dataclass(frozen=True)
class MoveItItemAsset:
    """Captured pickable item with one or more convex hull meshes."""

    object_id: str
    mesh_files: Tuple[Path, ...]
    pose: MoveItPose = field(default_factory=MoveItPose)
    scale: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    color_rgba: Optional[Tuple[float, float, float, float]] = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MoveItItemAsset":
        """Construct and validate a MoveIt item entry from YAML data."""
        object_id = str(data.get("id", "")).strip()
        if not object_id:
            raise ValueError("Item id must be a non-empty string")
        raw_meshes = data.get("meshes")
        if not isinstance(raw_meshes, list) or not raw_meshes:
            raise ValueError(
                f"Item '{object_id}' meshes must be a non-empty list of paths"
            )
        mesh_files: List[Path] = []
        for entry in raw_meshes:
            if not isinstance(entry, str) or not entry.strip():
                raise ValueError(
                    f"Item '{object_id}' meshes entries must be non-empty strings"
                )
            mesh_files.append(Path(entry))
        pose, scale, color_rgba = _parse_pose_scale_color(data, f"Item '{object_id}'")
        return cls(
            object_id=object_id,
            mesh_files=tuple(mesh_files),
            pose=pose,
            scale=scale,
            color_rgba=color_rgba,
        )


@dataclass(frozen=True)
class MoveItSceneBundle:
    """Validated MoveIt 2 scene manifest loaded from scene.yaml."""

    schema_version: int
    scene_name: str
    frame_id: str
    robot_root_frame: str
    T_world_pelvis: np.ndarray
    primitives: Tuple[MoveItBoxPrimitive, ...] = ()
    meshes: Tuple[MoveItMeshAsset, ...] = ()
    items: Tuple[MoveItItemAsset, ...] = ()
    standing_joints: Dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MoveItSceneBundle":
        """Validate and parse a MoveIt scene.yaml dictionary."""
        schema_version = int(data.get("schema_version", 0))
        if schema_version != MOVEIT_SCENE_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported MoveIt scene schema_version={schema_version}; "
                f"expected {MOVEIT_SCENE_SCHEMA_VERSION}"
            )

        t_wp = np.asarray(data["T_world_pelvis"], dtype=np.float64)
        if t_wp.shape != (4, 4) or not np.all(np.isfinite(t_wp)):
            raise ValueError(
                f"T_world_pelvis must be a finite 4x4 matrix, got {t_wp.shape}"
            )

        standing_joints = _parse_standing_joints(data.get("standing_joints"))

        raw_primitives = data.get("primitives") or []
        if not isinstance(raw_primitives, list):
            raise ValueError("primitives must be a list")
        primitives = tuple(MoveItBoxPrimitive.from_dict(p) for p in raw_primitives)

        raw_meshes = data.get("meshes") or []
        if not isinstance(raw_meshes, list):
            raise ValueError("meshes must be a list")
        meshes = tuple(MoveItMeshAsset.from_dict(m) for m in raw_meshes)

        raw_items = data.get("items") or []
        if not isinstance(raw_items, list):
            raise ValueError("items must be a list")
        items = tuple(MoveItItemAsset.from_dict(it) for it in raw_items)

        return cls(
            schema_version=schema_version,
            scene_name=str(data.get("scene_name", "captured_scene")),
            frame_id=str(data.get("frame_id", WORLD_FRAME)),
            robot_root_frame=str(data.get("robot_root_frame", TARGET_ROOT_FRAME)),
            T_world_pelvis=t_wp,
            primitives=primitives,
            meshes=meshes,
            items=items,
            standing_joints=standing_joints,
        )


def resolve_scene_yaml_path(scene: str, scenes_root: str = DEFAULT_SCENES_ROOT) -> Path:
    """Resolve a scene name or path to an existing MoveIt scene.yaml file."""
    scene_arg = str(scene).strip()
    if not scene_arg:
        raise ValueError("Parameter 'scene' must be non-empty")

    raw_path = Path(scene_arg)
    candidates: List[Path] = []
    if raw_path.is_file():
        candidates.append(raw_path)
    elif raw_path.is_dir():
        candidates.append(raw_path / "scene.yaml")
        candidates.append(raw_path / "moveit" / "scene.yaml")

    root_path = Path(scenes_root)
    candidates.append(root_path / scene_arg / "moveit" / "scene.yaml")

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Could not locate MoveIt scene.yaml for scene='{scene_arg}' "
        f"(searched: {searched})"
    )


def load_moveit_scene_bundle(scene_yaml_path: Path | str) -> MoveItSceneBundle:
    """Load and validate a MoveIt scene.yaml export manifest."""
    yaml_path = Path(scene_yaml_path)
    with open(yaml_path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid MoveIt scene.yaml mapping at {yaml_path}")
    return MoveItSceneBundle.from_dict(data)

"""Resolve MoveIt 2 ros2_control initial joint positions from a captured scene."""

import hashlib
import os
from pathlib import Path
import tempfile
from typing import Dict, List, Text

from g1_scene_capture.moveit_scene_bundle import (
    load_moveit_scene_bundle,
    resolve_scene_yaml_path,
)
from launch import LaunchContext, SomeSubstitutionsType, Substitution
from launch.utilities import normalize_to_list_of_substitutions, perform_substitutions
import yaml


def resolve_scene_initial_positions_file(
    scene: str,
    scenes_root: str,
    default_file: str,
) -> str:
    """Return a YAML path of ros2_control initial_positions merged with scene standing_joints."""
    scene_arg = str(scene).strip()
    if not scene_arg:
        return str(default_file)

    scene_yaml_path = resolve_scene_yaml_path(scene_arg, str(scenes_root))
    bundle = load_moveit_scene_bundle(scene_yaml_path)
    if not bundle.standing_joints:
        return str(default_file)

    with open(default_file, "r", encoding="utf-8") as handle:
        raw_defaults = yaml.safe_load(handle)
    if not isinstance(raw_defaults, dict) or not isinstance(
        raw_defaults.get("initial_positions"), dict
    ):
        raise ValueError(f"Invalid initial_positions YAML at {default_file}")

    merged: Dict[str, float] = {
        str(k): float(v) for k, v in raw_defaults["initial_positions"].items()
    }
    for joint_name, joint_val in bundle.standing_joints.items():
        if joint_name in merged:
            merged[joint_name] = float(joint_val)

    rendered = yaml.safe_dump({"initial_positions": merged}, sort_keys=True)
    digest = hashlib.sha256(rendered.encode("utf-8")).hexdigest()[:16]
    out_dir = Path(tempfile.gettempdir())
    out_path = out_dir / f"g1_moveit_initial_positions_{digest}.yaml"
    if not out_path.is_file():
        fd, tmp_name = tempfile.mkstemp(
            prefix=f"g1_moveit_initial_positions_{digest}_",
            suffix=".yaml",
            dir=str(out_dir),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp_handle:
                tmp_handle.write(rendered)
            os.replace(tmp_name, out_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
    return str(out_path)


class SceneInitialPositionsSubstitution(Substitution):
    """Launch substitution resolving initial_positions.yaml for an optional scene."""

    def __init__(
        self,
        scene: SomeSubstitutionsType,
        scenes_root: SomeSubstitutionsType,
        default_file: SomeSubstitutionsType,
    ) -> None:
        """Store normalized launch substitutions for scene, scenes_root, and default_file."""
        super().__init__()
        self.__scene: List[Substitution] = normalize_to_list_of_substitutions(scene)
        self.__scenes_root: List[Substitution] = normalize_to_list_of_substitutions(
            scenes_root
        )
        self.__default_file: List[Substitution] = normalize_to_list_of_substitutions(
            default_file
        )

    def describe(self) -> Text:
        """Return a human-readable description of this substitution."""
        return "SceneInitialPositionsSubstitution()"

    def perform(self, context: LaunchContext) -> Text:
        """Evaluate scene arguments and return the resolved initial_positions YAML path."""
        return resolve_scene_initial_positions_file(
            scene=perform_substitutions(context, self.__scene),
            scenes_root=perform_substitutions(context, self.__scenes_root),
            default_file=perform_substitutions(context, self.__default_file),
        )

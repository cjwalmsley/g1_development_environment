"""Canonical Item Class dataset manifest loader and writer."""

from pathlib import Path
from typing import Dict, Mapping

import yaml

from g1_perception_nodes.detector_backend import CANONICAL_ITEM_CLASSES

DEFAULT_MANIFEST_RELATIVE_PATH = Path("config/g1_items_dataset.yaml")


def canonical_item_class_map() -> Dict[int, str]:
    """Return the default canonical four-Item Class index-to-name mapping."""
    return {idx: name for idx, name in enumerate(CANONICAL_ITEM_CLASSES)}


def load_item_class_manifest(manifest_path: Path) -> Dict[int, str]:
    """Load and validate an Ultralytics dataset YAML manifest."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset manifest does not exist: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Dataset manifest must be a YAML mapping: {path}")

    if "names" not in raw:
        raise ValueError(f"Dataset manifest is missing required 'names' field: {path}")

    raw_names = raw["names"]
    parsed: Dict[int, str] = {}
    if isinstance(raw_names, list):
        for idx, item_name in enumerate(raw_names):
            if not isinstance(item_name, str) or not item_name.strip():
                raise ValueError(
                    f"Manifest class name at index {idx} must be a non-empty string"
                )
            parsed[idx] = item_name.strip()
    elif isinstance(raw_names, dict):
        for raw_idx, item_name in raw_names.items():
            try:
                if isinstance(raw_idx, bool):
                    raise ValueError("Boolean class ID is not allowed")
                idx = int(raw_idx)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Manifest class ID {raw_idx!r} must be an integer"
                ) from exc
            if str(idx) != str(raw_idx).strip():
                raise ValueError(f"Manifest class ID {raw_idx!r} must be an integer")
            if not isinstance(item_name, str) or not item_name.strip():
                raise ValueError(
                    f"Manifest class name for ID {idx} must be a non-empty string"
                )
            if idx in parsed:
                raise ValueError(f"Duplicate manifest class ID: {idx}")
            parsed[idx] = item_name.strip()
    else:
        raise ValueError(
            f"Manifest 'names' must be a mapping or list, got {type(raw_names).__name__}"
        )

    if not parsed:
        raise ValueError(f"Manifest 'names' must not be empty: {path}")

    expected_keys = list(range(len(parsed)))
    if sorted(parsed.keys()) != expected_keys:
        raise ValueError(
            f"Manifest class IDs must be contiguous 0..{len(parsed) - 1}, "
            f"got {sorted(parsed.keys())}"
        )

    seen_names = set()
    for name in parsed.values():
        if name in seen_names:
            raise ValueError(f"Duplicate Item Class name in manifest: '{name}'")
        seen_names.add(name)

    if "nc" in raw and raw["nc"] is not None:
        if isinstance(raw["nc"], bool) or not isinstance(raw["nc"], int):
            raise ValueError(f"Manifest 'nc' must be an integer, got {raw['nc']!r}")
        if raw["nc"] != len(parsed):
            raise ValueError(
                f"Manifest 'nc' ({raw['nc']}) does not match number of names ({len(parsed)})"
            )

    return {idx: parsed[idx] for idx in expected_keys}


def write_dataset_manifest(
    output_path: Path,
    dataset_root: Path,
    class_map: Mapping[int, str],
    train_rel: str = "images/train",
    val_rel: str = "images/val",
) -> Path:
    """Write an Ultralytics-compatible dataset YAML manifest."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = {int(idx): str(class_map[idx]) for idx in sorted(class_map.keys())}
    payload = {
        "path": str(Path(dataset_root).resolve()),
        "train": train_rel,
        "val": val_rel,
        "nc": len(ordered),
        "names": ordered,
    }
    out_path.write_text(
        yaml.safe_dump(payload, sort_keys=False),
        encoding="utf-8",
    )
    return out_path

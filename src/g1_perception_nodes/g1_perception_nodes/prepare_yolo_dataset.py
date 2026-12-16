"""Validate YOLO bounding-box annotations and build stratified train/val splits."""

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import re
import shutil
import sys
from typing import Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple, Union

import cv2

from g1_perception_nodes.dataset_manifest import (
    DEFAULT_MANIFEST_RELATIVE_PATH,
    canonical_item_class_map,
    load_item_class_manifest,
    write_dataset_manifest,
)

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".webp"})
BBOX_EDGE_TOLERANCE = 1e-6


@dataclass(frozen=True)
class YoloBox:
    """Single validated normalized YOLO bounding box."""

    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float


@dataclass(frozen=True)
class AnnotatedFrame:
    """Validated image-annotation pair."""

    stem: str
    image_path: Path
    label_path: Optional[Path]
    boxes: Tuple[YoloBox, ...]
    class_ids: FrozenSet[int]


@dataclass(frozen=True)
class DatasetSourceOptions:
    """Input directory and label-discovery options for YOLO dataset preparation."""

    input_dir: Path
    images_dir_override: Optional[Path] = None
    labels_dir_override: Optional[Path] = None
    allow_unlabeled_negatives: bool = False


@dataclass(frozen=True)
class DatasetPreparationConfig:
    """Validated configuration for YOLO dataset validation and splitting."""

    source: DatasetSourceOptions
    output_dir: Optional[Path] = None
    manifest_path: Optional[Path] = None
    val_ratio: float = 0.2
    seed: int = 42
    validate_only: bool = False
    overwrite: bool = False

    def __post_init__(self) -> None:
        """Validate split configuration invariants when writing outputs."""
        if not self.validate_only:
            if self.output_dir is None:
                raise ValueError("--output is required unless --validate-only is set")
            if not 0.0 < self.val_ratio < 1.0:
                raise ValueError(
                    f"val_ratio must be in (0.0, 1.0), got {self.val_ratio}"
                )


@dataclass(frozen=True)
class SplitStats:
    """Per-split frame, box, and empty-belt negative counts."""

    total_frames: int
    positive_frames: int
    negative_frames: int
    class_frame_counts: Dict[str, int]
    class_box_counts: Dict[str, int]


@dataclass(frozen=True)
class ValidationReport:
    """Summary returned when running dataset validation only."""

    validated_frames: int
    summary: SplitStats


@dataclass(frozen=True)
class PreparedDatasetSummary:
    """Summary written to split_summary.json after generating train/val splits."""

    seed: int
    val_ratio: float
    total_frames: int
    classes: Dict[str, str]
    splits: Dict[str, SplitStats]


def _resolve_default_manifest_path() -> Optional[Path]:
    """Locate config/g1_items_dataset.yaml from cwd or workspace ancestors."""
    candidates = [Path.cwd() / DEFAULT_MANIFEST_RELATIVE_PATH]
    for parent in Path(__file__).resolve().parents:
        candidates.append(parent / DEFAULT_MANIFEST_RELATIVE_PATH)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _load_effective_class_map(manifest_path: Optional[Path]) -> Dict[int, str]:
    """Load Item Class manifest from explicit path, repo config, or canonical defaults."""
    if manifest_path is not None:
        return load_item_class_manifest(manifest_path)
    discovered = _resolve_default_manifest_path()
    if discovered is not None:
        return load_item_class_manifest(discovered)
    return canonical_item_class_map()


def _resolve_input_directories(source: DatasetSourceOptions) -> Tuple[Path, Path]:
    """Resolve image and label directories supporting flat, split, or explicit paths."""
    input_dir = Path(source.input_dir)
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input dataset directory does not exist: {input_dir}")

    if source.images_dir_override is not None or source.labels_dir_override is not None:
        images_dir = (
            Path(source.images_dir_override)
            if source.images_dir_override is not None
            else input_dir
        )
        labels_dir = (
            Path(source.labels_dir_override)
            if source.labels_dir_override is not None
            else input_dir
        )
    elif (input_dir / "images").is_dir() and (input_dir / "labels").is_dir():
        images_dir = input_dir / "images"
        labels_dir = input_dir / "labels"
    else:
        images_dir = input_dir
        labels_dir = input_dir

    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory does not exist: {images_dir}")
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"Labels directory does not exist: {labels_dir}")
    return images_dir, labels_dir


def _validate_classes_txt(
    classes_txt: Path, class_map: Mapping[int, str], errors: List[str]
) -> None:
    """Validate optional X-AnyLabeling classes.txt against canonical manifest names."""
    lines = [
        line.strip()
        for line in classes_txt.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    expected = [class_map[idx] for idx in sorted(class_map.keys())]
    if lines != expected:
        errors.append(
            f"{classes_txt}: classes.txt {lines} does not match canonical manifest {expected}"
        )


def _parse_annotation_file(
    label_path: Path, valid_class_ids: FrozenSet[int], errors: List[str]
) -> Tuple[YoloBox, ...]:
    """Parse and strictly validate all YOLO bounding-box lines in a .txt file."""
    boxes: List[YoloBox] = []
    raw_lines = label_path.read_text(encoding="utf-8").splitlines()
    for line_no, raw_line in enumerate(raw_lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) != 5:
            errors.append(
                f"{label_path}:{line_no}: expected 5 fields "
                f"(class_id x_center y_center width height), got {len(parts)}"
            )
            continue

        cls_token = parts[0]
        if not re.fullmatch(r"[+-]?[0-9]+", cls_token):
            errors.append(
                f"{label_path}:{line_no}: class_id must be an integer, got '{cls_token}'"
            )
            continue
        class_id = int(cls_token)
        if class_id not in valid_class_ids:
            errors.append(
                f"{label_path}:{line_no}: unknown class_id {class_id} "
                f"(valid: {sorted(valid_class_ids)})"
            )
            continue

        coords: List[float] = []
        parse_ok = True
        for field_name, token in zip(
            ("x_center", "y_center", "width", "height"), parts[1:]
        ):
            try:
                val = float(token)
            except ValueError:
                errors.append(
                    f"{label_path}:{line_no}: {field_name} is not a float: '{token}'"
                )
                parse_ok = False
                break
            if not math.isfinite(val):
                errors.append(
                    f"{label_path}:{line_no}: {field_name} is not finite: '{token}'"
                )
                parse_ok = False
                break
            coords.append(val)
        if not parse_ok:
            continue

        xc, yc, bw, bh = coords
        if not 0.0 <= xc <= 1.0 or not 0.0 <= yc <= 1.0:
            errors.append(
                f"{label_path}:{line_no}: center ({xc}, {yc}) out of [0.0, 1.0] range"
            )
            continue
        if not 0.0 < bw <= 1.0:
            errors.append(f"{label_path}:{line_no}: width {bw} must be in (0.0, 1.0]")
            continue
        if not 0.0 < bh <= 1.0:
            errors.append(f"{label_path}:{line_no}: height {bh} must be in (0.0, 1.0]")
            continue
        if (
            xc - bw / 2.0 < -BBOX_EDGE_TOLERANCE
            or xc + bw / 2.0 > 1.0 + BBOX_EDGE_TOLERANCE
            or yc - bh / 2.0 < -BBOX_EDGE_TOLERANCE
            or yc + bh / 2.0 > 1.0 + BBOX_EDGE_TOLERANCE
        ):
            errors.append(
                f"{label_path}:{line_no}: box ({xc}, {yc}, {bw}, {bh}) exceeds image bounds [0, 1]"
            )
            continue

        boxes.append(
            YoloBox(
                class_id=class_id,
                x_center=xc,
                y_center=yc,
                width=bw,
                height=bh,
            )
        )
    return tuple(boxes)


def validate_dataset(
    source: DatasetSourceOptions,
    class_map: Mapping[int, str],
) -> List[AnnotatedFrame]:
    """Validate images and YOLO annotations, raising ValueError with all errors on failure."""
    images_dir, labels_dir = _resolve_input_directories(source)
    errors: List[str] = []

    image_by_stem: Dict[str, Path] = {}
    for entry in sorted(images_dir.iterdir()):
        if not entry.is_file():
            continue
        if entry.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if entry.stem in image_by_stem:
            errors.append(
                f"Duplicate image stem '{entry.stem}': "
                f"{image_by_stem[entry.stem].name} and {entry.name}"
            )
            continue
        image_by_stem[entry.stem] = entry

    label_by_stem: Dict[str, Path] = {}
    for entry in sorted(labels_dir.iterdir()):
        if not entry.is_file() or entry.suffix.lower() != ".txt":
            continue
        if entry.name == "classes.txt":
            _validate_classes_txt(entry, class_map, errors)
            continue
        label_by_stem[entry.stem] = entry

    for stem, label_path in sorted(label_by_stem.items()):
        if stem not in image_by_stem:
            errors.append(f"Missing image pair for annotation file: {label_path}")

    if not image_by_stem:
        errors.append(f"No image files found under {images_dir}")

    valid_class_ids = frozenset(class_map.keys())
    records: List[AnnotatedFrame] = []
    for stem in sorted(image_by_stem.keys()):
        image_path = image_by_stem[stem]
        decoded = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if decoded is None or decoded.size == 0:
            errors.append(f"Corrupt or unreadable image file: {image_path}")

        maybe_label_path: Optional[Path] = label_by_stem.get(stem)
        if maybe_label_path is None:
            if not source.allow_unlabeled_negatives:
                errors.append(
                    f"Missing annotation file for image '{image_path.name}' "
                    "(pass --allow-unlabeled-negatives to treat as empty-belt negative)"
                )
                continue
            records.append(
                AnnotatedFrame(
                    stem=stem,
                    image_path=image_path,
                    label_path=None,
                    boxes=(),
                    class_ids=frozenset(),
                )
            )
            continue

        boxes = _parse_annotation_file(maybe_label_path, valid_class_ids, errors)
        records.append(
            AnnotatedFrame(
                stem=stem,
                image_path=image_path,
                label_path=maybe_label_path,
                boxes=boxes,
                class_ids=frozenset(box.class_id for box in boxes),
            )
        )

    if errors:
        raise ValueError("Dataset validation failed:\n  - " + "\n  - ".join(errors))
    return records


def _split_negatives(
    negatives: Sequence[AnnotatedFrame], val_ratio: float, rng: random.Random
) -> Tuple[List[AnnotatedFrame], List[AnnotatedFrame]]:
    """Deterministically split empty-belt negative frames into train and val."""
    frames = list(negatives)
    rng.shuffle(frames)
    if len(frames) <= 1:
        return frames, []
    val_count = max(1, min(len(frames) - 1, round(len(frames) * val_ratio)))
    return frames[val_count:], frames[:val_count]


def _count_class_frames(
    records: Sequence[AnnotatedFrame], class_ids: Sequence[int]
) -> Dict[int, int]:
    """Count how many frames contain at least one box for each Item Class ID."""
    return {cid: sum(1 for r in records if cid in r.class_ids) for cid in class_ids}


def _split_positives_stratified(
    positives: Sequence[AnnotatedFrame],
    class_ids: Sequence[int],
    val_ratio: float,
    rng: random.Random,
) -> Tuple[List[AnnotatedFrame], List[AnnotatedFrame]]:
    """Deterministically stratify single- and multi-Item frames across train and val."""
    ordered = list(positives)
    rng.shuffle(ordered)

    total_counts = _count_class_frames(ordered, class_ids)
    singleton_classes = {cid for cid, count in total_counts.items() if count == 1}

    train_records: List[AnnotatedFrame] = []
    val_records: List[AnnotatedFrame] = []
    remaining: List[AnnotatedFrame] = []

    for rec in ordered:
        if rec.class_ids & singleton_classes:
            train_records.append(rec)
        else:
            remaining.append(rec)

    train_counts = _count_class_frames(train_records, class_ids)
    val_counts = {cid: 0 for cid in class_ids}
    target_val = {
        cid: (
            max(1, min(total_counts[cid] - 1, round(total_counts[cid] * val_ratio)))
            if total_counts[cid] >= 2
            else 0
        )
        for cid in class_ids
    }
    rem_counts = _count_class_frames(remaining, class_ids)

    while remaining:
        val_needed = {cid: target_val[cid] - val_counts[cid] for cid in class_ids}
        eligible_classes = [
            cid
            for cid in class_ids
            if val_needed[cid] > 0
            and rem_counts[cid] > 0
            and (train_counts[cid] + rem_counts[cid] - 1) >= 1
        ]
        if not eligible_classes:
            train_records.extend(remaining)
            break

        rarest_cid = min(
            eligible_classes,
            key=lambda cid: (rem_counts[cid], -val_needed[cid], cid),
        )
        candidates = [
            rec
            for rec in remaining
            if rarest_cid in rec.class_ids
            and all((train_counts[k] + rem_counts[k] - 1) >= 1 for k in rec.class_ids)
        ]
        if not candidates:
            target_val[rarest_cid] = val_counts[rarest_cid]
            continue

        chosen = max(
            candidates,
            key=lambda rec: (
                sum(1 for k in rec.class_ids if val_needed[k] > 0)
                - sum(1 for k in rec.class_ids if val_needed[k] <= 0),
                -len(rec.class_ids),
            ),
        )
        remaining.remove(chosen)
        val_records.append(chosen)
        for k in chosen.class_ids:
            val_counts[k] += 1
            rem_counts[k] -= 1

    train_records.sort(key=lambda r: r.stem)
    val_records.sort(key=lambda r: r.stem)
    return train_records, val_records


def _summarize_split(
    records: Sequence[AnnotatedFrame], class_map: Mapping[int, str]
) -> SplitStats:
    """Compute per-split image, box, and empty-belt negative frame counts."""
    sorted_ids = sorted(class_map.keys())
    raw_frame_counts = _count_class_frames(records, sorted_ids)
    class_frame_counts = {class_map[cid]: raw_frame_counts[cid] for cid in sorted_ids}
    class_box_counts = {
        name: sum(sum(1 for box in rec.boxes if box.class_id == cid) for rec in records)
        for cid, name in sorted(class_map.items())
    }
    negative_frames = sum(1 for rec in records if not rec.boxes)
    return SplitStats(
        total_frames=len(records),
        positive_frames=len(records) - negative_frames,
        negative_frames=negative_frames,
        class_frame_counts=class_frame_counts,
        class_box_counts=class_box_counts,
    )


def prepare_yolo_dataset(
    config: DatasetPreparationConfig,
) -> Union[ValidationReport, PreparedDatasetSummary]:
    """Validate annotations and optionally write a stratified YOLO train/val dataset."""
    class_map = _load_effective_class_map(config.manifest_path)
    records = validate_dataset(config.source, class_map)

    if config.validate_only:
        return ValidationReport(
            validated_frames=len(records),
            summary=_summarize_split(records, class_map),
        )

    assert config.output_dir is not None
    out_root = Path(config.output_dir)
    if out_root.exists() and any(out_root.iterdir()) and not config.overwrite:
        raise FileExistsError(
            f"Output directory is non-empty: {out_root} (pass --overwrite to replace)"
        )

    rng = random.Random(config.seed)
    negatives = [r for r in records if not r.boxes]
    positives = [r for r in records if r.boxes]
    train_neg, val_neg = _split_negatives(negatives, config.val_ratio, rng)
    train_pos, val_pos = _split_positives_stratified(
        positives, sorted(class_map.keys()), config.val_ratio, rng
    )

    train_all = sorted(train_pos + train_neg, key=lambda r: r.stem)
    val_all = sorted(val_pos + val_neg, key=lambda r: r.stem)

    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        target = out_root / sub
        if config.overwrite and target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)

    for split_name, split_records in (("train", train_all), ("val", val_all)):
        for rec in split_records:
            dst_img = out_root / "images" / split_name / rec.image_path.name
            shutil.copy2(rec.image_path, dst_img)
            dst_lbl = out_root / "labels" / split_name / f"{rec.stem}.txt"
            if rec.label_path is not None:
                shutil.copy2(rec.label_path, dst_lbl)
            else:
                dst_lbl.write_text("", encoding="utf-8")

    write_dataset_manifest(out_root / "dataset.yaml", out_root, class_map)

    summary = PreparedDatasetSummary(
        seed=config.seed,
        val_ratio=config.val_ratio,
        total_frames=len(records),
        classes={str(k): v for k, v in sorted(class_map.items())},
        splits={
            "train": _summarize_split(train_all, class_map),
            "val": _summarize_split(val_all, class_map),
        },
    )
    (out_root / "split_summary.json").write_text(
        json.dumps(asdict(summary), indent=2) + "\n", encoding="utf-8"
    )
    return summary


def _build_parser() -> argparse.ArgumentParser:
    """Build CLI parser for prepare_yolo_dataset."""
    parser = argparse.ArgumentParser(
        description=(
            "Validate YOLO bounding-box annotations and build deterministic "
            "stratified train/val splits."
        )
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Annotated dataset directory (flat or images/labels)",
    )
    parser.add_argument(
        "--output", default=None, help="Destination prepared dataset directory"
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Path to Item Class YAML manifest (default: config/g1_items_dataset.yaml)",
    )
    parser.add_argument(
        "--images-dir", default=None, help="Optional explicit images directory override"
    )
    parser.add_argument(
        "--labels-dir", default=None, help="Optional explicit labels directory override"
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Validation split fraction in (0, 1) (default: 0.2)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)"
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate annotations without writing train/val split outputs",
    )
    parser.add_argument(
        "--allow-unlabeled-negatives",
        action="store_true",
        help="Treat images without .txt files as empty-belt negative frames",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing split directories in --output",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for prepare_yolo_dataset."""
    args = _build_parser().parse_args(argv)
    try:
        config = DatasetPreparationConfig(
            source=DatasetSourceOptions(
                input_dir=Path(args.input),
                images_dir_override=(
                    Path(args.images_dir) if args.images_dir else None
                ),
                labels_dir_override=(
                    Path(args.labels_dir) if args.labels_dir else None
                ),
                allow_unlabeled_negatives=args.allow_unlabeled_negatives,
            ),
            output_dir=Path(args.output) if args.output else None,
            manifest_path=Path(args.manifest) if args.manifest else None,
            val_ratio=args.val_ratio,
            seed=args.seed,
            validate_only=args.validate_only,
            overwrite=args.overwrite,
        )
        result = prepare_yolo_dataset(config)
        print(json.dumps(asdict(result), indent=2))
        return 0
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

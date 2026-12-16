"""Tests for prepare_yolo_dataset validation and deterministic stratified splitting."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml


def _write_dummy_png(path: Path, color=(40, 120, 200)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((32, 48, 3), color, dtype=np.uint8)
    assert cv2.imwrite(str(path), img)


def _write_label(path: Path, lines) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


class TestDatasetValidation:
    """Verify strict fail-fast validation on malformed boxes, class IDs, and pairs."""

    @pytest.mark.parametrize(
        "label_text,expected_err",
        [
            ("4 0.5 0.5 0.2 0.2", "class"),
            ("-1 0.5 0.5 0.2 0.2", "class"),
            ("0.0 0.5 0.5 0.2 0.2", "integer"),
            ("0 0.5 0.5 0.2", "5 fields"),
            ("0 1.2 0.5 0.2 0.2", "range"),
            ("0 0.5 0.5 0.0 0.2", "width"),
            ("0 0.95 0.5 0.2 0.2", "bounds"),
            ("0 nan 0.5 0.2 0.2", "finite"),
        ],
    )
    def test_rejects_malformed_annotations_without_writing_output(
        self, tmp_path, capsys, label_text, expected_err
    ):
        from g1_perception_nodes.prepare_yolo_dataset import main as prepare_main

        raw_dir = tmp_path / "raw"
        _write_dummy_png(raw_dir / "frame_0000.png")
        _write_label(raw_dir / "frame_0000.txt", [label_text])
        out_dir = tmp_path / "prepared"

        rc = prepare_main(["--input", str(raw_dir), "--output", str(out_dir)])
        assert rc != 0
        captured = capsys.readouterr()
        assert expected_err in captured.err.lower()
        assert not out_dir.exists()

    def test_rejects_missing_image_pair_corrupt_image_and_mismatched_classes_txt(
        self, tmp_path, capsys
    ):
        from g1_perception_nodes.prepare_yolo_dataset import main as prepare_main

        # Orphan .txt without matching image
        orphan_dir = tmp_path / "orphan"
        _write_dummy_png(orphan_dir / "ok.png")
        _write_label(orphan_dir / "ok.txt", ["0 0.5 0.5 0.2 0.2"])
        _write_label(orphan_dir / "ghost.txt", ["0 0.5 0.5 0.2 0.2"])
        assert prepare_main(["--input", str(orphan_dir), "--validate-only"]) != 0
        assert "ghost" in capsys.readouterr().err

        # Corrupt image file
        corrupt_dir = tmp_path / "corrupt"
        corrupt_dir.mkdir()
        (corrupt_dir / "bad.png").write_bytes(b"not-a-real-png")
        _write_label(corrupt_dir / "bad.txt", ["0 0.5 0.5 0.2 0.2"])
        assert prepare_main(["--input", str(corrupt_dir), "--validate-only"]) != 0
        assert "corrupt" in capsys.readouterr().err.lower()

        # Mismatched X-AnyLabeling classes.txt
        mismatch_dir = tmp_path / "mismatch"
        _write_dummy_png(mismatch_dir / "frame_0.png")
        _write_label(mismatch_dir / "frame_0.txt", ["0 0.5 0.5 0.2 0.2"])
        _write_label(
            mismatch_dir / "classes.txt",
            ["yellow_sponge", "yellow_box", "blue_box", "medicine_bag"],
        )
        assert prepare_main(["--input", str(mismatch_dir), "--validate-only"]) != 0
        assert "classes.txt" in capsys.readouterr().err

    def test_rejects_missing_label_unless_allow_unlabeled_negatives(
        self, tmp_path, capsys
    ):
        from g1_perception_nodes.prepare_yolo_dataset import main as prepare_main

        raw_dir = tmp_path / "unlabeled"
        _write_dummy_png(raw_dir / "neg_0000.png")
        assert prepare_main(["--input", str(raw_dir), "--validate-only"]) != 0
        capsys.readouterr()
        assert (
            prepare_main(
                [
                    "--input",
                    str(raw_dir),
                    "--validate-only",
                    "--allow-unlabeled-negatives",
                ]
            )
            == 0
        )
        report = json.loads(capsys.readouterr().out)
        assert report["validated_frames"] == 1
        assert report["summary"]["total_frames"] == 1
        assert report["summary"]["positive_frames"] == 0
        assert report["summary"]["negative_frames"] == 1
        expected_classes = {
            "yellow_sponge",
            "blue_box",
            "yellow_box",
            "medicine_bag",
        }
        assert set(report["summary"]["class_frame_counts"].keys()) == expected_classes
        assert set(report["summary"]["class_box_counts"].keys()) == expected_classes


class TestStratifiedSplitting:
    """Verify deterministic stratified splits, multi-Item frames, and empty-belt negatives."""

    def _build_synthetic_dataset(self, root: Path, split_layout: bool = False):
        img_root = root / "images" if split_layout else root
        lbl_root = root / "labels" if split_layout else root

        # Matching X-AnyLabeling classes.txt should be accepted cleanly
        _write_label(
            lbl_root / "classes.txt",
            ["yellow_sponge", "blue_box", "yellow_box", "medicine_bag"],
        )

        # 5 frames per single Item Class (20 frames)
        for cls_id, cls_name in enumerate(
            ["yellow_sponge", "blue_box", "yellow_box", "medicine_bag"]
        ):
            for i in range(5):
                stem = f"{cls_name}_{i:02d}"
                _write_dummy_png(img_root / f"{stem}.png")
                _write_label(lbl_root / f"{stem}.txt", [f"{cls_id} 0.5 0.5 0.3 0.3"])

        # 4 multi-Item frames
        for i in range(4):
            stem = f"multi_{i:02d}"
            _write_dummy_png(img_root / f"{stem}.png")
            _write_label(
                lbl_root / f"{stem}.txt",
                [
                    "0 0.25 0.5 0.2 0.2",
                    "2 0.75 0.5 0.2 0.2",
                ],
            )

        # 5 empty-belt negative frames (empty .txt)
        for i in range(5):
            stem = f"empty_belt_{i:02d}"
            _write_dummy_png(img_root / f"{stem}.png")
            _write_label(lbl_root / f"{stem}.txt", [])

    def test_deterministic_stratified_split_preserves_all_classes_and_negatives(
        self, tmp_path
    ):
        from g1_perception_nodes.prepare_yolo_dataset import main as prepare_main

        raw_dir = tmp_path / "raw_split"
        self._build_synthetic_dataset(raw_dir, split_layout=True)

        out_a = tmp_path / "prepared_a"
        out_b = tmp_path / "prepared_b"
        for out_dir in (out_a, out_b):
            rc = prepare_main(
                [
                    "--input",
                    str(raw_dir),
                    "--output",
                    str(out_dir),
                    "--val-ratio",
                    "0.2",
                    "--seed",
                    "42",
                ]
            )
            assert rc == 0

        train_imgs_a = sorted(
            p.name for p in (out_a / "images" / "train").glob("*.png")
        )
        val_imgs_a = sorted(p.name for p in (out_a / "images" / "val").glob("*.png"))
        train_imgs_b = sorted(
            p.name for p in (out_b / "images" / "train").glob("*.png")
        )
        val_imgs_b = sorted(p.name for p in (out_b / "images" / "val").glob("*.png"))

        # Exact determinism across repeated runs
        assert train_imgs_a == train_imgs_b
        assert val_imgs_a == val_imgs_b

        # All 29 frames accounted for with zero overlap
        assert len(train_imgs_a) + len(val_imgs_a) == 29
        assert set(train_imgs_a).isdisjoint(set(val_imgs_a))

        # Every image has a paired .txt label (including empty-belt negatives)
        for split in ("train", "val"):
            img_stems = {p.stem for p in (out_a / "images" / split).glob("*.png")}
            lbl_stems = {p.stem for p in (out_a / "labels" / split).glob("*.txt")}
            assert img_stems == lbl_stems

        summary = json.loads((out_a / "split_summary.json").read_text(encoding="utf-8"))
        assert summary["seed"] == 42
        assert summary["val_ratio"] == pytest.approx(0.2)
        assert summary["splits"]["train"]["negative_frames"] >= 1
        assert summary["splits"]["val"]["negative_frames"] >= 1
        assert (
            summary["splits"]["train"]["negative_frames"]
            + summary["splits"]["val"]["negative_frames"]
            == 5
        )
        for cls_name in ["yellow_sponge", "blue_box", "yellow_box", "medicine_bag"]:
            assert summary["splits"]["train"]["class_frame_counts"][cls_name] >= 1
            assert summary["splits"]["val"]["class_frame_counts"][cls_name] >= 1

        manifest = yaml.safe_load((out_a / "dataset.yaml").read_text(encoding="utf-8"))
        assert manifest["nc"] == 4
        assert manifest["names"] == {
            0: "yellow_sponge",
            1: "blue_box",
            2: "yellow_box",
            3: "medicine_bag",
        }

    def test_requires_overwrite_for_non_empty_output_and_replaces_stale_files(
        self, tmp_path
    ):
        from g1_perception_nodes.prepare_yolo_dataset import main as prepare_main

        raw_dir = tmp_path / "raw_flat"
        self._build_synthetic_dataset(raw_dir, split_layout=False)

        out_dir = tmp_path / "prepared"
        assert prepare_main(["--input", str(raw_dir), "--output", str(out_dir)]) == 0
        stale_file = out_dir / "images" / "train" / "stale_old.png"
        _write_dummy_png(stale_file)

        # Without --overwrite, non-empty output fails fast
        assert prepare_main(["--input", str(raw_dir), "--output", str(out_dir)]) != 0
        assert stale_file.exists()

        # With --overwrite, stale files are cleaned before writing
        assert (
            prepare_main(
                ["--input", str(raw_dir), "--output", str(out_dir), "--overwrite"]
            )
            == 0
        )
        assert not stale_file.exists()

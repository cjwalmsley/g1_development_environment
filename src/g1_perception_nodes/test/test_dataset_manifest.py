"""Tests for the canonical four-Item Class dataset manifest and .gitignore rules."""

from pathlib import Path
import subprocess

import pytest
import yaml

from g1_perception_nodes.detector_backend import CANONICAL_ITEM_CLASSES

REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST_PATH = REPO_ROOT / "config" / "g1_items_dataset.yaml"


class TestCanonicalManifestFile:
    """Verify the checked-in canonical four-Item Class manifest."""

    def test_canonical_manifest_matches_detector_classes(self):
        assert MANIFEST_PATH.is_file()
        data = yaml.safe_load(MANIFEST_PATH.read_text(encoding="utf-8"))
        assert data["path"] == "datasets/g1_items/prepared"
        assert data["train"] == "images/train"
        assert data["val"] == "images/val"
        assert data["nc"] == 4
        assert data["names"] == {
            0: "yellow_sponge",
            1: "blue_box",
            2: "yellow_box",
            3: "medicine_bag",
        }
        assert tuple(data["names"][idx] for idx in range(4)) == CANONICAL_ITEM_CLASSES

    def test_load_and_write_item_class_manifest(self, tmp_path):
        from g1_perception_nodes.dataset_manifest import (
            load_item_class_manifest,
            write_dataset_manifest,
        )

        loaded = load_item_class_manifest(MANIFEST_PATH)
        assert loaded == {
            0: "yellow_sponge",
            1: "blue_box",
            2: "yellow_box",
            3: "medicine_bag",
        }

        out_manifest = tmp_path / "prepared" / "dataset.yaml"
        written = write_dataset_manifest(out_manifest, tmp_path / "prepared", loaded)
        assert written == out_manifest
        assert out_manifest.is_file()
        assert load_item_class_manifest(out_manifest) == loaded

        # Also accept list-style names in Ultralytics YAML manifests
        list_manifest = tmp_path / "list_manifest.yaml"
        list_manifest.write_text(
            yaml.safe_dump(
                {
                    "nc": 4,
                    "names": [
                        "yellow_sponge",
                        "blue_box",
                        "yellow_box",
                        "medicine_bag",
                    ],
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        assert load_item_class_manifest(list_manifest) == loaded

    @pytest.mark.parametrize(
        "bad_payload",
        [
            "just a string",
            {"nc": 4},
            {"nc": 3, "names": {0: "a", 1: "b"}},
            {"names": {1: "yellow_sponge", 2: "blue_box"}},
            {"names": {0: "yellow_sponge", 1: ""}},
            {"names": {0: "yellow_sponge", 1: "yellow_sponge"}},
            {"names": {"bad": "yellow_sponge"}},
            {"names": ["yellow_sponge", ""]},
            {"names": ["yellow_sponge", "yellow_sponge"]},
        ],
    )
    def test_load_item_class_manifest_rejects_invalid_schemas(
        self, tmp_path, bad_payload
    ):
        from g1_perception_nodes.dataset_manifest import load_item_class_manifest

        bad_path = tmp_path / "bad.yaml"
        bad_path.write_text(yaml.safe_dump(bad_payload), encoding="utf-8")
        with pytest.raises(ValueError):
            load_item_class_manifest(bad_path)


class TestGitignoreArtifacts:
    """Verify datasets, weight binaries, and training run outputs are gitignored."""

    @pytest.mark.parametrize(
        "ignored_rel_path",
        [
            "datasets/g1_items/raw/frame_0000.png",
            "datasets/g1_items/prepared/images/train/frame_0000.png",
            "runs/detect/g1_items_yolo26s/weights/best.pt",
            "models/yolo26s_items.pt",
            "models/yolo26s_items.onnx",
            "models/yolo26s_items.engine",
            "slurm-g1-yolo26s-items-12345.out",
            "slurm-g1-yolo26s-items-12345.err",
        ],
    )
    def test_datasets_weights_and_runs_are_ignored(self, ignored_rel_path):
        res = subprocess.run(
            [
                "git",
                "-c",
                f"safe.directory={REPO_ROOT}",
                "check-ignore",
                "-q",
                ignored_rel_path,
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"Expected {ignored_rel_path} to be gitignored"

    def test_canonical_manifest_is_not_ignored(self):
        res = subprocess.run(
            [
                "git",
                "-c",
                f"safe.directory={REPO_ROOT}",
                "check-ignore",
                "-q",
                "config/g1_items_dataset.yaml",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 1

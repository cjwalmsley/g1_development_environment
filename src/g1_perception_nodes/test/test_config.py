"""Tests for shared parameter specs, DetectorConfig invariants, and overrides."""

import pytest

from g1_perception_nodes.config import (
    PARAMETER_SPECS,
    DetectorConfig,
    parse_item_class_override,
)
from g1_perception_nodes.detector_backend import InferenceOptions


class TestParameterSpecs:
    """Verify single-source parameter specifications match expected defaults."""

    def test_parameter_specs_cover_all_eight_parameters(self):
        actual = {
            spec.name: (spec.value_type, spec.default, spec.launch_default)
            for spec in PARAMETER_SPECS
        }
        assert actual == {
            "model_path": (str, "", ""),
            "device": (str, "auto", "auto"),
            "conf_threshold": (float, 0.50, "0.50"),
            "iou_threshold": (float, 0.45, "0.45"),
            "imgsz": (int, 640, "640"),
            "max_fps": (float, 0.0, "0.0"),
            "publish_annotated_image": (bool, True, "true"),
            "item_class_names": (str, "", ""),
        }


class TestParseItemClassOverride:
    """Verify CSV and JSON-dict Item Class overrides and JSON-list rejection."""

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("", {}),
            ("   ", {}),
            ("yellow_sponge, blue_box", {0: "yellow_sponge", 1: "blue_box"}),
            ('{"0": "custom_sponge", "2": "custom_box"}', {0: "custom_sponge", 2: "custom_box"}),
        ],
    )
    def test_parses_empty_csv_and_json_dict(self, raw, expected):
        assert parse_item_class_override(raw) == expected

    def test_rejects_json_list_override(self):
        with pytest.raises(ValueError):
            parse_item_class_override('["list_sponge", "list_box"]')


class TestDetectorConfig:
    """Verify DetectorConfig construction, validation, updates, and options."""

    def test_from_values_builds_config_and_inference_options(self):
        cfg = DetectorConfig.from_values(
            {
                "model_path": "/models/yolo26s.pt",
                "device": "0",
                "conf_threshold": 0.65,
                "iou_threshold": 0.40,
                "imgsz": 320,
                "max_fps": 10.0,
                "publish_annotated_image": False,
                "item_class_names": '{"1": "custom_box"}',
            }
        )
        assert cfg.model_path == "/models/yolo26s.pt"
        assert cfg.item_class_override_map == {1: "custom_box"}
        assert cfg.inference_options() == InferenceOptions(
            conf_threshold=0.65,
            iou_threshold=0.40,
            imgsz=320,
            device="0",
        )

    @pytest.mark.parametrize(
        "bad_updates",
        [
            {"conf_threshold": -0.01},
            {"conf_threshold": 1.01},
            {"iou_threshold": -0.1},
            {"iou_threshold": 1.5},
            {"imgsz": 0},
            {"imgsz": -640},
            {"max_fps": -0.5},
        ],
    )
    def test_from_values_rejects_out_of_bounds_parameters(self, bad_updates):
        with pytest.raises(ValueError):
            DetectorConfig.from_values(bad_updates)

    def test_with_updates_updates_valid_fields_and_rejects_model_path_change(self):
        cfg = DetectorConfig.from_values({"model_path": "/models/a.pt"})
        updated = cfg.with_updates(
            {
                "conf_threshold": 0.75,
                "publish_annotated_image": False,
                "item_class_names": "sponge_a,box_b",
            }
        )
        assert updated.conf_threshold == pytest.approx(0.75)
        assert updated.publish_annotated_image is False
        assert updated.item_class_override_map == {0: "sponge_a", 1: "box_b"}

        with pytest.raises(ValueError):
            updated.with_updates({"model_path": "/models/b.pt"})

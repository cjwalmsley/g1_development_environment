"""Tests for yolo_detector.launch.py structure and argument defaults."""

import importlib.util
import os

import pytest

try:
    from launch.actions import DeclareLaunchArgument
    from launch_ros.actions import Node as LaunchNode
    from launch_ros.parameter_descriptions import ParameterValue

    _HAS_LAUNCH_ROS = True
except ImportError:
    _HAS_LAUNCH_ROS = False

_skip_reason = "ROS 2 launch / launch_ros not installed (run inside container)"


def _load_launch_module():
    launch_file = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "launch",
        "yolo_detector.launch.py",
    )
    spec = importlib.util.spec_from_file_location("yolo_detector_launch", launch_file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _unwrap_text(substitutions):
    if isinstance(substitutions, ParameterValue):
        return _unwrap_text(substitutions.value)
    if isinstance(substitutions, str):
        return substitutions
    if isinstance(substitutions, (list, tuple)):
        return "".join(getattr(part, "text", str(part)) for part in substitutions)
    return str(substitutions)


@pytest.mark.skipif(not _HAS_LAUNCH_ROS, reason=_skip_reason)
class TestYoloDetectorLaunch:
    """Validate the structure, arguments, and node parameters of yolo_detector.launch.py."""

    @pytest.fixture(autouse=True)
    def launch_desc(self):
        mod = _load_launch_module()
        self._ld = mod.generate_launch_description()

    def test_declares_all_eight_launch_arguments_with_expected_defaults(self):
        args = {
            e.name: _unwrap_text(e.default_value)
            for e in self._ld.entities
            if isinstance(e, DeclareLaunchArgument)
        }
        expected_defaults = {
            "model_path": "",
            "device": "auto",
            "conf_threshold": "0.50",
            "iou_threshold": "0.45",
            "imgsz": "640",
            "max_fps": "0.0",
            "publish_annotated_image": "true",
            "item_class_names": "",
        }
        for name, default in expected_defaults.items():
            assert name in args, f"Missing DeclareLaunchArgument '{name}'"
            assert args[name] == default, (
                f"{name}: expected '{default}', got '{args[name]}'"
            )

    def test_launch_contains_yolo_detector_node_with_all_parameters(self):
        nodes = [e for e in self._ld.entities if isinstance(e, LaunchNode)]
        assert len(nodes) == 1, f"Expected 1 Node action, got {len(nodes)}"

        node = nodes[0]
        pkg = getattr(node, "_Node__package", None) or getattr(
            node, "node_package", None
        )
        exe = getattr(node, "_Node__executable", None) or getattr(
            node, "node_executable", None
        )
        assert pkg == "g1_perception_nodes"
        assert exe == "yolo_detector_node"

        raw_params = getattr(node, "_Node__parameters", None) or []
        merged_params = {
            _unwrap_text(k): v
            for entry in raw_params
            if isinstance(entry, dict)
            for k, v in entry.items()
        }
        expected_keys = {
            "model_path",
            "device",
            "conf_threshold",
            "iou_threshold",
            "imgsz",
            "max_fps",
            "publish_annotated_image",
            "item_class_names",
        }
        assert expected_keys.issubset(set(merged_params.keys()))
        assert isinstance(merged_params["device"], ParameterValue)
        assert merged_params["device"].value_type is str
        assert isinstance(merged_params["conf_threshold"], ParameterValue)
        assert merged_params["conf_threshold"].value_type is float
        assert isinstance(merged_params["imgsz"], ParameterValue)
        assert merged_params["imgsz"].value_type is int
        assert isinstance(merged_params["publish_annotated_image"], ParameterValue)
        assert merged_params["publish_annotated_image"].value_type is bool

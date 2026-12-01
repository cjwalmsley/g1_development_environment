"""Tests for record_workstation.launch.py and bag output path resolution."""

import importlib.util
import os

import pytest

try:
    from launch.actions import DeclareLaunchArgument, ExecuteProcess, TimerAction
    from launch.events import Shutdown
    from launch_ros.actions import Node as LaunchNode

    _HAS_LAUNCH_ROS = True
except ImportError:
    _HAS_LAUNCH_ROS = False

_skip_reason = "ROS 2 launch / launch_ros not installed (run inside container)"

EXPECTED_TOPICS = {
    "/livox/lidar",
    "/livox/imu",
    "/camera/d435/color/image_raw",
    "/camera/d435/color/camera_info",
    "/camera/d435/aligned_depth_to_color/image_raw",
    "/camera/d435/aligned_depth_to_color/camera_info",
    "/camera/d435/depth/image_rect_raw",
    "/camera/d435/depth/camera_info",
    "/joint_states",
    "/tf",
    "/tf_static",
}


def _load_launch_module():
    launch_file = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "launch",
        "record_workstation.launch.py",
    )
    spec = importlib.util.spec_from_file_location("record_workstation_launch", launch_file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _unwrap_text(substitutions):
    if isinstance(substitutions, str):
        return substitutions
    if isinstance(substitutions, (list, tuple)):
        return "".join(getattr(part, "text", str(part)) for part in substitutions)
    return str(substitutions)


@pytest.mark.skipif(not _HAS_LAUNCH_ROS, reason=_skip_reason)
class TestRecordWorkstationLaunch:
    """Validate the structure and defaults of record_workstation.launch.py."""

    @pytest.fixture(autouse=True)
    def launch_desc(self):
        mod = _load_launch_module()
        self._ld = mod.generate_launch_description()

    def test_required_launch_arguments_and_defaults(self):
        args = {
            e.name: _unwrap_text(e.default_value)
            for e in self._ld.entities
            if isinstance(e, DeclareLaunchArgument)
        }
        expected_defaults = {
            "scene_name": "workstation",
            "mode": "static",
            "item_name": "item",
            "duration_sec": "10.0",
            "output_root": "/workspace/captures",
            "bag_path": "",
            "lidar_frame_id": "mid360_link",
        }
        for name, default in expected_defaults.items():
            assert name in args, f"Missing DeclareLaunchArgument '{name}'"
            assert args[name] == default, f"{name}: expected '{default}', got '{args[name]}'"

    def test_bag_record_process_records_all_required_topics(self):
        procs = [
            e
            for e in self._ld.entities
            if isinstance(e, ExecuteProcess) and not isinstance(e, LaunchNode)
        ]
        assert len(procs) == 1, f"Expected 1 ExecuteProcess, got {len(procs)}"

        cmd_parts = [_unwrap_text(part) for part in procs[0].cmd]
        assert cmd_parts[:4] == ["ros2", "bag", "record", "-o"]
        recorded_topics = set(cmd_parts[5:])
        missing = EXPECTED_TOPICS - recorded_topics
        assert not missing, f"Missing topics in ros2 bag record: {sorted(missing)}"

    def test_timer_action_emits_shutdown_after_duration(self):
        timers = [e for e in self._ld.entities if isinstance(e, TimerAction)]
        assert len(timers) == 1, f"Expected 1 TimerAction, got {len(timers)}"
        timer = timers[0]

        period_names = [getattr(part, "variable_name", None) for part in timer.period]
        assert any(
            name and any(getattr(sub, "text", "") == "duration_sec" for sub in name)
            for name in period_names
        ), "TimerAction period should reference duration_sec LaunchConfiguration"

        shutdown_events = [
            act for act in timer.actions if isinstance(getattr(act, "event", None), Shutdown)
        ]
        assert len(shutdown_events) == 1, "TimerAction should emit a Shutdown event"

    def test_conditional_lidar_frame_static_transform_publisher(self):
        nodes = [e for e in self._ld.entities if isinstance(e, LaunchNode)]
        tf_nodes = [
            n
            for n in nodes
            if getattr(n, "node_package", None) == "tf2_ros"
            and getattr(n, "node_executable", None) == "static_transform_publisher"
        ]
        assert len(tf_nodes) == 1, "Expected one conditional static_transform_publisher"
        node = tf_nodes[0]
        assert node.condition is not None, "static_transform_publisher must be conditional"

        raw_args = getattr(node, "_Node__arguments", None) or getattr(node, "_arguments", [])
        arg_texts = [_unwrap_text(a) for a in raw_args]
        assert "--frame-id" in arg_texts
        assert "mid360_link" in arg_texts
        assert "--child-frame-id" in arg_texts

    def test_resolve_bag_output_path_modes(self):
        from g1_scene_capture.bundle_contract import resolve_bag_output_path

        static_path = resolve_bag_output_path(
            "/workspace/captures", "cell_a", "static", "item", "", timestamp="20261201_120000"
        )
        assert static_path == "/workspace/captures/cell_a/bags/static_20261201_120000"

        item_path = resolve_bag_output_path(
            "/workspace/captures", "cell_a", "item", "bread_roll", "", timestamp="20261201_120500"
        )
        assert item_path == "/workspace/captures/cell_a/bags/item_bread_roll_20261201_120500"

        explicit = resolve_bag_output_path(
            "/workspace/captures", "cell_a", "static", "item", "/tmp/custom_bag"
        )
        assert explicit == "/tmp/custom_bag"

        with pytest.raises(ValueError, match="mode"):
            resolve_bag_output_path("/workspace/captures", "cell_a", "bogus", "item", "")

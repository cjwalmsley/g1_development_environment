"""Tests for the g1_sim_visualisation launch file structure.

These tests invoke ``generate_launch_description()`` and inspect the returned
action graph to verify it declares the expected nodes with the correct
configuration.  They require the ``g1_description`` package to be installed
(available inside the Docker container's Unitree underlay).
"""

import importlib.util
import os

import pytest

try:
    from ament_index_python.packages import get_package_share_directory

    _HAS_G1_DESCRIPTION = True
    try:
        get_package_share_directory("g1_description")
    except Exception:
        _HAS_G1_DESCRIPTION = False
except ImportError:
    _HAS_G1_DESCRIPTION = False

_skip_reason = (
    "g1_description package not installed — "
    "launch tests require the Unitree underlay (run inside container)"
)


@pytest.mark.skipif(not _HAS_G1_DESCRIPTION, reason=_skip_reason)
class TestLaunchDescription:
    """Validate the structure of g1_sim_visualisation.launch.py."""

    @pytest.fixture(autouse=True)
    def launch_desc(self):
        launch_file = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "launch",
            "g1_sim_visualisation.launch.py",
        )
        spec = importlib.util.spec_from_file_location(
            "g1_sim_visualisation_launch", launch_file
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self._ld = mod.generate_launch_description()

    def _get_node_actions(self):
        """Extract Node actions from the launch description (including timers)."""
        from launch.actions import TimerAction
        from launch_ros.actions import Node as LaunchNode

        nodes = []
        for entity in self._ld.entities:
            if isinstance(entity, LaunchNode):
                nodes.append(entity)
            elif isinstance(entity, TimerAction):
                for sub_action in entity.actions:
                    if isinstance(sub_action, LaunchNode):
                        nodes.append(sub_action)
        return nodes

    def test_launch_description_returns_four_nodes(self):
        nodes = self._get_node_actions()
        assert len(nodes) == 4, f"Expected 4 nodes, got {len(nodes)}"

    def test_robot_state_publisher_present(self):
        nodes = self._get_node_actions()
        rsp = [
            n
            for n in nodes
            if getattr(n, "_Node__package", None) == "robot_state_publisher"
            or getattr(n, "_package", None) == "robot_state_publisher"
        ]
        assert len(rsp) == 1, "Expected exactly one robot_state_publisher node"

    def test_telemetry_listener_present(self):
        nodes = self._get_node_actions()
        listeners = [
            n
            for n in nodes
            if getattr(n, "_Node__package", None) == "g1_cognitive_nodes"
            or getattr(n, "_package", None) == "g1_cognitive_nodes"
        ]
        assert len(listeners) == 1, "Expected exactly one g1_telemetry_listener node"

    def test_livox_driver_present(self):
        nodes = self._get_node_actions()
        livox = [
            n
            for n in nodes
            if getattr(n, "_Node__package", None) == "livox_ros_driver2"
            or getattr(n, "_package", None) == "livox_ros_driver2"
        ]
        assert len(livox) == 1, "Expected exactly one livox_ros_driver2 node"

        def _unwrap(val):
            if isinstance(val, tuple):
                text = "".join(getattr(part, "text", str(part)) for part in val)
                return text.removesuffix("\n...\n")
            return val

        raw_params = getattr(livox[0], "_Node__parameters", None) or []
        merged_params = {
            _unwrap(k): _unwrap(v)
            for entry in raw_params
            if isinstance(entry, dict)
            for k, v in entry.items()
        }

        assert merged_params.get("xfer_format") == 0
        assert merged_params.get("frame_id") == "mid360_link"

    def test_enable_livox_defaults_to_false(self):
        from launch.actions import DeclareLaunchArgument

        args = [
            e
            for e in self._ld.entities
            if isinstance(e, DeclareLaunchArgument) and e.name == "enable_livox"
        ]
        assert len(args) == 1, "Expected enable_livox launch argument"
        default_text = "".join(
            getattr(part, "text", str(part)) for part in args[0].default_value
        )
        assert default_text == "false"

    def test_rviz2_present(self):
        nodes = self._get_node_actions()
        rviz = [
            n
            for n in nodes
            if getattr(n, "_Node__package", None) == "rviz2"
            or getattr(n, "_package", None) == "rviz2"
        ]
        assert len(rviz) == 1, "Expected exactly one rviz2 node"

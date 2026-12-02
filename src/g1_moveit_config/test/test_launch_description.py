"""Tests for g1_moveit.launch.py, MoveItConfigsBuilder, and moveit.rviz."""

import importlib.util
import os

import pytest
import yaml

try:
    from ament_index_python.packages import get_package_share_directory
    from launch import LaunchContext
    from launch.actions import DeclareLaunchArgument
    from launch_ros.actions import Node as LaunchNode
    from moveit_configs_utils import MoveItConfigsBuilder

    get_package_share_directory("g1_description")
    get_package_share_directory("g1_moveit_config")
    _HAS_DEPS = True
except Exception:
    _HAS_DEPS = False

_skip_reason = (
    "g1_description / g1_moveit_config / moveit_configs_utils not available "
    "(run inside container after colcon build)"
)

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(PKG_DIR, "config")
LAUNCH_FILE = os.path.join(PKG_DIR, "launch", "g1_moveit.launch.py")


def _unwrap_text(substitutions):
    """Extract string representation from launch substitutions."""
    if isinstance(substitutions, str):
        return substitutions
    if isinstance(substitutions, (list, tuple)):
        return "".join(getattr(part, "text", str(part)) for part in substitutions)
    return str(substitutions)


def _node_attr(node, attr):
    """Read a Node attribute across ROS 2 Humble launch_ros internals."""
    for candidate in (f"node_{attr}", f"_Node__{attr}", f"_{attr}", attr):
        val = getattr(node, candidate, None)
        if val is not None:
            return val
    return None


def _load_launch_module():
    """Import g1_moveit.launch.py directly from the package source tree."""
    assert os.path.isfile(LAUNCH_FILE), f"Missing launch file: {LAUNCH_FILE}"
    spec = importlib.util.spec_from_file_location("g1_moveit_launch", LAUNCH_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(not _HAS_DEPS, reason=_skip_reason)
class TestMoveItLaunchAndRviz:
    """Validate moveit.rviz, MoveItConfigsBuilder, and g1_moveit.launch.py."""

    def test_moveit_rviz_config(self):
        rviz_path = os.path.join(CONFIG_DIR, "moveit.rviz")
        assert os.path.isfile(rviz_path), f"Missing RViz config: {rviz_path}"
        with open(rviz_path, "r") as handle:
            rviz = yaml.safe_load(handle)

        vis_mgr = rviz["Visualization Manager"]
        assert vis_mgr["Global Options"]["Fixed Frame"] == "world"

        mp_displays = [
            d
            for d in vis_mgr["Displays"]
            if d.get("Class") == "moveit_rviz_plugin/MotionPlanning"
        ]
        assert len(mp_displays) == 1, "Expected one MotionPlanning display"
        mp = mp_displays[0]
        assert mp["Enabled"] is True
        assert mp["Planning Scene Topic"] == "monitored_planning_scene"
        assert mp["Robot Description"] == "robot_description"

    def test_moveit_configs_builder_loads_cleanly(self):
        cfg = (
            MoveItConfigsBuilder("g1", package_name="g1_moveit_config")
            .robot_description(file_path="config/g1.urdf.xacro")
            .robot_description_semantic(file_path="config/g1.srdf")
            .robot_description_kinematics(file_path="config/kinematics.yaml")
            .joint_limits(file_path="config/joint_limits.yaml")
            .planning_pipelines(pipelines=["ompl"], default_planning_pipeline="ompl")
            .trajectory_execution(file_path="config/moveit_controllers.yaml")
            .to_moveit_configs()
        )
        assert "robot_description" in cfg.robot_description
        assert "robot_description_semantic" in cfg.robot_description_semantic
        assert "robot_description_kinematics" in cfg.robot_description_kinematics
        assert cfg.planning_pipelines["default_planning_pipeline"] == "ompl"
        assert "moveit_simple_controller_manager" in cfg.trajectory_execution
        assert "robot_description_planning" in cfg.joint_limits

    def test_launch_arguments_and_defaults(self):
        ld = _load_launch_module().generate_launch_description()
        args = {
            e.name: _unwrap_text(e.default_value)
            for e in ld.entities
            if isinstance(e, DeclareLaunchArgument)
        }
        assert args["use_rviz"] == "true"
        assert args["use_fake_controllers"] == "true"
        assert args["allow_trajectory_execution"] == "true"
        assert args["scene"] == ""
        assert args["scenes_root"] == "/workspace/captures"
        assert args["rviz_config"].endswith("config/moveit.rviz")

    def test_launch_nodes_and_scene_loader_hook(self):
        ld = _load_launch_module().generate_launch_description()
        nodes = [e for e in ld.entities if isinstance(e, LaunchNode)]

        by_pkg_exec = {}
        for n in nodes:
            pkg = _node_attr(n, "package")
            exe = _node_attr(n, "executable")
            by_pkg_exec.setdefault((pkg, exe), []).append(n)

        assert (
            len(by_pkg_exec.get(("robot_state_publisher", "robot_state_publisher"), []))
            == 1
        )
        assert len(by_pkg_exec.get(("moveit_ros_move_group", "move_group"), [])) == 1

        rviz_nodes = by_pkg_exec.get(("rviz2", "rviz2"), [])
        assert len(rviz_nodes) == 1
        assert rviz_nodes[0].condition is not None
        rviz_args = [
            _unwrap_text(a) for a in (_node_attr(rviz_nodes[0], "arguments") or [])
        ]
        assert "-d" in rviz_args

        ros2_ctrl_nodes = by_pkg_exec.get(
            ("controller_manager", "ros2_control_node"), []
        )
        assert len(ros2_ctrl_nodes) == 1
        assert ros2_ctrl_nodes[0].condition is not None

        spawners = by_pkg_exec.get(("controller_manager", "spawner"), [])
        spawned_names = {
            _unwrap_text(a)
            for s in spawners
            for a in (_node_attr(s, "arguments") or [])
        }
        assert spawned_names == {
            "joint_state_broadcaster",
            "waist_controller",
            "left_arm_controller",
            "right_arm_controller",
            "left_hand_controller",
            "right_hand_controller",
        }
        for s in spawners:
            assert s.condition is not None

        tf_nodes = by_pkg_exec.get(("tf2_ros", "static_transform_publisher"), [])
        assert len(tf_nodes) == 1
        assert tf_nodes[0].condition is not None
        tf_args = [
            _unwrap_text(a) for a in (_node_attr(tf_nodes[0], "arguments") or [])
        ]
        assert "0.793" in tf_args
        assert "world" in tf_args
        assert "pelvis" in tf_args

        scene_nodes = by_pkg_exec.get(("g1_scene_capture", "planning_scene_loader"), [])
        assert len(scene_nodes) == 1
        assert scene_nodes[0].condition is not None
        raw_params = _node_attr(scene_nodes[0], "parameters") or []
        param_keys = {
            _unwrap_text(k)
            for entry in raw_params
            if isinstance(entry, dict)
            for k in entry.keys()
        }
        assert {"scene", "scenes_root"} <= param_keys

    def test_launch_conditions_evaluate_cleanly(self):
        ld = _load_launch_module().generate_launch_description()
        nodes = [e for e in ld.entities if isinstance(e, LaunchNode)]
        tf_node = next(
            n for n in nodes if _node_attr(n, "package") == "tf2_ros"
        )
        loader_node = next(
            n for n in nodes if _node_attr(n, "package") == "g1_scene_capture"
        )
        rviz_node = next(n for n in nodes if _node_attr(n, "package") == "rviz2")
        ctrl_node = next(
            n
            for n in nodes
            if _node_attr(n, "executable") == "ros2_control_node"
        )

        ctx_default = LaunchContext()
        ctx_default.launch_configurations.update(
            {
                "scene": "",
                "use_rviz": "true",
                "use_fake_controllers": "true",
            }
        )
        assert tf_node.condition.evaluate(ctx_default) is True
        assert loader_node.condition.evaluate(ctx_default) is False
        assert rviz_node.condition.evaluate(ctx_default) is True
        assert ctrl_node.condition.evaluate(ctx_default) is True

        ctx_scene = LaunchContext()
        ctx_scene.launch_configurations.update(
            {
                "scene": "conveyor_cell",
                "use_rviz": "false",
                "use_fake_controllers": "false",
            }
        )
        assert tf_node.condition.evaluate(ctx_scene) is False
        assert loader_node.condition.evaluate(ctx_scene) is True
        assert rviz_node.condition.evaluate(ctx_scene) is False
        assert ctrl_node.condition.evaluate(ctx_scene) is False

    def test_allow_trajectory_execution_decoupled_from_fake_controllers(self):
        ld = _load_launch_module().generate_launch_description()
        nodes = [e for e in ld.entities if isinstance(e, LaunchNode)]
        move_group_node = next(
            n for n in nodes if _node_attr(n, "package") == "moveit_ros_move_group"
        )
        raw_params = _node_attr(move_group_node, "parameters") or []
        exec_param = None
        for entry in raw_params:
            if not isinstance(entry, dict):
                continue
            for key, val in entry.items():
                if _unwrap_text(key) == "allow_trajectory_execution":
                    exec_param = val
                    break
        assert exec_param is not None, "Missing allow_trajectory_execution parameter"

        def eval_param(ctx):
            parts = exec_param if isinstance(exec_param, (list, tuple)) else [exec_param]
            return "".join(
                p.perform(ctx) if hasattr(p, "perform") else str(p) for p in parts
            )

        ctx_real = LaunchContext()
        ctx_real.launch_configurations.update(
            {"use_fake_controllers": "false", "allow_trajectory_execution": "true"}
        )
        assert eval_param(ctx_real) == "true"

        ctx_plan_only = LaunchContext()
        ctx_plan_only.launch_configurations.update(
            {"use_fake_controllers": "true", "allow_trajectory_execution": "false"}
        )
        assert eval_param(ctx_plan_only) == "false"

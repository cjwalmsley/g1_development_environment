"""Tests for g1_moveit.launch.py, MoveItConfigsBuilder, and moveit.rviz."""

import importlib.util
import os
import xml.etree.ElementTree as ET

import pytest
import yaml

try:
    from ament_index_python.packages import get_package_share_directory
    from launch import LaunchContext
    from launch.actions import (
        DeclareLaunchArgument,
        SetEnvironmentVariable,
        UnsetEnvironmentVariable,
    )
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
        assert len(spawners) == 1
        spawned_args = [
            _unwrap_text(a) for a in (_node_attr(spawners[0], "arguments") or [])
        ]
        assert spawned_args == [
            "joint_state_broadcaster",
            "waist_controller",
            "left_arm_controller",
            "right_arm_controller",
            "left_hand_controller",
            "right_hand_controller",
        ]
        assert spawners[0].condition is not None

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
        spawner_node = next(
            n for n in nodes if _node_attr(n, "executable") == "spawner"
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
        assert spawner_node.condition.evaluate(ctx_default) is True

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
        assert spawner_node.condition.evaluate(ctx_scene) is False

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

    def test_offline_cyclonedds_interface_falls_back_to_localhost(
        self, tmp_path, monkeypatch
    ):
        xml_path = tmp_path / "cyclonedds_offline.xml"
        xml_path.write_text(
            '<?xml version="1.0" encoding="UTF-8" ?>\n'
            '<CycloneDDS xmlns="https://cdds.io/config">\n'
            '  <Domain id="any">\n'
            "    <General><Interfaces>\n"
            '      <NetworkInterface name="g1_missing_nic0"/>\n'
            "    </Interfaces></General>\n"
            "    <Discovery><Peers>\n"
            '      <Peer address="192.168.123.161"/>\n'
            "    </Peers></Discovery>\n"
            "  </Domain>\n"
            "</CycloneDDS>\n"
        )
        monkeypatch.setenv("CYCLONEDDS_URI", f"file://{xml_path}")
        monkeypatch.delenv("ROS_LOCALHOST_ONLY", raising=False)

        ld = _load_launch_module().generate_launch_description()
        unset_names = [
            _unwrap_text(e.name)
            for e in ld.entities
            if isinstance(e, UnsetEnvironmentVariable)
        ]
        set_vars = {
            _unwrap_text(e.name): _unwrap_text(e.value)
            for e in ld.entities
            if isinstance(e, SetEnvironmentVariable)
        }
        assert "CYCLONEDDS_URI" in unset_names
        assert set_vars.get("ROS_LOCALHOST_ONLY") == "1"

    def _write_cyclonedds_xml(self, path, interfaces, peers):
        iface_xml = "\n".join(
            f'      <NetworkInterface name="{iface}"/>' for iface in interfaces
        )
        peer_xml = "\n".join(f'      <Peer address="{peer}"/>' for peer in peers)
        path.write_text(
            '<?xml version="1.0" encoding="UTF-8" ?>\n'
            '<CycloneDDS xmlns="https://cdds.io/config">\n'
            '  <Domain id="any">\n'
            f"    <General><Interfaces>\n{iface_xml}\n    </Interfaces></General>\n"
            f"    <Discovery><Peers>\n{peer_xml}\n    </Peers></Discovery>\n"
            "  </Domain>\n"
            "</CycloneDDS>\n"
        )

    def _install_stub_ping(self, tmp_path, monkeypatch, exit_code):
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir(exist_ok=True)
        log_path = tmp_path / "ping_calls.log"
        ping_script = bin_dir / "ping"
        ping_script.write_text(
            "#!/usr/bin/env bash\n"
            f'printf "%s\\n" "$*" >> "{log_path}"\n'
            f"exit {exit_code}\n"
        )
        ping_script.chmod(0o755)
        monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ.get('PATH', '')}")
        return log_path

    def _env_actions_by_type(self, ld):
        unset_names = [
            _unwrap_text(e.name)
            for e in ld.entities
            if isinstance(e, UnsetEnvironmentVariable)
        ]
        set_vars = {
            _unwrap_text(e.name): _unwrap_text(e.value)
            for e in ld.entities
            if isinstance(e, SetEnvironmentVariable)
        }
        return unset_names, set_vars

    def test_online_interface_with_unreachable_peer_falls_back_to_localhost(
        self, tmp_path, monkeypatch
    ):
        xml_path = tmp_path / "cyclonedds_unreachable.xml"
        self._write_cyclonedds_xml(xml_path, ["lo"], ["127.0.0.1", "192.0.2.1"])
        ping_log = self._install_stub_ping(tmp_path, monkeypatch, exit_code=1)
        monkeypatch.setenv("CYCLONEDDS_URI", f"file://{xml_path}")
        monkeypatch.delenv("ROS_LOCALHOST_ONLY", raising=False)

        ld = _load_launch_module().generate_launch_description()
        unset_names, set_vars = self._env_actions_by_type(ld)

        assert "CYCLONEDDS_URI" in unset_names
        assert set_vars.get("ROS_LOCALHOST_ONLY") == "1"
        logged = ping_log.read_text() if ping_log.exists() else ""
        assert "192.0.2.1" in logged
        assert "127.0.0.1" not in logged

    def test_offline_interface_skips_peer_ping_check(self, tmp_path, monkeypatch):
        xml_path = tmp_path / "cyclonedds_down.xml"
        self._write_cyclonedds_xml(
            xml_path, ["g1_missing_nic0"], ["192.168.123.161"]
        )
        ping_log = self._install_stub_ping(tmp_path, monkeypatch, exit_code=0)
        monkeypatch.setenv("CYCLONEDDS_URI", f"file://{xml_path}")
        monkeypatch.delenv("ROS_LOCALHOST_ONLY", raising=False)

        ld = _load_launch_module().generate_launch_description()
        unset_names, set_vars = self._env_actions_by_type(ld)

        assert "CYCLONEDDS_URI" in unset_names
        assert set_vars.get("ROS_LOCALHOST_ONLY") == "1"
        assert not ping_log.exists() or ping_log.read_text() == ""

    def test_online_interface_and_reachable_peer_keeps_cyclonedds_uri(
        self, tmp_path, monkeypatch
    ):
        xml_path = tmp_path / "cyclonedds_online.xml"
        self._write_cyclonedds_xml(
            xml_path, ["lo"], ["127.0.0.1", "192.168.123.161"]
        )
        ping_log = self._install_stub_ping(tmp_path, monkeypatch, exit_code=0)
        monkeypatch.setenv("CYCLONEDDS_URI", f"file://{xml_path}")
        monkeypatch.delenv("ROS_LOCALHOST_ONLY", raising=False)

        ld = _load_launch_module().generate_launch_description()
        unset_names, set_vars = self._env_actions_by_type(ld)

        assert "CYCLONEDDS_URI" not in unset_names
        assert "ROS_LOCALHOST_ONLY" not in set_vars
        assert "192.168.123.161" in ping_log.read_text()

    def test_unset_cyclonedds_uri_leaves_environment_untouched(self, monkeypatch):
        monkeypatch.delenv("CYCLONEDDS_URI", raising=False)
        monkeypatch.delenv("ROS_LOCALHOST_ONLY", raising=False)

        ld = _load_launch_module().generate_launch_description()
        unset_names, set_vars = self._env_actions_by_type(ld)

        assert "CYCLONEDDS_URI" not in unset_names
        assert "ROS_LOCALHOST_ONLY" not in set_vars

    def test_ros_humble_default_localhost_zero_is_switched_to_one_on_fallback(
        self, tmp_path, monkeypatch
    ):
        xml_path = tmp_path / "cyclonedds_override.xml"
        self._write_cyclonedds_xml(
            xml_path, ["g1_missing_nic0"], ["192.168.123.161"]
        )
        monkeypatch.setenv("CYCLONEDDS_URI", f"file://{xml_path}")
        monkeypatch.setenv("ROS_LOCALHOST_ONLY", "0")

        ld = _load_launch_module().generate_launch_description()
        unset_names, set_vars = self._env_actions_by_type(ld)

        assert "CYCLONEDDS_URI" in unset_names
        assert set_vars.get("ROS_LOCALHOST_ONLY") == "1"

    def test_scene_standing_joints_populate_robot_description_initial_values(
        self, tmp_path
    ):
        pose_dir = tmp_path / "cell_pose" / "moveit"
        pose_dir.mkdir(parents=True)
        (pose_dir / "scene.yaml").write_text(
            yaml.safe_dump(
                {
                    "schema_version": 1,
                    "scene_name": "cell_pose",
                    "frame_id": "world",
                    "robot_root_frame": "pelvis",
                    "T_world_pelvis": [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.76],
                        [0.0, 0.0, 0.0, 1.0],
                    ],
                    "standing_joints": {
                        "left_knee_joint": 0.41,
                        "right_knee_joint": 0.45,
                        "left_elbow_joint": 1.23,
                        "right_elbow_joint": 1.29,
                    },
                    "primitives": [],
                    "meshes": [],
                },
                sort_keys=False,
            )
        )

        legacy_dir = tmp_path / "cell_legacy" / "moveit"
        legacy_dir.mkdir(parents=True)
        (legacy_dir / "scene.yaml").write_text(
            yaml.safe_dump(
                {
                    "schema_version": 1,
                    "scene_name": "cell_legacy",
                    "frame_id": "world",
                    "robot_root_frame": "pelvis",
                    "T_world_pelvis": [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.76],
                        [0.0, 0.0, 0.0, 1.0],
                    ],
                    "primitives": [],
                    "meshes": [],
                },
                sort_keys=False,
            )
        )

        def eval_initial_values(launch_configs):
            ld = _load_launch_module().generate_launch_description()
            nodes = [e for e in ld.entities if isinstance(e, LaunchNode)]
            rsp_node = next(
                n for n in nodes if _node_attr(n, "package") == "robot_state_publisher"
            )
            raw_params = _node_attr(rsp_node, "parameters") or []
            ctx = LaunchContext()
            ctx.launch_configurations.update(launch_configs)
            urdf_xml = None
            for entry in raw_params:
                if not isinstance(entry, dict):
                    continue
                for key, val in entry.items():
                    if _unwrap_text(key) == "robot_description":
                        urdf_xml = (
                            val.evaluate(ctx) if hasattr(val, "evaluate") else val
                        )
                        break
            assert isinstance(urdf_xml, str) and "<ros2_control" in urdf_xml
            root = ET.fromstring(urdf_xml)
            ros2_ctrl = root.find("ros2_control")
            assert ros2_ctrl is not None
            initial_vals = {}
            for j in ros2_ctrl.findall("joint"):
                for si in j.findall("state_interface"):
                    if si.attrib.get("name") == "position":
                        param = si.find("param[@name='initial_value']")
                        if param is not None and param.text is not None:
                            initial_vals[j.attrib["name"]] = float(param.text)
            return initial_vals

        scene_vals = eval_initial_values(
            {"scene": "cell_pose", "scenes_root": str(tmp_path)}
        )
        assert scene_vals["left_knee_joint"] == pytest.approx(0.41)
        assert scene_vals["right_knee_joint"] == pytest.approx(0.45)
        assert scene_vals["left_elbow_joint"] == pytest.approx(1.23)
        assert scene_vals["right_elbow_joint"] == pytest.approx(1.29)
        assert scene_vals["left_shoulder_roll_joint"] == pytest.approx(0.3)
        assert scene_vals["waist_yaw_joint"] == pytest.approx(0.0)

        default_vals = eval_initial_values({"scene": "", "scenes_root": str(tmp_path)})
        assert default_vals["left_elbow_joint"] == pytest.approx(1.25)
        assert default_vals["right_elbow_joint"] == pytest.approx(1.25)
        assert default_vals["left_knee_joint"] == pytest.approx(0.0)

        legacy_vals = eval_initial_values(
            {"scene": "cell_legacy", "scenes_root": str(tmp_path)}
        )
        assert legacy_vals["left_elbow_joint"] == pytest.approx(1.25)
        assert legacy_vals["left_knee_joint"] == pytest.approx(0.0)

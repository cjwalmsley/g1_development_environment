"""Tests validating the G1 SRDF, kinematics, limits, OMPL, and controllers."""

import os
import subprocess
import xml.etree.ElementTree as ET

import pytest
import yaml

try:
    from ament_index_python.packages import get_package_share_directory
    from srdfdom.srdf import SRDF

    _URDF_PATH = os.path.join(
        get_package_share_directory("g1_description"),
        "g1_29dof_with_hand_rev_1_0.urdf",
    )
    _HAS_DEPS = os.path.isfile(_URDF_PATH)
except Exception:
    _URDF_PATH = ""
    _HAS_DEPS = False

_skip_reason = (
    "g1_description / srdfdom not installed — "
    "SRDF validation tests require the ROS 2 Humble container"
)

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(PKG_DIR, "config")
SRDF_PATH = os.path.join(CONFIG_DIR, "g1.srdf")

EXPECTED_GROUP_JOINTS = {
    "waist": [
        "waist_yaw_joint",
        "waist_roll_joint",
        "waist_pitch_joint",
    ],
    "left_arm": [
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_roll_joint",
        "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
    ],
    "right_arm": [
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
        "right_wrist_roll_joint",
        "right_wrist_pitch_joint",
        "right_wrist_yaw_joint",
    ],
    "left_hand": [
        "left_hand_thumb_0_joint",
        "left_hand_thumb_1_joint",
        "left_hand_thumb_2_joint",
        "left_hand_middle_0_joint",
        "left_hand_middle_1_joint",
        "left_hand_index_0_joint",
        "left_hand_index_1_joint",
    ],
    "right_hand": [
        "right_hand_thumb_0_joint",
        "right_hand_thumb_1_joint",
        "right_hand_thumb_2_joint",
        "right_hand_middle_0_joint",
        "right_hand_middle_1_joint",
        "right_hand_index_0_joint",
        "right_hand_index_1_joint",
    ],
}
EXPECTED_GROUP_JOINTS["upper_body"] = (
    EXPECTED_GROUP_JOINTS["waist"]
    + EXPECTED_GROUP_JOINTS["left_arm"]
    + EXPECTED_GROUP_JOINTS["right_arm"]
)


def _parse_urdf():
    """Return URDF robot name, links, joints, and child->(joint, parent) map."""
    root = ET.parse(_URDF_PATH).getroot()
    robot_name = root.attrib["name"]
    links = {}
    for link in root.findall("link"):
        name = link.attrib["name"]
        links[name] = {
            "has_collision": link.find("collision") is not None,
        }

    joints = {}
    parent_by_child = {}
    for joint in root.findall("joint"):
        name = joint.attrib["name"]
        jtype = joint.attrib["type"]
        parent = joint.find("parent").attrib["link"]
        child = joint.find("child").attrib["link"]
        limit_el = joint.find("limit")
        limits = None
        if limit_el is not None:
            limits = {
                "lower": float(limit_el.attrib["lower"]),
                "upper": float(limit_el.attrib["upper"]),
                "velocity": float(limit_el.attrib["velocity"]),
            }
        joints[name] = {
            "type": jtype,
            "parent": parent,
            "child": child,
            "limits": limits,
        }
        parent_by_child[child] = (name, parent)
    return robot_name, links, joints, parent_by_child


def _resolve_chain(base_link, tip_link, parent_by_child, joints):
    """Resolve links and active revolute joints along a URDF chain."""
    chain_links = [tip_link]
    chain_active_joints = []
    cur = tip_link
    while cur != base_link:
        assert cur in parent_by_child, (
            f"Broken chain: {tip_link} does not descend from {base_link}"
        )
        jname, parent = parent_by_child[cur]
        if joints[jname]["type"] != "fixed":
            chain_active_joints.append(jname)
        chain_links.append(parent)
        cur = parent
    chain_links.reverse()
    chain_active_joints.reverse()
    return chain_links, chain_active_joints


def _resolve_group_active_joints(group_name, groups_by_name, parent_by_child, joints):
    """Resolve all active revolute joints belonging to an SRDF group."""
    group = groups_by_name[group_name]
    resolved = []
    for chain in group.chains:
        _, active = _resolve_chain(
            chain.base_link, chain.tip_link, parent_by_child, joints
        )
        for jname in active:
            if jname not in resolved:
                resolved.append(jname)
    for j in group.joints:
        assert j.name in joints, (
            f"Unknown URDF joint '{j.name}' in group '{group_name}'"
        )
        if joints[j.name]["type"] != "fixed" and j.name not in resolved:
            resolved.append(j.name)
    for sg in group.subgroups:
        sg_name = getattr(sg, "name", sg)
        for jname in _resolve_group_active_joints(
            sg_name, groups_by_name, parent_by_child, joints
        ):
            if jname not in resolved:
                resolved.append(jname)
    return resolved


@pytest.mark.skipif(not _HAS_DEPS, reason=_skip_reason)
class TestSRDF:
    """Validate g1.srdf planning groups, states, and collision exclusions."""

    @pytest.fixture(autouse=True)
    def load_models(self):
        (
            self.robot_name,
            self.links,
            self.joints,
            self.parent_by_child,
        ) = _parse_urdf()
        self.srdf = SRDF.from_xml_file(SRDF_PATH)
        self.groups = {g.name: g for g in self.srdf.groups}

    def test_robot_name_and_virtual_joint(self):
        assert self.srdf.name == self.robot_name
        vjs = [vj for vj in self.srdf.virtual_joints if vj.child_link == "pelvis"]
        assert len(vjs) == 1
        assert vjs[0].parent_frame == "world"
        assert vjs[0].type == "fixed"

    def test_planning_groups_and_passive_joints_resolve_against_urdf(self):
        for group_name, expected_joints in EXPECTED_GROUP_JOINTS.items():
            assert group_name in self.groups, f"Missing group '{group_name}'"
            resolved = _resolve_group_active_joints(
                group_name, self.groups, self.parent_by_child, self.joints
            )
            assert resolved == expected_joints, (
                f"Group '{group_name}' mismatch: {resolved} != {expected_joints}"
            )

        for side in ("left", "right"):
            chain = self.groups[f"{side}_arm"].chains[0]
            chain_links, _ = _resolve_chain(
                chain.base_link, chain.tip_link, self.parent_by_child, self.joints
            )
            assert chain_links[-1] == f"{side}_hand_palm_link"

        expected_passive = {
            jname
            for jname, info in self.joints.items()
            if info["type"] != "fixed"
            and any(k in jname for k in ("_hip_", "_knee_", "_ankle_"))
        }
        passive_names = {pj.name for pj in self.srdf.passive_joints}
        assert passive_names == expected_passive
        for jname in passive_names:
            assert jname in self.joints

    def test_end_effectors(self):
        eefs = {e.name: e for e in self.srdf.end_effectors}
        for side in ("left", "right"):
            eef_name = f"{side}_hand_eef"
            assert eef_name in eefs
            assert eefs[eef_name].parent_link == f"{side}_hand_palm_link"
            assert eefs[eef_name].group == f"{side}_hand"
            assert eefs[eef_name].parent_group == f"{side}_arm"

    def test_home_group_states_valid_and_within_limits(self):
        home_states = {
            gs.group: gs for gs in self.srdf.group_states if gs.name == "home"
        }
        for group_name, expected_joints in EXPECTED_GROUP_JOINTS.items():
            assert (
                group_name in home_states
            ), f"Missing 'home' state for '{group_name}'"
            gs = home_states[group_name]
            joint_vals = {j.name: j.value[0] for j in gs.joints}
            assert set(joint_vals.keys()) == set(expected_joints), (
                f"home state joints for '{group_name}' do not match group joints"
            )
            for jname, val in joint_vals.items():
                lim = self.joints[jname]["limits"]
                assert lim["lower"] <= val <= lim["upper"], (
                    f"{jname}={val} outside [{lim['lower']}, {lim['upper']}]"
                )

    def test_disable_collisions_valid_and_preserves_safety_checks(self):
        disabled_pairs = {
            frozenset((dc.link1, dc.link2)) for dc in self.srdf.disable_collisionss
        }
        for dc in self.srdf.disable_collisionss:
            assert dc.link1 in self.links, f"Unknown link '{dc.link1}' in SRDF"
            assert dc.link2 in self.links, f"Unknown link '{dc.link2}' in SRDF"
            assert dc.link1 != dc.link2

        # Every URDF joint connecting two collision-enabled links must be excluded
        for jname, jinfo in self.joints.items():
            p, c = jinfo["parent"], jinfo["child"]
            if self.links[p]["has_collision"] and self.links[c]["has_collision"]:
                assert frozenset((p, c)) in disabled_pairs, (
                    f"Adjacent collision links ({p}, {c}) across '{jname}' not excluded"
                )

        # Across zero-collision pelvis/waist links
        for required_pair in [
            ("pelvis_contour_link", "torso_link"),
            ("pelvis_contour_link", "left_hip_pitch_link"),
            ("pelvis_contour_link", "right_hip_pitch_link"),
        ]:
            assert frozenset(required_pair) in disabled_pairs, (
                f"Required adjacent collision pair {required_pair} not excluded"
            )

        # Critical self-collision pairs must remain active
        for active_pair in [
            ("left_hand_palm_link", "torso_link"),
            ("right_hand_palm_link", "torso_link"),
            ("left_hand_palm_link", "right_hand_palm_link"),
            ("left_elbow_link", "torso_link"),
            ("right_elbow_link", "torso_link"),
        ]:
            assert frozenset(active_pair) not in disabled_pairs, (
                f"Critical collision check {active_pair} should not be disabled"
            )


def _load_yaml_file(filename):
    path = os.path.join(CONFIG_DIR, filename)
    assert os.path.isfile(path), f"Missing config file: {path}"
    with open(path, "r") as handle:
        return yaml.safe_load(handle)


@pytest.mark.skipif(not _HAS_DEPS, reason=_skip_reason)
class TestMoveItConfigs:
    """Validate kinematics, joint limits, OMPL, controllers, and xacro files."""

    @pytest.fixture(autouse=True)
    def load_urdf(self):
        _, _, self.joints, _ = _parse_urdf()
        self.revolute_joints = {
            name: info
            for name, info in self.joints.items()
            if info["type"] != "fixed"
        }

    def test_kinematics_yaml(self):
        kin = _load_yaml_file("kinematics.yaml")
        for group in ("left_arm", "right_arm", "waist"):
            assert group in kin, f"Missing '{group}' in kinematics.yaml"
            cfg = kin[group]
            assert (
                cfg["kinematics_solver"]
                == "kdl_kinematics_plugin/KDLKinematicsPlugin"
            )
            assert cfg["kinematics_solver_search_resolution"] > 0
            assert cfg["kinematics_solver_timeout"] > 0

    def test_joint_limits_yaml(self):
        data = _load_yaml_file("joint_limits.yaml")
        assert 0.0 < data["default_velocity_scaling_factor"] <= 1.0
        assert 0.0 < data["default_acceleration_scaling_factor"] <= 1.0

        planned_joints = (
            EXPECTED_GROUP_JOINTS["waist"]
            + EXPECTED_GROUP_JOINTS["left_arm"]
            + EXPECTED_GROUP_JOINTS["right_arm"]
            + EXPECTED_GROUP_JOINTS["left_hand"]
            + EXPECTED_GROUP_JOINTS["right_hand"]
        )
        limits = data["joint_limits"]
        assert set(planned_joints) <= set(limits.keys())
        for jname in planned_joints:
            cfg = limits[jname]
            assert cfg["has_velocity_limits"] is True
            assert cfg["has_acceleration_limits"] is True
            urdf_vel = self.joints[jname]["limits"]["velocity"]
            assert 0 < cfg["max_velocity"] <= urdf_vel, (
                f"{jname} max_velocity {cfg['max_velocity']} exceeds URDF {urdf_vel}"
            )
            assert cfg["max_acceleration"] > 0

    def test_ompl_planning_yaml(self):
        ompl = _load_yaml_file("ompl_planning.yaml")
        assert ompl["planning_plugin"] == "ompl_interface/OMPLPlanner"
        assert "AddTimeOptimalParameterization" in ompl["request_adapters"]
        for planner in ("RRTConnect", "RRTstar", "BKPIECE", "PRMstar"):
            assert planner in ompl["planner_configs"]
        for group, expected_joints in EXPECTED_GROUP_JOINTS.items():
            assert group in ompl, f"Missing group '{group}' in ompl_planning.yaml"
            group_cfg = ompl[group]
            if "BKPIECE" in group_cfg["planner_configs"]:
                assert "projection_evaluator" in group_cfg, (
                    f"Group '{group}' enables BKPIECE without projection_evaluator"
                )
                proj = group_cfg["projection_evaluator"]
                prefix = "joints("
                assert proj.startswith(prefix) and proj.endswith(")"), (
                    f"Unexpected projection_evaluator format for '{group}': {proj}"
                )
                proj_joints = proj[len(prefix):-1].split(",")
                assert len(proj_joints) >= 2
                assert all(j in expected_joints for j in proj_joints), (
                    f"Invalid projection joints for '{group}': {proj_joints}"
                )

    def test_moveit_and_ros2_controllers_match(self):
        moveit_ctrl = _load_yaml_file("moveit_controllers.yaml")
        assert (
            moveit_ctrl["moveit_controller_manager"]
            == "moveit_simple_controller_manager/MoveItSimpleControllerManager"
        )
        mgr = moveit_ctrl["moveit_simple_controller_manager"]
        expected_controllers = [
            "waist_controller",
            "left_arm_controller",
            "right_arm_controller",
            "left_hand_controller",
            "right_hand_controller",
        ]
        assert mgr["controller_names"] == expected_controllers

        ros2_ctrl = _load_yaml_file("ros2_controllers.yaml")
        cm_params = ros2_ctrl["controller_manager"]["ros__parameters"]
        assert (
            cm_params["joint_state_broadcaster"]["type"]
            == "joint_state_broadcaster/JointStateBroadcaster"
        )

        seen_joints = []
        for cname in expected_controllers:
            c_cfg = mgr[cname]
            assert c_cfg["type"] == "FollowJointTrajectory"
            assert c_cfg["action_ns"] == "follow_joint_trajectory"
            assert c_cfg["default"] is True
            assert (
                cm_params[cname]["type"]
                == "joint_trajectory_controller/JointTrajectoryController"
            )
            ros2_joints = ros2_ctrl[cname]["ros__parameters"]["joints"]
            assert c_cfg["joints"] == ros2_joints
            seen_joints.extend(c_cfg["joints"])

        assert len(seen_joints) == 31
        assert len(set(seen_joints)) == 31
        assert set(seen_joints) <= set(self.revolute_joints.keys())

    def test_urdf_xacro_and_initial_positions(self):
        init_pos = _load_yaml_file("initial_positions.yaml")["initial_positions"]
        assert set(init_pos.keys()) == set(self.revolute_joints.keys())
        for jname, val in init_pos.items():
            lim = self.revolute_joints[jname]["limits"]
            assert lim["lower"] <= val <= lim["upper"]

        xacro_path = os.path.join(CONFIG_DIR, "g1.urdf.xacro")
        assert os.path.isfile(xacro_path), f"Missing {xacro_path}"
        res = subprocess.run(["xacro", xacro_path], capture_output=True, text=True)
        assert res.returncode == 0, f"xacro failed: {res.stderr}"

        urdf_root = ET.fromstring(res.stdout)
        ros2_ctrl = urdf_root.find("ros2_control")
        assert ros2_ctrl is not None, "Missing <ros2_control> in expanded URDF"
        plugin = ros2_ctrl.find("hardware/plugin")
        assert plugin is not None and plugin.text == "mock_components/GenericSystem"

        ctrl_joints = {j.attrib["name"] for j in ros2_ctrl.findall("joint")}
        assert ctrl_joints == set(self.revolute_joints.keys())

    def test_default_home_and_initial_positions_use_hanging_arms(self):
        init_pos = _load_yaml_file("initial_positions.yaml")["initial_positions"]
        assert init_pos["left_shoulder_roll_joint"] == pytest.approx(0.3)
        assert init_pos["right_shoulder_roll_joint"] == pytest.approx(-0.3)
        assert init_pos["left_elbow_joint"] == pytest.approx(1.25)
        assert init_pos["right_elbow_joint"] == pytest.approx(1.25)

        srdf = SRDF.from_xml_file(SRDF_PATH)
        home_states = {gs.group: gs for gs in srdf.group_states if gs.name == "home"}
        for group_name in ("left_arm", "upper_body"):
            vals = {j.name: j.value[0] for j in home_states[group_name].joints}
            assert vals["left_shoulder_roll_joint"] == pytest.approx(0.3)
            assert vals["left_elbow_joint"] == pytest.approx(1.25)
        for group_name in ("right_arm", "upper_body"):
            vals = {j.name: j.value[0] for j in home_states[group_name].joints}
            assert vals["right_shoulder_roll_joint"] == pytest.approx(-0.3)
            assert vals["right_elbow_joint"] == pytest.approx(1.25)

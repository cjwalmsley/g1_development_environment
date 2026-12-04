"""Live headless MoveIt 2 integration tests for g1_moveit_config."""

from contextlib import contextmanager
import copy
import os
import shutil
import signal
import struct
import subprocess
import tempfile
import time

import pytest
import yaml

try:
    from ament_index_python.packages import get_package_share_directory
    from control_msgs.action import FollowJointTrajectory
    from controller_manager_msgs.srv import ListControllers
    from moveit_msgs.action import MoveGroup
    from moveit_msgs.msg import (
        Constraints,
        JointConstraint,
        MoveItErrorCodes,
        PlanningSceneComponents,
    )
    from moveit_msgs.srv import (
        GetMotionPlan,
        GetPlanningScene,
        GetPositionFK,
        GetPositionIK,
    )
    import rclpy
    from rclpy.action import ActionClient
    from rclpy.duration import Duration
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    import tf2_ros

    get_package_share_directory("g1_description")
    get_package_share_directory("g1_moveit_config")
    _HAS_DEPS = shutil.which("ros2") is not None
except Exception:
    _HAS_DEPS = False

_skip_reason = (
    "MoveIt 2 runtime packages or g1_moveit_config not available "
    "(run inside container after colcon build)"
)

TEST_DOMAIN_ID = int(os.environ.get("G1_MOVEIT_TEST_DOMAIN_ID", "87"))
STARTUP_TIMEOUT_SEC = 30.0
EXPECTED_JOINT_COUNT = 43
EXPECTED_CONTROLLERS = {
    "joint_state_broadcaster",
    "waist_controller",
    "left_arm_controller",
    "right_arm_controller",
    "left_hand_controller",
    "right_hand_controller",
}


def _tail_file(path, max_lines=60):
    """Return the last lines of a log file for diagnostic error messages."""
    try:
        with open(path, "r", errors="replace") as handle:
            lines = handle.readlines()
        return "".join(lines[-max_lines:])
    except OSError:
        return "<log unavailable>"


def _spin_future(node, executor, future, timeout_sec):
    """Spin a specific context executor until future completes."""
    rclpy.spin_until_future_complete(
        node, future, executor=executor, timeout_sec=timeout_sec
    )
    assert future.done(), f"Timed out after {timeout_sec}s waiting for ROS 2 future"
    return future.result()


def _terminate_process_group(proc):
    """Terminate a launched subprocess group cleanly with escalating signals."""
    if proc.poll() is not None:
        return
    for sig, timeout in ((signal.SIGINT, 5.0), (signal.SIGTERM, 3.0)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=timeout)
            return
        except subprocess.TimeoutExpired:
            continue
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    proc.wait(timeout=3.0)


def _get_robot_state(node, executor, ps_client, timeout_sec=5.0):
    """Fetch the current RobotState from move_group's planning scene service."""
    req = GetPlanningScene.Request()
    req.components.components = PlanningSceneComponents.ROBOT_STATE
    fut = ps_client.call_async(req)
    res = _spin_future(node, executor, fut, timeout_sec)
    return res.scene.robot_state


def _joint_position(robot_state, joint_name):
    """Look up a named joint's position in a MoveIt RobotState message."""
    names = list(robot_state.joint_state.name)
    idx = names.index(joint_name)
    return robot_state.joint_state.position[idx]


def _make_joint_goal_constraints(joint_name, target_position, tolerance=0.01):
    """Build a single-joint goal Constraints message."""
    constraints = Constraints()
    constraints.joint_constraints.append(
        JointConstraint(
            joint_name=joint_name,
            position=target_position,
            tolerance_above=tolerance,
            tolerance_below=tolerance,
            weight=1.0,
        )
    )
    return constraints


@contextmanager
def _launch_move_group_session(
    domain_id: int,
    extra_launch_args=(),
    expected_initial_joint=("left_elbow_joint", 1.25),
):
    """Launch g1_moveit in an isolated ROS domain and yield connected clients."""
    xml_fd, offline_xml_path = tempfile.mkstemp(prefix="g1_offline_dds_", suffix=".xml")
    os.close(xml_fd)
    with open(offline_xml_path, "w") as xml_handle:
        xml_handle.write(
            '<?xml version="1.0" encoding="UTF-8" ?>\n'
            '<CycloneDDS xmlns="https://cdds.io/config">\n'
            '  <Domain id="any">\n'
            "    <General><Interfaces>\n"
            '      <NetworkInterface name="g1_offline_test0"/>\n'
            "    </Interfaces></General>\n"
            "    <Discovery><Peers>\n"
            '      <Peer address="192.168.123.161"/>\n'
            "    </Peers></Discovery>\n"
            "  </Domain>\n"
            "</CycloneDDS>\n"
        )

    env = os.environ.copy()
    env["ROS_DOMAIN_ID"] = str(domain_id)
    env["CYCLONEDDS_URI"] = f"file://{offline_xml_path}"
    env["ROS_LOCALHOST_ONLY"] = "0"
    env.setdefault("HOME", "/tmp")
    env.setdefault("ROS_LOG_DIR", "/tmp")

    orig_cyclonedds_uri = os.environ.get("CYCLONEDDS_URI")
    orig_localhost_only = os.environ.get("ROS_LOCALHOST_ONLY")
    os.environ.pop("CYCLONEDDS_URI", None)
    os.environ["ROS_LOCALHOST_ONLY"] = "1"

    log_fd, log_path = tempfile.mkstemp(prefix="g1_moveit_test_", suffix=".log")
    os.close(log_fd)

    proc = None
    ctx = None
    executor = None
    node = None
    tf_listener = None
    try:
        with open(log_path, "w") as log_handle:
            proc = subprocess.Popen(
                [
                    "ros2",
                    "launch",
                    "g1_moveit_config",
                    "g1_moveit.launch.py",
                    "use_rviz:=false",
                    *extra_launch_args,
                ],
                env=env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

        ctx = rclpy.Context()
        ctx.init(domain_id=domain_id)
        node = Node(f"test_move_group_integration_{domain_id}", context=ctx)
        executor = SingleThreadedExecutor(context=ctx)
        executor.add_node(node)

        tf_buffer = tf2_ros.Buffer()
        tf_listener = tf2_ros.TransformListener(tf_buffer, node)

        ps_client = node.create_client(GetPlanningScene, "/get_planning_scene")
        plan_client = node.create_client(GetMotionPlan, "/plan_kinematic_path")
        fk_client = node.create_client(GetPositionFK, "/compute_fk")
        ik_client = node.create_client(GetPositionIK, "/compute_ik")
        list_ctrl_client = node.create_client(
            ListControllers, "/controller_manager/list_controllers"
        )
        move_client = ActionClient(node, MoveGroup, "/move_action")
        arm_ctrl_client = ActionClient(
            node,
            FollowJointTrajectory,
            "/left_arm_controller/follow_joint_trajectory",
        )

        deadline = time.monotonic() + STARTUP_TIMEOUT_SEC
        services_ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise AssertionError(
                    f"ros2 launch exited early with code {proc.returncode}:\n"
                    f"{_tail_file(log_path)}"
                )
            if (
                ps_client.wait_for_service(timeout_sec=0.5)
                and plan_client.wait_for_service(timeout_sec=0.5)
                and fk_client.wait_for_service(timeout_sec=0.5)
                and ik_client.wait_for_service(timeout_sec=0.5)
                and list_ctrl_client.wait_for_service(timeout_sec=0.5)
                and move_client.wait_for_server(timeout_sec=0.5)
                and arm_ctrl_client.wait_for_server(timeout_sec=0.5)
            ):
                services_ready = True
                break
            executor.spin_once(timeout_sec=0.1)

        assert services_ready, (
            f"MoveIt services/actions did not become ready within "
            f"{STARTUP_TIMEOUT_SEC}s:\n{_tail_file(log_path)}"
        )

        state_synced = False
        joint_name, expected_val = expected_initial_joint
        while time.monotonic() < deadline:
            rs = _get_robot_state(node, executor, ps_client, timeout_sec=3.0)
            if (
                len(rs.joint_state.name) == EXPECTED_JOINT_COUNT
                and abs(_joint_position(rs, joint_name) - expected_val) < 0.05
            ):
                state_synced = True
                break
            time.sleep(0.25)

        assert state_synced, (
            f"Planning scene robot_state did not sync to initial positions:\n"
            f"{_tail_file(log_path)}"
        )

        yield {
            "node": node,
            "executor": executor,
            "tf_buffer": tf_buffer,
            "ps_client": ps_client,
            "plan_client": plan_client,
            "fk_client": fk_client,
            "ik_client": ik_client,
            "list_ctrl_client": list_ctrl_client,
            "move_client": move_client,
            "log_path": log_path,
        }
    finally:
        if tf_listener is not None:
            del tf_listener
        if executor is not None:
            executor.shutdown()
        if node is not None:
            node.destroy_node()
        if ctx is not None and ctx.ok():
            ctx.shutdown()
        if proc is not None:
            _terminate_process_group(proc)
        if orig_cyclonedds_uri is None:
            os.environ.pop("CYCLONEDDS_URI", None)
        else:
            os.environ["CYCLONEDDS_URI"] = orig_cyclonedds_uri
        if orig_localhost_only is None:
            os.environ.pop("ROS_LOCALHOST_ONLY", None)
        else:
            os.environ["ROS_LOCALHOST_ONLY"] = orig_localhost_only
        if os.path.exists(offline_xml_path):
            os.remove(offline_xml_path)
        if os.path.exists(log_path):
            os.remove(log_path)


@pytest.mark.skipif(not _HAS_DEPS, reason=_skip_reason)
class TestMoveGroupIntegration:
    """End-to-end headless MoveIt 2 planning, IK, and mock execution tests."""

    @pytest.fixture(scope="class")
    def move_group_session(self):
        """Launch g1_moveit in an isolated domain and yield connected clients."""
        with _launch_move_group_session(TEST_DOMAIN_ID) as session:
            yield session

    def test_all_six_controllers_active_under_localhost_only(
        self, move_group_session
    ):
        node = move_group_session["node"]
        executor = move_group_session["executor"]
        list_ctrl_client = move_group_session["list_ctrl_client"]

        deadline = time.monotonic() + 10.0
        states = {}
        while time.monotonic() < deadline:
            fut = list_ctrl_client.call_async(ListControllers.Request())
            res = _spin_future(node, executor, fut, timeout_sec=3.0)
            states = {c.name: c.state for c in res.controller}
            if all(states.get(name) == "active" for name in EXPECTED_CONTROLLERS):
                break
            time.sleep(0.25)

        for name in sorted(EXPECTED_CONTROLLERS):
            assert states.get(name) == "active", f"Controller states: {states}"

    def test_planning_scene_reports_all_43_joints(self, move_group_session):
        rs = _get_robot_state(
            move_group_session["node"],
            move_group_session["executor"],
            move_group_session["ps_client"],
        )
        assert len(rs.joint_state.name) == EXPECTED_JOINT_COUNT
        assert _joint_position(rs, "left_elbow_joint") == pytest.approx(1.25, abs=0.05)
        assert _joint_position(rs, "right_elbow_joint") == pytest.approx(1.25, abs=0.05)

    def test_ompl_planners_succeed_including_bkpiece(self, move_group_session):
        node = move_group_session["node"]
        executor = move_group_session["executor"]
        rs = _get_robot_state(node, executor, move_group_session["ps_client"])
        plan_client = move_group_session["plan_client"]

        for planner_id, plan_time in (
            ("RRTConnect", 5.0),
            ("RRTstar", 1.0),
            ("BKPIECE", 5.0),
            ("PRMstar", 1.0),
        ):
            req = GetMotionPlan.Request()
            mpr = req.motion_plan_request
            mpr.group_name = "left_arm"
            mpr.planner_id = planner_id
            mpr.allowed_planning_time = plan_time
            mpr.start_state = rs
            mpr.goal_constraints.append(
                _make_joint_goal_constraints("left_elbow_joint", 0.8)
            )
            fut = plan_client.call_async(req)
            res = _spin_future(node, executor, fut, timeout_sec=15.0).motion_plan_response
            assert res.error_code.val == MoveItErrorCodes.SUCCESS, (
                f"left_arm planning failed with {planner_id}: "
                f"error_code={res.error_code.val}"
            )
            assert len(res.trajectory.joint_trajectory.points) >= 2

        for group_name, joint_name, target in (
            ("waist", "waist_yaw_joint", 0.2),
            ("right_arm", "right_elbow_joint", 0.8),
            ("upper_body", "right_elbow_joint", 0.8),
        ):
            req = GetMotionPlan.Request()
            mpr = req.motion_plan_request
            mpr.group_name = group_name
            mpr.planner_id = "BKPIECE"
            mpr.allowed_planning_time = 10.0
            mpr.start_state = rs
            mpr.goal_constraints.append(_make_joint_goal_constraints(joint_name, target))
            fut = plan_client.call_async(req)
            res = _spin_future(node, executor, fut, timeout_sec=15.0).motion_plan_response
            assert res.error_code.val == MoveItErrorCodes.SUCCESS, (
                f"{group_name} BKPIECE planning failed: "
                f"error_code={res.error_code.val}"
            )
            assert len(res.trajectory.joint_trajectory.points) >= 2

    def test_kdl_ik_solves_reachable_left_arm_pose(self, move_group_session):
        node = move_group_session["node"]
        executor = move_group_session["executor"]
        rs = _get_robot_state(node, executor, move_group_session["ps_client"])

        rs_target = copy.deepcopy(rs)
        idx = list(rs_target.joint_state.name).index("left_elbow_joint")
        pos = list(rs_target.joint_state.position)
        pos[idx] = 0.8
        rs_target.joint_state.position = pos

        fk_req = GetPositionFK.Request()
        fk_req.header.frame_id = "torso_link"
        fk_req.fk_link_names = ["left_hand_palm_link"]
        fk_req.robot_state = rs_target
        fk_res = _spin_future(
            node, executor, move_group_session["fk_client"].call_async(fk_req), 5.0
        )
        assert fk_res.error_code.val == MoveItErrorCodes.SUCCESS

        ik_req = GetPositionIK.Request()
        ik_req.ik_request.group_name = "left_arm"
        ik_req.ik_request.robot_state = rs
        ik_req.ik_request.pose_stamped = fk_res.pose_stamped[0]
        ik_req.ik_request.avoid_collisions = True
        ik_res = _spin_future(
            node, executor, move_group_session["ik_client"].call_async(ik_req), 5.0
        )
        assert ik_res.error_code.val == MoveItErrorCodes.SUCCESS

    def test_move_group_plan_and_execute_on_mock_controller(self, move_group_session):
        node = move_group_session["node"]
        executor = move_group_session["executor"]
        move_client = move_group_session["move_client"]
        ps_client = move_group_session["ps_client"]

        goal = MoveGroup.Goal()
        goal.request.group_name = "left_arm"
        goal.request.allowed_planning_time = 3.0
        goal.planning_options.plan_only = False
        goal.request.goal_constraints.append(
            _make_joint_goal_constraints("left_elbow_joint", 0.8)
        )

        goal_handle = _spin_future(
            node, executor, move_client.send_goal_async(goal), timeout_sec=5.0
        )
        assert goal_handle.accepted, "MoveGroup goal was rejected"

        action_res = _spin_future(
            node, executor, goal_handle.get_result_async(), timeout_sec=15.0
        ).result
        assert action_res.error_code.val == MoveItErrorCodes.SUCCESS, (
            f"MoveGroup plan+execute failed: error_code={action_res.error_code.val}"
        )

        deadline = time.monotonic() + 2.0
        elbow_pos = None
        while time.monotonic() < deadline:
            rs = _get_robot_state(node, executor, ps_client, timeout_sec=2.0)
            elbow_pos = _joint_position(rs, "left_elbow_joint")
            if abs(elbow_pos - 0.8) < 0.05:
                break
            time.sleep(0.1)

        assert elbow_pos == pytest.approx(0.8, abs=0.05)


def _write_binary_tetra_stl(path, offset=(0.90, 0.55, 0.90)):
    """Write a 4-triangle binary STL tetrahedron around offset."""
    ox, oy, oz = offset
    v0 = (ox, oy, oz)
    v1 = (ox + 0.1, oy, oz)
    v2 = (ox, oy + 0.1, oz)
    v3 = (ox, oy, oz + 0.1)
    tris = [(v0, v2, v1), (v0, v1, v3), (v1, v2, v3), (v2, v0, v3)]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(b"moveit_test_obstacle".ljust(80, b"\0"))
        handle.write(struct.pack("<I", len(tris)))
        for p0, p1, p2 in tris:
            handle.write(struct.pack("<3f", 0.0, 0.0, 1.0))
            handle.write(struct.pack("<3f", *p0))
            handle.write(struct.pack("<3f", *p1))
            handle.write(struct.pack("<3f", *p2))
            handle.write(struct.pack("<H", 0))


@pytest.mark.skipif(not _HAS_DEPS, reason=_skip_reason)
class TestMoveGroupWithPlanningScene:
    """End-to-end launch tests with scene:=<fixture> loading into move_group."""

    @pytest.fixture(scope="class")
    def scene_move_group_session(self, tmp_path_factory):
        """Create a MoveIt scene bundle fixture and launch g1_moveit with scene."""
        captures_root = tmp_path_factory.mktemp("captures")
        moveit_dir = captures_root / "conveyor_cell" / "moveit"
        meshes_dir = moveit_dir / "meshes"
        meshes_dir.mkdir(parents=True, exist_ok=True)

        _write_binary_tetra_stl(str(meshes_dir / "obs_000.stl"))

        bundle = {
            "schema_version": 1,
            "scene_name": "conveyor_cell",
            "frame_id": "world",
            "robot_root_frame": "pelvis",
            "T_world_pelvis": [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.77],
                [0.0, 0.0, 0.0, 1.0],
            ],
            "standing_joints": {
                "left_knee_joint": 0.39,
                "right_knee_joint": 0.45,
                "waist_yaw_joint": 0.09,
                "left_shoulder_roll_joint": 0.30,
                "left_elbow_joint": 1.23,
                "right_shoulder_roll_joint": -0.30,
                "right_elbow_joint": 1.29,
            },
            "primitives": [
                {
                    "id": "floor",
                    "type": "box",
                    "dimensions": [6.0, 6.0, 0.05],
                    "pose": {
                        "position": [0.0, 0.0, -0.025],
                        "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
                    },
                    "color_rgba": [0.35, 0.42, 0.5, 0.6],
                },
                {
                    "id": "conveyor_belt",
                    "type": "box",
                    "dimensions": [0.28, 1.20, 0.05],
                    "pose": {
                        "position": [0.45, 0.0, 0.725],
                        "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
                    },
                    "color_rgba": [0.16, 0.18, 0.22, 1.0],
                },
            ],
            "meshes": [
                {
                    "id": "static_obstacle_000",
                    "file": "meshes/obs_000.stl",
                    "pose": {
                        "position": [0.0, 0.0, 0.0],
                        "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
                    },
                    "scale": [1.0, 1.0, 1.0],
                    "color_rgba": [0.85, 0.45, 0.2, 0.85],
                }
            ],
        }
        with open(moveit_dir / "scene.yaml", "w", encoding="utf-8") as handle:
            yaml.safe_dump(bundle, handle, sort_keys=False)

        with _launch_move_group_session(
            TEST_DOMAIN_ID + 1,
            extra_launch_args=(
                "scene:=conveyor_cell",
                f"scenes_root:={captures_root}",
            ),
            expected_initial_joint=("left_elbow_joint", 1.23),
        ) as session:
            yield session

    def test_move_group_receives_scene_tf_collision_objects_and_plans(
        self, scene_move_group_session
    ):
        node = scene_move_group_session["node"]
        executor = scene_move_group_session["executor"]
        tf_buffer = scene_move_group_session["tf_buffer"]
        ps_client = scene_move_group_session["ps_client"]
        plan_client = scene_move_group_session["plan_client"]

        # 1. Verify world -> pelvis TF comes from planning_scene_loader (0.77), not 0.793.
        deadline = time.monotonic() + 10.0
        tf_ready = False
        while time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.05)
            if tf_buffer.can_transform(
                "world", "pelvis", rclpy.time.Time(), timeout=Duration(seconds=0.0)
            ):
                tf_ready = True
                break
        assert tf_ready, "Timed out waiting for world -> pelvis TF"
        tf_msg = tf_buffer.lookup_transform("world", "pelvis", rclpy.time.Time())
        assert tf_msg.transform.translation.z == pytest.approx(0.77, abs=1e-4)

        # 2. Verify GetPlanningScene contains floor, conveyor_belt, and STL obstacle.
        co_by_id = {}
        while time.monotonic() < deadline:
            req = GetPlanningScene.Request()
            req.components.components = (
                PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
                | PlanningSceneComponents.ROBOT_STATE
            )
            res = _spin_future(
                node, executor, ps_client.call_async(req), timeout_sec=5.0
            )
            co_by_id = {co.id: co for co in res.scene.world.collision_objects}
            if {"floor", "conveyor_belt", "static_obstacle_000"} <= set(co_by_id.keys()):
                break
            executor.spin_once(timeout_sec=0.1)
            time.sleep(0.2)

        assert {"floor", "conveyor_belt", "static_obstacle_000"} <= set(co_by_id.keys())
        belt_co = co_by_id["conveyor_belt"]
        assert list(belt_co.primitives[0].dimensions) == pytest.approx(
            [0.28, 1.20, 0.05], abs=1e-5
        )
        # MoveIt stores collision objects in robot model frame (pelvis): 0.725 - 0.77 = -0.045.
        assert belt_co.header.frame_id == "pelvis"
        assert [
            belt_co.pose.position.x,
            belt_co.pose.position.y,
            belt_co.pose.position.z,
        ] == pytest.approx([0.45, 0.0, -0.045], abs=1e-4)
        assert len(co_by_id["static_obstacle_000"].meshes[0].triangles) == 4

        # 3. Verify scene standing_joints and collision-free left_arm planning from start state.
        rs = _get_robot_state(node, executor, ps_client)
        assert _joint_position(rs, "left_knee_joint") == pytest.approx(0.39, abs=0.05)
        assert _joint_position(rs, "right_knee_joint") == pytest.approx(0.45, abs=0.05)
        assert _joint_position(rs, "waist_yaw_joint") == pytest.approx(0.09, abs=0.05)
        assert _joint_position(rs, "left_elbow_joint") == pytest.approx(1.23, abs=0.05)
        assert _joint_position(rs, "right_elbow_joint") == pytest.approx(1.29, abs=0.05)

        plan_req = GetMotionPlan.Request()
        mpr = plan_req.motion_plan_request
        mpr.group_name = "left_arm"
        mpr.planner_id = "RRTConnect"
        mpr.allowed_planning_time = 5.0
        mpr.start_state = rs
        mpr.goal_constraints.append(
            _make_joint_goal_constraints("left_elbow_joint", 1.0)
        )
        plan_res = _spin_future(
            node, executor, plan_client.call_async(plan_req), timeout_sec=15.0
        ).motion_plan_response
        assert plan_res.error_code.val == MoveItErrorCodes.SUCCESS, (
            f"left_arm planning failed with scene loaded: "
            f"error_code={plan_res.error_code.val}"
        )

"""End-to-end host tests for MuJoCo scene export and simulation runner."""

from contextlib import contextmanager
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from g1_scene_reconstructor.kinematics import compute_g1_link_transforms
from g1_scene_reconstructor.types import CameraIntrinsics


def _raw_g1_mjcf_path() -> Path:
    return (
        Path(__file__).resolve().parents[3]
        / "assets"
        / "g1_description"
        / "g1_29dof_with_hand_rev_1_0.xml"
    )


def test_derive_upper_body_g1_xml_pins_pelvis_locks_legs_and_mounts_d435(
    tmp_path: Path,
):
    """Derived upper-body G1 fixes legs at standing pose, pins pelvis, mounts D435."""
    from g1_scene_reconstructor.mujoco_export import (
        D435_CAMERA_NAME,
        LOWER_BODY_LEG_JOINTS,
        derive_upper_body_g1_xml,
    )

    standing_joints = {
        "left_hip_pitch_joint": -0.25,
        "left_hip_roll_joint": 0.08,
        "left_hip_yaw_joint": 0.05,
        "left_knee_joint": 0.45,
        "left_ankle_pitch_joint": -0.20,
        "left_ankle_roll_joint": -0.04,
        "right_hip_pitch_joint": -0.22,
        "right_hip_roll_joint": -0.06,
        "right_hip_yaw_joint": -0.04,
        "right_knee_joint": 0.40,
        "right_ankle_pitch_joint": -0.18,
        "right_ankle_roll_joint": 0.03,
        "waist_yaw_joint": 0.12,
        "waist_roll_joint": 0.03,
        "waist_pitch_joint": 0.08,
        "left_shoulder_pitch_joint": 0.18,
        "left_shoulder_roll_joint": 0.25,
        "left_shoulder_yaw_joint": -0.10,
        "left_elbow_joint": 0.55,
        "left_wrist_roll_joint": 0.05,
        "left_wrist_pitch_joint": -0.08,
        "left_wrist_yaw_joint": 0.04,
        "left_hand_thumb_0_joint": 0.15,
        "left_hand_thumb_1_joint": 0.10,
        "left_hand_thumb_2_joint": 0.20,
        "left_hand_middle_0_joint": -0.30,
        "left_hand_middle_1_joint": -0.25,
        "left_hand_index_0_joint": -0.28,
        "left_hand_index_1_joint": -0.22,
        "right_shoulder_pitch_joint": 0.14,
        "right_shoulder_roll_joint": -0.24,
        "right_shoulder_yaw_joint": 0.09,
        "right_elbow_joint": 0.50,
        "right_wrist_roll_joint": -0.05,
        "right_wrist_pitch_joint": 0.07,
        "right_wrist_yaw_joint": -0.04,
        "right_hand_thumb_0_joint": -0.15,
        "right_hand_thumb_1_joint": -0.10,
        "right_hand_thumb_2_joint": -0.20,
        "right_hand_index_0_joint": 0.28,
        "right_hand_index_1_joint": 0.22,
        "right_hand_middle_0_joint": 0.30,
        "right_hand_middle_1_joint": 0.25,
    }

    t_world_pelvis = np.eye(4, dtype=np.float64)
    t_world_pelvis[:3, :3] = Rotation.from_euler(
        "ZYX", [10.0, 2.5, -1.5], degrees=True
    ).as_matrix()
    t_world_pelvis[:3, 3] = np.array([0.02, -0.03, 0.77], dtype=np.float64)

    intrinsics = CameraIntrinsics(
        width=848,
        height=480,
        fx=612.0,
        fy=615.0,
        cx=432.0,
        cy=233.0,
    )

    robot_xml_path = tmp_path / "mujoco" / "g1_upper_body.xml"
    actuated_names = derive_upper_body_g1_xml(
        source_mjcf_path=_raw_g1_mjcf_path(),
        output_xml_path=robot_xml_path,
        T_world_pelvis=t_world_pelvis,
        standing_joints=standing_joints,
        camera_intrinsics=intrinsics,
    )

    assert robot_xml_path.is_file()
    root = ET.parse(robot_xml_path).getroot()

    # floating_base_joint and all 12 lower-body leg joints must be removed.
    xml_joint_names = {el.attrib["name"] for el in root.findall(".//joint")}
    assert "floating_base_joint" not in xml_joint_names
    for leg_joint in LOWER_BODY_LEG_JOINTS:
        assert leg_joint not in xml_joint_names

    # Exactly 31 upper-body joints (3 waist + 14 arm + 14 Dex3-1 hand) remain.
    assert len(actuated_names) == 31
    assert len(xml_joint_names) == 31
    assert set(actuated_names) == xml_joint_names

    # All actuators are PD <position> actuators with positive kp and kv.
    act_els = root.findall("./actuator/*")
    assert len(act_els) == 31
    for act_el in act_els:
        assert act_el.tag == "position"
        assert float(act_el.attrib["kp"]) > 0.0
        assert float(act_el.attrib["kv"]) > 0.0

    # Compiled MuJoCo model matches expected nq, nu, and home keyframe.
    model = mujoco.MjModel.from_xml_path(str(robot_xml_path))
    data = mujoco.MjData(model)
    assert model.nq == 31
    assert model.nv == 31
    assert model.nu == 31
    assert model.nkey >= 1

    home_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    assert home_id >= 0
    mujoco.mj_resetDataKeyframe(model, data, home_id)
    mujoco.mj_forward(model, data)

    for jname in actuated_names:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, jname)
        qadr = model.jnt_qposadr[jid]
        assert np.isclose(data.qpos[qadr], standing_joints[jname], atol=1e-6)
        assert np.isclose(data.ctrl[aid], standing_joints[jname], atol=1e-6)

    # Pelvis pose in world matches T_world_pelvis.
    pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    assert np.allclose(data.xpos[pelvis_id], t_world_pelvis[:3, 3], atol=1e-5)
    r_pelvis_mj = Rotation.from_quat(
        data.xquat[pelvis_id], scalar_first=True
    ).as_matrix()
    assert np.allclose(r_pelvis_mj, t_world_pelvis[:3, :3], atol=1e-5)

    # Compare fixed leg ankle link poses against raw G1 MJCF FK.
    raw_model = mujoco.MjModel.from_xml_path(str(_raw_g1_mjcf_path()))
    raw_data = mujoco.MjData(raw_model)
    raw_pelvis_id = mujoco.mj_name2id(raw_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    raw_pelvis_qadr = raw_model.jnt_qposadr[
        mujoco.mj_name2id(raw_model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint")
    ]
    raw_data.qpos[raw_pelvis_qadr : raw_pelvis_qadr + 3] = t_world_pelvis[:3, 3]
    raw_data.qpos[raw_pelvis_qadr + 3 : raw_pelvis_qadr + 7] = Rotation.from_matrix(
        t_world_pelvis[:3, :3]
    ).as_quat(scalar_first=True)
    for jname, angle in standing_joints.items():
        jid = mujoco.mj_name2id(raw_model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        raw_data.qpos[raw_model.jnt_qposadr[jid]] = angle
    mujoco.mj_forward(raw_model, raw_data)
    assert np.allclose(raw_data.xpos[raw_pelvis_id], t_world_pelvis[:3, 3], atol=1e-6)

    for link_name in ("left_ankle_roll_link", "right_ankle_roll_link", "torso_link"):
        derived_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, link_name)
        raw_bid = mujoco.mj_name2id(raw_model, mujoco.mjtObj.mjOBJ_BODY, link_name)
        assert np.allclose(data.xpos[derived_bid], raw_data.xpos[raw_bid], atol=1e-4)
        r_der = Rotation.from_quat(
            data.xquat[derived_bid], scalar_first=True
        ).as_matrix()
        r_raw = Rotation.from_quat(
            raw_data.xquat[raw_bid], scalar_first=True
        ).as_matrix()
        rot_err = Rotation.from_matrix(r_der.T @ r_raw).magnitude()
        assert rot_err < 1e-4

    # Verify d435_color camera mounted on torso_link at URDF extrinsic and fovy.
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, D435_CAMERA_NAME)
    assert cam_id >= 0
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    assert model.cam_bodyid[cam_id] == torso_id

    link_tfs = compute_g1_link_transforms(standing_joints)
    t_world_d435_expected = t_world_pelvis @ link_tfs["d435_link"]
    assert np.allclose(data.cam_xpos[cam_id], t_world_d435_expected[:3, 3], atol=2e-4)

    # MuJoCo camera frame: +X right = -Y_link, +Y up = +Z_link, -Z forward = +X_link.
    r_cam_world = data.cam_xmat[cam_id].reshape(3, 3)
    assert np.allclose(-r_cam_world[:, 2], t_world_d435_expected[:3, 0], atol=1e-3)
    assert np.allclose(r_cam_world[:, 1], t_world_d435_expected[:3, 2], atol=1e-3)
    assert np.allclose(r_cam_world[:, 0], -t_world_d435_expected[:3, 1], atol=1e-3)

    expected_fovy = math.degrees(2.0 * math.atan(480.0 / (2.0 * 615.0)))
    assert np.isclose(model.cam_fovy[cam_id], expected_fovy, atol=1e-3)
    assert tuple(model.cam_resolution[cam_id]) == (848, 480)
    # MuJoCo stores intrinsic as (focal_x, focal_y, principal_x, principal_y) in meters.
    px_pitch = float(model.cam_sensorsize[cam_id, 0]) / 848.0
    assert np.isclose(
        float(model.cam_intrinsic[cam_id, 0]) / px_pitch, 612.0, atol=1e-2
    )
    assert np.isclose(
        float(model.cam_intrinsic[cam_id, 1]) / px_pitch, 615.0, atol=1e-2
    )
    assert np.isclose(
        424.0 - float(model.cam_intrinsic[cam_id, 2]) / px_pitch, 432.0, atol=1e-2
    )
    assert np.isclose(
        240.0 - float(model.cam_intrinsic[cam_id, 3]) / px_pitch, 233.0, atol=1e-2
    )


def _build_reconstructed_volumetric_scene(
    tmp_path: Path, *, name: str, pelvis_roll_deg: float = -1.5
) -> Path:
    from g1_scene_reconstructor.pipeline import reconstruct_scene
    from g1_scene_reconstructor.types import ReconstructionConfig
    from tests.fixtures import create_synthetic_raw_capture

    capture_dir, _ = create_synthetic_raw_capture(
        tmp_path / f"raw_{name}",
        pelvis_pitch_deg=2.0,
        pelvis_roll_deg=pelvis_roll_deg,
        belt_center_xy=(0.65, 0.05),
        belt_top_z=0.82,
        belt_length=1.20,
        belt_width=0.45,
        belt_yaw_deg=78.0,
        include_self_returns=True,
        include_obstacles=True,
        volumetric_obstacles=True,
    )
    scene_dir = tmp_path / f"scene_{name}"
    reconstruct_scene(
        capture_dir,
        scene_dir,
        ReconstructionConfig(),
        scene_name=f"{name}_cell",
    )
    return scene_dir


def _edit_conveyor_meta(
    scene_dir: Path,
    *,
    belt_travel_axis: list[float],
    belt_speed_mps: float,
    size_xyz: list[float],
) -> None:
    import yaml

    meta_path = scene_dir / "scene_meta.yaml"
    with open(meta_path, "r", encoding="utf-8") as handle:
        raw_meta = yaml.safe_load(handle)
    raw_meta["conveyor_belt"]["belt_travel_axis"] = [float(v) for v in belt_travel_axis]
    raw_meta["conveyor_belt"]["belt_speed_mps"] = float(belt_speed_mps)
    raw_meta["conveyor_belt"]["size_xyz"] = [float(v) for v in size_xyz]
    with open(meta_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(raw_meta, handle, sort_keys=False)


def test_export_scene_composes_world_and_reflects_scene_meta_edits(tmp_path: Path):
    """export-scene composes G1 + floor + belt + obstacles and updates on re-export."""
    from g1_scene_reconstructor.cli import export_scene_main
    from g1_scene_reconstructor.io import load_scene_meta

    scene_dir = _build_reconstructed_volumetric_scene(
        tmp_path, name="export", pelvis_roll_deg=-1.0
    )

    rc = export_scene_main(["--scene", str(scene_dir)])
    assert rc == 0

    mujoco_dir = scene_dir / "mujoco"
    robot_xml = mujoco_dir / "g1_upper_body.xml"
    scene_xml = mujoco_dir / "scene.xml"
    assert robot_xml.is_file()
    assert scene_xml.is_file()

    meta = load_scene_meta(scene_dir / "scene_meta.yaml")
    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    data = mujoco.MjData(model)
    home_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    assert home_id >= 0
    mujoco.mj_resetDataKeyframe(model, data, home_id)
    mujoco.mj_forward(model, data)

    # Lighting, floor, conveyor belt, visual obstacle, and CoACD collision geoms exist.
    assert model.nlight >= 1
    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    assert floor_id >= 0
    assert model.geom_type[floor_id] == mujoco.mjtGeom.mjGEOM_PLANE
    assert np.isclose(model.geom_pos[floor_id, 2], 0.0, atol=1e-6)

    belt_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "conveyor_belt")
    belt_geom_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, "conveyor_belt_geom"
    )
    assert belt_body_id >= 0
    assert belt_geom_id >= 0
    assert np.allclose(
        data.xpos[belt_body_id], meta.conveyor_belt.T_world_belt[:3, 3], atol=1e-4
    )
    assert np.allclose(
        model.geom_size[belt_geom_id],
        0.5 * np.asarray(meta.conveyor_belt.size_xyz, dtype=np.float64),
        atol=1e-4,
    )

    vis_geom_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, "static_obstacles_visual"
    )
    assert vis_geom_id >= 0
    assert model.geom_contype[vis_geom_id] == 0
    assert model.geom_conaffinity[vis_geom_id] == 0

    col_stl_rels = meta.artifacts.get("static_obstacles_collision_meshes_stl", [])
    assert isinstance(col_stl_rels, list) and len(col_stl_rels) >= 2
    for idx in range(len(col_stl_rels)):
        col_gid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, f"static_obstacle_col_{idx:03d}"
        )
        assert col_gid >= 0
        assert model.geom_group[col_gid] == 3
        assert model.geom_contype[col_gid] > 0

    # Edit scene_meta.yaml without re-running reconstruction and re-export.
    _edit_conveyor_meta(
        scene_dir,
        belt_travel_axis=[1.0, 0.0, 0.0],
        belt_speed_mps=0.27,
        size_xyz=[1.40, 0.56, 0.08],
    )

    assert export_scene_main(["--scene", str(scene_dir)]) == 0

    updated_model = mujoco.MjModel.from_xml_path(str(scene_xml))
    updated_data = mujoco.MjData(updated_model)
    mujoco.mj_resetDataKeyframe(updated_model, updated_data, 0)
    mujoco.mj_forward(updated_model, updated_data)

    upd_belt_bid = mujoco.mj_name2id(
        updated_model, mujoco.mjtObj.mjOBJ_BODY, "conveyor_belt"
    )
    upd_belt_gid = mujoco.mj_name2id(
        updated_model, mujoco.mjtObj.mjOBJ_GEOM, "conveyor_belt_geom"
    )
    assert np.allclose(
        updated_model.geom_size[upd_belt_gid], [0.70, 0.28, 0.04], atol=1e-5
    )
    # Editing thickness keeps belt top surface anchored at top_z_world.
    upd_top_z = float(updated_data.xpos[upd_belt_bid, 2]) + float(
        updated_model.geom_size[upd_belt_gid, 2]
    )
    assert np.isclose(upd_top_z, meta.conveyor_belt.top_z_world, atol=1e-5)

    speed_id = mujoco.mj_name2id(
        updated_model, mujoco.mjtObj.mjOBJ_NUMERIC, "belt_speed_mps"
    )
    axis_id = mujoco.mj_name2id(
        updated_model, mujoco.mjtObj.mjOBJ_NUMERIC, "belt_travel_axis_world"
    )
    assert speed_id >= 0 and axis_id >= 0
    speed_adr = int(updated_model.numeric_adr[speed_id])
    axis_adr = int(updated_model.numeric_adr[axis_id])
    assert np.isclose(float(updated_model.numeric_data[speed_adr]), 0.27, atol=1e-6)
    assert np.allclose(
        updated_model.numeric_data[axis_adr : axis_adr + 3],
        [1.0, 0.0, 0.0],
        atol=1e-5,
    )

    # Slide joint world axis matches edited belt_travel_axis.
    slide_jid = mujoco.mj_name2id(
        updated_model, mujoco.mjtObj.mjOBJ_JOINT, "conveyor_belt_slide"
    )
    assert slide_jid >= 0
    assert np.allclose(updated_data.xaxis[slide_jid], [1.0, 0.0, 0.0], atol=1e-4)


def _spawn_test_box_on_belt(
    scene_xml_path: Path,
    out_xml_path: Path,
    belt_center_world: np.ndarray,
    belt_top_z_world: float,
    *,
    box_half_size: float = 0.04,
) -> None:
    """Create a sibling XML in the same mujoco/ dir with a test rigid body on belt."""
    tree = ET.parse(scene_xml_path)
    root = tree.getroot()
    worldbody = root.find("worldbody")
    assert worldbody is not None

    # Spawn slightly above the belt top so it settles cleanly onto the belt surface.
    spawn_z = float(belt_top_z_world) + float(box_half_size) + 0.002
    pos_str = f"{belt_center_world[0]:.6f} {belt_center_world[1]:.6f} {spawn_z:.6f}"
    body_el = ET.SubElement(
        worldbody,
        "body",
        {
            "name": "test_parcel",
            "pos": pos_str,
        },
    )
    ET.SubElement(body_el, "freejoint", {"name": "test_parcel_free"})
    ET.SubElement(
        body_el,
        "geom",
        {
            "name": "test_parcel_geom",
            "type": "box",
            "size": f"{box_half_size} {box_half_size} {box_half_size}",
            "mass": "0.3",
            "friction": "1.0 0.005 0.0001",
            "rgba": "0.95 0.2 0.1 1",
        },
    )

    # Append 7 freejoint qpos components (pos + wxyz quat) to the home keyframe.
    key_el = root.find("./keyframe/key[@name='home']")
    assert key_el is not None
    qpos_suffix = (
        f" {belt_center_world[0]:.6f} {belt_center_world[1]:.6f} {spawn_z:.6f} 1 0 0 0"
    )
    key_el.set("qpos", key_el.attrib["qpos"] + qpos_suffix)
    tree.write(out_xml_path, encoding="utf-8", xml_declaration=False)


def _measure_parcel_transport(
    scene_with_box_xml: Path,
    *,
    expected_axis: np.ndarray,
    expected_speed_mps: float,
    belt_top_z_world: float,
    box_half_size: float = 0.04,
) -> None:
    from g1_scene_reconstructor.mujoco_runner import MujocoSceneRunner

    with MujocoSceneRunner(scene_with_box_xml) as runner:
        parcel_id = mujoco.mj_name2id(
            runner.model, mujoco.mjtObj.mjOBJ_BODY, "test_parcel"
        )
        assert parcel_id >= 0

        # Let parcel settle onto belt for 0.25 s, then measure over 1.25 s.
        runner.step_duration(0.25)
        pos_start = runner.data.xpos[parcel_id].copy()
        t_start = float(runner.data.time)

        runner.step_duration(1.25)
        pos_end = runner.data.xpos[parcel_id].copy()
        t_end = float(runner.data.time)

        disp = pos_end - pos_start
        dt = t_end - t_start
        assert dt > 1.0

        xy_disp = disp[:2]
        dist = float(np.linalg.norm(xy_disp))
        measured_speed = dist / dt
        assert abs(measured_speed - abs(expected_speed_mps)) < 0.015

        expected_dir = expected_axis[:2] / float(np.linalg.norm(expected_axis[:2]))
        if expected_speed_mps < 0.0:
            expected_dir = -expected_dir
        actual_dir = xy_disp / dist
        cos_ang = float(np.clip(np.dot(actual_dir, expected_dir), -1.0, 1.0))
        angle_err_deg = math.degrees(math.acos(cos_ang))
        assert angle_err_deg < 2.0

        # Parcel remains supported on top of the belt (not falling through or flying).
        expected_z = float(belt_top_z_world) + float(box_half_size)
        assert abs(float(pos_end[2]) - expected_z) < 0.008


def test_mujoco_runner_keeps_g1_upright_moves_belt_and_renders_rgbd(tmp_path: Path):
    """End-to-end headless MuJoCo verifies G1 stance, belt transport, RGB-D, & edits."""
    import cv2

    from g1_scene_reconstructor.cli import (
        export_scene_main,
        run_mujoco_scene_main,
    )
    from g1_scene_reconstructor.io import load_scene_meta
    from g1_scene_reconstructor.mujoco_runner import MujocoSceneRunner

    scene_dir = _build_reconstructed_volumetric_scene(tmp_path, name="sim")
    assert export_scene_main(["--scene", str(scene_dir)]) == 0

    meta = load_scene_meta(scene_dir / "scene_meta.yaml")
    scene_xml = scene_dir / "mujoco" / "scene.xml"

    # 1. Verify pinned G1 stays upright & renders 848x480 RGB-D from d435_color.
    with MujocoSceneRunner(scene_dir) as runner:
        pelvis_id = mujoco.mj_name2id(runner.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        torso_id = mujoco.mj_name2id(
            runner.model, mujoco.mjtObj.mjOBJ_BODY, "torso_link"
        )
        torso_pos_init = runner.data.xpos[torso_id].copy()
        torso_rot_init = Rotation.from_quat(
            runner.data.xquat[torso_id], scalar_first=True
        ).as_matrix()

        runner.step_duration(1.0)
        assert np.all(np.isfinite(runner.data.qpos))
        assert np.all(np.isfinite(runner.data.qvel))
        assert np.allclose(
            runner.data.xpos[pelvis_id], meta.T_world_pelvis[:3, 3], atol=1e-6
        )
        torso_drift = float(np.linalg.norm(runner.data.xpos[torso_id] - torso_pos_init))
        torso_rot_now = Rotation.from_quat(
            runner.data.xquat[torso_id], scalar_first=True
        ).as_matrix()
        torso_tilt_deg = math.degrees(
            Rotation.from_matrix(torso_rot_init.T @ torso_rot_now).magnitude()
        )
        assert torso_drift < 0.02
        assert torso_tilt_deg < 2.0

        checked_joints = []
        for jid in range(runner.model.njnt):
            jname = mujoco.mj_id2name(runner.model, mujoco.mjtObj.mjOBJ_JOINT, jid)
            if not jname or jname == "conveyor_belt_slide":
                continue
            qadr = int(runner.model.jnt_qposadr[jid])
            expected_angle = float(meta.standing_joints.get(jname, 0.0))
            assert abs(float(runner.data.qpos[qadr]) - expected_angle) < 0.06
            checked_joints.append(jname)
        assert len(checked_joints) == 31

        frame = runner.render_rgbd()
        assert frame.rgb.shape == (480, 848, 3)
        assert frame.rgb.dtype == np.uint8
        assert float(frame.rgb.std()) > 1.0
        assert frame.depth_m.shape == (480, 848)
        assert frame.depth_m.dtype == np.float32
        assert np.all(np.isfinite(frame.depth_m))
        assert 0.2 < float(frame.depth_m.min()) < 2.0

    # 2. Spawn test rigid body on belt and verify smooth translation along initial axis.
    belt_center = meta.conveyor_belt.T_world_belt[:3, 3]
    belt_axis_init = np.asarray(meta.conveyor_belt.belt_travel_axis, dtype=np.float64)
    belt_speed_init = float(meta.conveyor_belt.belt_speed_mps)
    spawn_xml_1 = scene_dir / "mujoco" / "scene_with_box_1.xml"
    _spawn_test_box_on_belt(
        scene_xml,
        spawn_xml_1,
        belt_center,
        meta.conveyor_belt.top_z_world,
    )
    _measure_parcel_transport(
        spawn_xml_1,
        expected_axis=belt_axis_init,
        expected_speed_mps=belt_speed_init,
        belt_top_z_world=meta.conveyor_belt.top_z_world,
    )

    # 3. Edit scene_meta.yaml (reverse/rotate axis, new speed, wider belt) & re-export.
    new_axis = [float(-belt_axis_init[0]), float(-belt_axis_init[1]), 0.0]
    new_speed = 0.22
    _edit_conveyor_meta(
        scene_dir,
        belt_travel_axis=new_axis,
        belt_speed_mps=new_speed,
        size_xyz=[1.40, 0.55, 0.05],
    )

    assert export_scene_main(["--scene", str(scene_dir)]) == 0
    meta_updated = load_scene_meta(scene_dir / "scene_meta.yaml")
    spawn_xml_2 = scene_dir / "mujoco" / "scene_with_box_2.xml"
    _spawn_test_box_on_belt(
        scene_xml,
        spawn_xml_2,
        meta_updated.conveyor_belt.T_world_belt[:3, 3],
        meta_updated.conveyor_belt.top_z_world,
    )
    _measure_parcel_transport(
        spawn_xml_2,
        expected_axis=np.asarray(new_axis, dtype=np.float64),
        expected_speed_mps=new_speed,
        belt_top_z_world=meta_updated.conveyor_belt.top_z_world,
    )

    # 4. CLI run_mujoco_scene --headless --save-rgbd saves rgb.png and depth_m.npy.
    rgbd_out = tmp_path / "rgbd_out"
    rc = run_mujoco_scene_main(
        [
            "--scene",
            str(scene_dir),
            "--headless",
            "--duration",
            "0.2",
            "--save-rgbd",
            str(rgbd_out),
        ]
    )
    assert rc == 0
    assert (rgbd_out / "rgb.png").is_file()
    assert (rgbd_out / "depth_m.npy").is_file()
    saved_rgb = cv2.imread(str(rgbd_out / "rgb.png"), cv2.IMREAD_COLOR)
    assert saved_rgb is not None and saved_rgb.shape == (480, 848, 3)
    saved_depth = np.load(rgbd_out / "depth_m.npy")
    assert saved_depth.shape == (480, 848) and saved_depth.dtype == np.float32


def test_mujoco_runner_interactive_viewer_loop(tmp_path: Path, monkeypatch):
    """Interactive viewer launches launch_passive, steps belt, and exits cleanly."""
    import mujoco.viewer

    from g1_scene_reconstructor.mujoco_export import export_mujoco_scene
    from g1_scene_reconstructor.mujoco_runner import (
        MujocoSceneRunner,
        run_mujoco_scene,
    )
    from g1_scene_reconstructor.pipeline import reconstruct_scene
    from g1_scene_reconstructor.types import ReconstructionConfig
    from tests.fixtures import create_synthetic_raw_capture

    capture_dir, _ = create_synthetic_raw_capture(
        tmp_path / "raw_viewer",
        include_self_returns=False,
        include_obstacles=False,
    )
    scene_dir = tmp_path / "scene_viewer"
    reconstruct_scene(capture_dir, scene_dir, ReconstructionConfig())
    export_mujoco_scene(scene_dir)

    class _FakeViewerHandle:
        def __init__(self, max_frames: int = 3) -> None:
            self.max_frames = max_frames
            self.sync_calls = 0
            self.lock_calls = 0
            self._locked = False

        def is_running(self) -> bool:
            return self.sync_calls < self.max_frames

        @contextmanager
        def lock(self):
            self.lock_calls += 1
            self._locked = True
            try:
                yield
            finally:
                self._locked = False

        def sync(self) -> None:
            assert not self._locked
            self.sync_calls += 1

        def __enter__(self) -> "_FakeViewerHandle":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    fake_handle = _FakeViewerHandle(max_frames=3)
    monkeypatch.setattr(
        mujoco.viewer,
        "launch_passive",
        lambda model, data: fake_handle,
    )

    result = run_mujoco_scene(scene_dir, headless=False)
    assert result is None
    assert fake_handle.lock_calls == 3
    assert fake_handle.sync_calls == 3

    batched_handle = _FakeViewerHandle(max_frames=3)
    monkeypatch.setattr(
        mujoco.viewer,
        "launch_passive",
        lambda model, data: batched_handle,
    )
    with MujocoSceneRunner(scene_dir) as runner:
        steps_taken = runner.run_interactive(realtime=False, render_hz=60.0)
        assert steps_taken == 24
        assert batched_handle.lock_calls == 3
        assert batched_handle.sync_calls == 3

    cutoff_handle = _FakeViewerHandle(max_frames=10)
    monkeypatch.setattr(
        mujoco.viewer,
        "launch_passive",
        lambda model, data: cutoff_handle,
    )
    with MujocoSceneRunner(scene_dir) as runner:
        steps_taken = runner.run_interactive(
            duration_s=0.006, realtime=False, render_hz=60.0
        )
        assert steps_taken == 3
        assert cutoff_handle.lock_calls == 1
        assert cutoff_handle.sync_calls == 1

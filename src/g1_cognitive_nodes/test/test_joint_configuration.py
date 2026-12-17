"""Tests validating the static joint configuration of G1TelemetryListener.

These tests verify that joint names, counts, ordering, and groupings match
the Unitree G1 29-DOF body + 14-DOF Dex3-1 hand specification.
"""

import pytest

from g1_cognitive_nodes.g1_telemetry_listener import G1TelemetryListener


class TestJointCounts:
    """Verify the correct number of joints are defined."""

    @pytest.fixture(autouse=True)
    def node(self):
        self._node = G1TelemetryListener()
        yield
        self._node.destroy_node()

    def test_body_joint_count_is_29(self):
        assert len(self._node.body_joints) == 29

    def test_hand_joint_count_is_14(self):
        assert len(self._node.hand_joints) == 14

    def test_total_joint_count_is_43(self):
        all_joints = self._node.body_joints + self._node.hand_joints
        assert len(all_joints) == 43

    def test_no_duplicate_joint_names(self):
        all_joints = self._node.body_joints + self._node.hand_joints
        assert len(all_joints) == len(set(all_joints)), (
            f"Duplicate joint names found: "
            f"{[j for j in all_joints if all_joints.count(j) > 1]}"
        )


class TestBodyJointGroups:
    """Verify body joints contain the expected anatomical groups."""

    @pytest.fixture(autouse=True)
    def node(self):
        self._node = G1TelemetryListener()
        yield
        self._node.destroy_node()

    def test_left_leg_joints_present(self):
        expected = [
            "left_hip_pitch_joint",
            "left_hip_roll_joint",
            "left_hip_yaw_joint",
            "left_knee_joint",
            "left_ankle_pitch_joint",
            "left_ankle_roll_joint",
        ]
        for joint in expected:
            assert joint in self._node.body_joints, f"Missing left leg joint: {joint}"

    def test_right_leg_joints_present(self):
        expected = [
            "right_hip_pitch_joint",
            "right_hip_roll_joint",
            "right_hip_yaw_joint",
            "right_knee_joint",
            "right_ankle_pitch_joint",
            "right_ankle_roll_joint",
        ]
        for joint in expected:
            assert joint in self._node.body_joints, f"Missing right leg joint: {joint}"

    def test_waist_joints_present(self):
        expected = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
        for joint in expected:
            assert joint in self._node.body_joints, f"Missing waist joint: {joint}"

    def test_left_arm_joints_present(self):
        expected = [
            "left_shoulder_pitch_joint",
            "left_shoulder_roll_joint",
            "left_shoulder_yaw_joint",
            "left_elbow_joint",
            "left_wrist_roll_joint",
            "left_wrist_pitch_joint",
            "left_wrist_yaw_joint",
        ]
        for joint in expected:
            assert joint in self._node.body_joints, f"Missing left arm joint: {joint}"

    def test_right_arm_joints_present(self):
        expected = [
            "right_shoulder_pitch_joint",
            "right_shoulder_roll_joint",
            "right_shoulder_yaw_joint",
            "right_elbow_joint",
            "right_wrist_roll_joint",
            "right_wrist_pitch_joint",
            "right_wrist_yaw_joint",
        ]
        for joint in expected:
            assert joint in self._node.body_joints, f"Missing right arm joint: {joint}"

    def test_bilateral_symmetry(self):
        """Left/right body joints should be mirrored (left_ ↔ right_)."""
        left_joints = [j for j in self._node.body_joints if j.startswith("left_")]
        right_joints = [j for j in self._node.body_joints if j.startswith("right_")]
        assert (
            len(left_joints) == 13
        ), f"Expected 13 left body joints, got {len(left_joints)}"
        assert len(left_joints) == len(
            right_joints
        ), f"Asymmetry: {len(left_joints)} left vs {len(right_joints)} right"
        # Every left joint should have a right counterpart
        prefix_len = len("left_")
        for lj in left_joints:
            rj = "right_" + lj[prefix_len:]
            assert rj in right_joints, f"No right counterpart for {lj}"


class TestBodyJointOrdering:
    """Verify joints appear in the expected hardware index order."""

    @pytest.fixture(autouse=True)
    def node(self):
        self._node = G1TelemetryListener()
        yield
        self._node.destroy_node()

    def test_left_leg_is_first_group(self):
        """Left leg joints (indices 0-5) come first."""
        assert self._node.body_joints[0] == "left_hip_pitch_joint"
        assert self._node.body_joints[5] == "left_ankle_roll_joint"

    def test_right_leg_is_second_group(self):
        """Right leg joints (indices 6-11) come second."""
        assert self._node.body_joints[6] == "right_hip_pitch_joint"
        assert self._node.body_joints[11] == "right_ankle_roll_joint"

    def test_waist_is_third_group(self):
        """Waist joints (indices 12-14) come third."""
        assert self._node.body_joints[12] == "waist_yaw_joint"
        assert self._node.body_joints[14] == "waist_pitch_joint"

    def test_left_arm_is_fourth_group(self):
        """Left arm joints (indices 15-21) come fourth."""
        assert self._node.body_joints[15] == "left_shoulder_pitch_joint"
        assert self._node.body_joints[21] == "left_wrist_yaw_joint"

    def test_right_arm_is_fifth_group(self):
        """Right arm joints (indices 22-28) come fifth."""
        assert self._node.body_joints[22] == "right_shoulder_pitch_joint"
        assert self._node.body_joints[28] == "right_wrist_yaw_joint"


class TestHandJoints:
    """Verify hand joint configuration."""

    @pytest.fixture(autouse=True)
    def node(self):
        self._node = G1TelemetryListener()
        yield
        self._node.destroy_node()

    def test_left_hand_joints_present(self):
        expected = [
            "left_hand_thumb_0_joint",
            "left_hand_thumb_1_joint",
            "left_hand_thumb_2_joint",
            "left_hand_index_0_joint",
            "left_hand_index_1_joint",
            "left_hand_middle_0_joint",
            "left_hand_middle_1_joint",
        ]
        for joint in expected:
            assert joint in self._node.hand_joints, f"Missing left hand joint: {joint}"

    def test_right_hand_joints_present(self):
        expected = [
            "right_hand_thumb_0_joint",
            "right_hand_thumb_1_joint",
            "right_hand_thumb_2_joint",
            "right_hand_index_0_joint",
            "right_hand_index_1_joint",
            "right_hand_middle_0_joint",
            "right_hand_middle_1_joint",
        ]
        for joint in expected:
            assert joint in self._node.hand_joints, f"Missing right hand joint: {joint}"

    def test_left_hand_before_right_hand(self):
        """Left hand joints should appear before right hand joints."""
        first_right = None
        for i, j in enumerate(self._node.hand_joints):
            if j.startswith("right_hand_"):
                first_right = i
                break
        assert first_right is not None, "No right hand joints found"
        assert first_right > 0, "Expected left hand joints before right hand joints"
        # Joints before first_right must be left hand; all remaining must be right hand
        for j in self._node.hand_joints[:first_right]:
            assert j.startswith("left_hand_"), f"Expected left hand joint, got: {j}"
        for j in self._node.hand_joints[first_right:]:
            assert j.startswith("right_hand_"), f"Expected right hand joint, got: {j}"

    def test_seven_joints_per_hand(self):
        left = [j for j in self._node.hand_joints if j.startswith("left_hand_")]
        right = [j for j in self._node.hand_joints if j.startswith("right_hand_")]
        assert len(left) == 7, f"Expected 7 left hand joints, got {len(left)}"
        assert len(right) == 7, f"Expected 7 right hand joints, got {len(right)}"

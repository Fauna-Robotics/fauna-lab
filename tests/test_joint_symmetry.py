# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the joint-symmetry tables and index resolver."""

from __future__ import annotations

import pytest

from fauna_lab.envs.joint_symmetry import (
    LEFT_RIGHT_TAGS,
    MIRRORED_MEDIAL_JOINTS,
    UNMIRRORED_BILATERAL_JOINTS,
    JointSymmetryIndices,
    get_joint_symmetry_indices,
    get_left_right_idx,
    get_robot_type,
)

# Minimal 27-DoF Sprout-style joint list. Order doesn't have to match the real
# robot for these tests — get_left_right_idx works on substrings, not positions.
_SPROUT_JOINTS_27 = [
    # 0-7: pelvis / waist / neck (medial + bilateral hip prefixes)
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "waist_pitch_joint",
    "waist_yaw_joint",
    # 8-15: knees, ankles, more
    "left_knee_joint",
    "right_knee_joint",
    "left_ankle_joint",
    "right_ankle_joint",
    "neck_yaw_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    # 16-26: arm joints
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_gripper_joint",
    "right_gripper_joint",
]


class TestGetRobotType:
    def test_27_dof_is_sprout(self) -> None:
        names = ["j" + str(i) for i in range(27)]
        assert get_robot_type(names) == "sprout"

    def test_unsupported_count_raises(self) -> None:
        with pytest.raises(ValueError, match="Unsupported"):
            get_robot_type(["a", "b", "c"])


class TestGetLeftRightIdx:
    def test_finds_paired_indices(self) -> None:
        names = ["left_a", "right_a", "left_b", "right_b", "medial"]
        left_idx, right_idx, mleft, mright = get_left_right_idx(
            names, left_tag="left_", right_tag="right_", unmirrored_bilateral_joints=[]
        )
        # All 'left_*' indices, paired with their 'right_*' counterparts.
        assert left_idx == [0, 2]
        assert right_idx == [1, 3]
        # Nothing in unmirrored list, so all bilaterals are mirrored.
        assert mleft == left_idx
        assert mright == right_idx

    def test_unmirrored_bilateral_excluded_from_mirror_set(self) -> None:
        names = ["left_a", "right_a", "left_b", "right_b"]
        left_idx, right_idx, mleft, mright = get_left_right_idx(
            names,
            left_tag="left_",
            right_tag="right_",
            unmirrored_bilateral_joints=["left_a", "right_a"],
        )
        # Swap indices stay full; mirror set excludes a.
        assert left_idx == [0, 2]
        assert right_idx == [1, 3]
        assert mleft == [2]
        assert mright == [3]


class TestGetJointSymmetryIndices:
    def test_sprout_layout_resolves(self) -> None:
        out = get_joint_symmetry_indices(_SPROUT_JOINTS_27, "sprout")
        # Returns a frozen dataclass with attribute access.
        assert hasattr(out, "mirrored_medial_idx")
        assert hasattr(out, "left_idx")
        assert hasattr(out, "right_idx")
        assert hasattr(out, "mirrored_left_idx")
        assert hasattr(out, "mirrored_right_idx")
        # Medial set: exactly the 'waist_yaw' and 'neck_yaw' indices for Sprout.
        medial_names = {_SPROUT_JOINTS_27[i] for i in out.mirrored_medial_idx}
        assert medial_names == {"waist_yaw_joint", "neck_yaw_joint"}
        # left_idx and right_idx are parallel and same length.
        assert len(out.left_idx) == len(out.right_idx)
        # Unmirrored shoulder_pitch is in left_idx but NOT mirrored_left_idx.
        sp_idx = _SPROUT_JOINTS_27.index("left_shoulder_pitch_joint")
        assert sp_idx in out.left_idx
        assert sp_idx not in out.mirrored_left_idx
        # shoulder_roll IS in mirrored_left_idx (not in unmirrored list).
        sr_idx = _SPROUT_JOINTS_27.index("left_shoulder_roll_joint")
        assert sr_idx in out.mirrored_left_idx

    def test_returns_frozen_dataclass(self) -> None:
        import dataclasses

        out = get_joint_symmetry_indices(_SPROUT_JOINTS_27, "sprout")
        assert isinstance(out, JointSymmetryIndices)
        with pytest.raises(dataclasses.FrozenInstanceError):
            out.left_idx = []  # type: ignore[misc]


class TestPerVariantTables:
    def test_all_variants_have_consistent_keys(self) -> None:
        # Every variant key in medial/tags must also appear in unmirrored.
        medial_keys = set(MIRRORED_MEDIAL_JOINTS.keys())
        unmirrored_keys = set(UNMIRRORED_BILATERAL_JOINTS.keys())
        tag_keys = set(LEFT_RIGHT_TAGS.keys())
        assert medial_keys == tag_keys
        assert medial_keys <= unmirrored_keys

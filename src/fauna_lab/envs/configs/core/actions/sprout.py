# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import copy

from isaaclab.utils import configclass

from fauna_lab.envs.mdp.actions.compliant import CompliantJointPositionActionCfg

TELEOP_SPROUT_RIGHT_ARM_JOINT_NAMES = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_pitch_joint",
    "right_wrist_roll_joint",
]


TELEOP_SPROUT_LEFT_ARM_JOINT_NAMES = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_pitch_joint",
    "left_wrist_roll_joint",
]


TELEOP_SPROUT_WAIST_JOINT_NAME = [
    ".*waist_yaw.*",
]


TELEOP_SPROUT_GRIPPER_JOINT_NAMES = [
    ".*gripper.*",
]


TELEOP_SPROUT_NECK_JOINT_NAMES = [".*neck.*"]


TELEOP_SPROUT_JOINT_NAMES = (
    TELEOP_SPROUT_LEFT_ARM_JOINT_NAMES
    + TELEOP_SPROUT_RIGHT_ARM_JOINT_NAMES
    + TELEOP_SPROUT_WAIST_JOINT_NAME
    + TELEOP_SPROUT_GRIPPER_JOINT_NAMES
    + TELEOP_SPROUT_NECK_JOINT_NAMES
)


FULL_RANGE = (-6.284, 6.284)  # Guaranteed full range for the joints in radians


RANGES_SPROUT = {
    "teleop_arms_in_front": {
        ".*right_shoulder_pitch.*": (-2.531, -0.654),
        ".*left_shoulder_pitch.*": (-2.531, -0.654),
        ".*right_shoulder_roll.*": (-0.410, 2.705),
        ".*left_shoulder_roll.*": (-2.705, 0.410),
        ".*waist_yaw.*": FULL_RANGE,
    },
    "teleop_arms_in_front_upper_body": {
        ".*right_shoulder_pitch.*": (-2.531, -0.654),
        ".*left_shoulder_pitch.*": (-2.531, -0.654),
        ".*right_shoulder_roll.*": (-0.410, 2.705),
        ".*left_shoulder_roll.*": (-2.705, 0.410),
        ".*right_elbow.*": FULL_RANGE,
        ".*left_elbow.*": FULL_RANGE,
        ".*right_wrist_roll.*": FULL_RANGE,
        ".*left_wrist_roll.*": FULL_RANGE,
        ".*right_wrist_pitch.*": FULL_RANGE,
        ".*left_wrist_pitch.*": FULL_RANGE,
        ".*right_shoulder_yaw.*": FULL_RANGE,
        ".*left_shoulder_yaw.*": FULL_RANGE,
        ".*right_gripper.*": FULL_RANGE,
        ".*left_gripper.*": FULL_RANGE,
        ".*waist_yaw.*": FULL_RANGE,
        ".*neck_yaw.*": FULL_RANGE,
        ".*neck_pitch.*": FULL_RANGE,
    },
    "teleop_arms_high": {
        ".*right_shoulder_pitch.*": (-2.531, -1.500),
        ".*left_shoulder_pitch.*": (-2.531, -1.500),
        ".*right_shoulder_roll.*": (-0.410, 2.705),  # Different due to a different joint zero calibration.
        ".*left_shoulder_roll.*": (-2.705, 0.410),
        ".*waist_yaw.*": FULL_RANGE,
    },
    "teleop_arms_high_elbows_bent": {
        ".*right_shoulder_pitch.*": (-2.531, -1.500),
        ".*left_shoulder_pitch.*": (-2.531, -1.500),
        ".*right_shoulder_roll.*": (-0.7853975, 6.28),
        ".*left_shoulder_roll.*": (-6.28, 0.7853975),
        ".*left_shoulder_yaw.*": (0.0, 6.28),
        ".*right_shoulder_yaw.*": (0.0, 6.28),
        ".*left_elbow.*": (-0.960, 0.960),
        ".*right_elbow.*": (-0.960, 0.960),
        ".*waist_yaw.*": FULL_RANGE,
    },
    "upper_body": {
        ".*left_shoulder_pitch.*": FULL_RANGE,
        ".*right_shoulder_pitch.*": FULL_RANGE,
        ".*left_shoulder_roll.*": FULL_RANGE,
        ".*right_shoulder_roll.*": FULL_RANGE,
        ".*waist_yaw.*": FULL_RANGE,
        ".*left_shoulder_yaw.*": FULL_RANGE,
        ".*right_shoulder_yaw.*": FULL_RANGE,
        ".*left_elbow.*": FULL_RANGE,
        ".*right_elbow.*": FULL_RANGE,
        ".*left_wrist_pitch.*": FULL_RANGE,
        ".*right_wrist_pitch.*": FULL_RANGE,
        ".*left_wrist_roll.*": FULL_RANGE,
        ".*right_wrist_roll.*": FULL_RANGE,
        ".*left_gripper.*": FULL_RANGE,
        ".*right_gripper.*": FULL_RANGE,
        ".*neck_yaw.*": FULL_RANGE,
        ".*neck_pitch.*": FULL_RANGE,
    },
}


COMPLIANT_ACTIONS_NOISE_GROUPS_SPROUT = [
    CompliantJointPositionActionCfg.GaussianRandomWalkCfg(
        proportion_envs=0.9,
        fraction_controlled=0.9,
        mean=0.0,
        scale=0.05,
        joint_ranges=RANGES_SPROUT["upper_body"],
    ),
    CompliantJointPositionActionCfg.GaussianRandomWalkCfg(
        proportion_envs=0.1,
        fraction_controlled=0.0,
        mean=0.0,
        scale=0.05,
        joint_ranges=RANGES_SPROUT["teleop_arms_in_front"],
    ),
    CompliantJointPositionActionCfg.GaussianRandomWalkCfg(
        proportion_envs=0.1,
        fraction_controlled=0.0,
        mean=0.02,
        scale=0.01,
        joint_ranges=RANGES_SPROUT["teleop_arms_in_front"],
    ),
    CompliantJointPositionActionCfg.GaussianRandomWalkCfg(
        proportion_envs=0.1,
        fraction_controlled=0.0,
        mean=0.0,
        scale=0.05,
        joint_ranges=RANGES_SPROUT["teleop_arms_in_front_upper_body"],
    ),
    CompliantJointPositionActionCfg.GaussianRandomWalkCfg(
        proportion_envs=0.1,
        fraction_controlled=0.0,
        mean=0.00,
        scale=0.05,
        joint_ranges=RANGES_SPROUT["teleop_arms_high"],
    ),
    CompliantJointPositionActionCfg.GaussianRandomWalkCfg(
        proportion_envs=0.1,
        fraction_controlled=0.0,
        mean=0.02,
        scale=0.01,
        joint_ranges=RANGES_SPROUT["teleop_arms_high"],
    ),
    CompliantJointPositionActionCfg.GaussianRandomWalkCfg(
        proportion_envs=0.1,
        fraction_controlled=0.0,
        mean=0.02,
        scale=0.01,
        joint_ranges=RANGES_SPROUT["teleop_arms_high_elbows_bent"],
    ),
    CompliantJointPositionActionCfg.GaussianRandomWalkCfg(
        proportion_envs=0.1,
        fraction_controlled=0.0,
        mean=0.00,
        scale=0.05,
        joint_ranges=RANGES_SPROUT["upper_body"],
    ),
    CompliantJointPositionActionCfg.GaussianRandomWalkCfg(
        proportion_envs=0.1,
        fraction_controlled=0.0,
        mean=0.03,
        scale=0.01,
        joint_ranges=RANGES_SPROUT["upper_body"],
    ),
]


@configclass
class SproutCompliantActionsCfg:
    """Action specifications for the MDP."""

    joint_pos = CompliantJointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        teleop_joint_names=copy.deepcopy(TELEOP_SPROUT_JOINT_NAMES),
        scale=0.25,
        use_default_offset=True,
        noise_groups=copy.deepcopy(COMPLIANT_ACTIONS_NOISE_GROUPS_SPROUT),
    )

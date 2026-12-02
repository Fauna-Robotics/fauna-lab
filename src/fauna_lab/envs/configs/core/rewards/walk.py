# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import isaaclab_tasks.core.velocity.mdp as mdp  # type: ignore
from isaaclab.managers import RewardTermCfg as RewTerm  # type: ignore
from isaaclab.managers import SceneEntityCfg  # type: ignore
from isaaclab.utils import configclass  # type: ignore

import fauna_lab.envs.mdp.rewards as fauna_rewards


@configclass
class WalkRewardsCfg:
    """Reward terms for the MDP."""

    track_lin_vel_xy_exp = RewTerm(
        func=fauna_rewards.track_lin_vel_xy_exp,
        weight=1.5,
        params={
            "command_name": "base_velocity",
            "std": math.sqrt(0.25),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*torso.*"),
        },
    )
    track_ang_vel_z_exp = RewTerm(
        func=fauna_rewards.track_ang_vel_z_exp,
        weight=1.0,
        params={
            "command_name": "base_velocity",
            "std": math.sqrt(0.25),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*torso.*"),
        },
    )

    dof_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-0.0002)
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
    second_order_difference_l2 = RewTerm(func=fauna_rewards.second_order_difference_l2, weight=-0.05)
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-50.0)

    joint_deviation_l1 = RewTerm(func=mdp.joint_deviation_l1, weight=-0.0)
    hip_deviation_l1 = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*hip.*roll.*")},
    )
    tight_deviation_l1 = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.2,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names="(.*knee.*|.*hip.*|.*shoulder.*|.*waist.*|.*thigh.*)",
            )
        },
    )
    loose_deviation_l1 = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.01,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names="(.*ankle.*)")},
    )

    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-1)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)

    self_collision = RewTerm(
        func=fauna_rewards.self_collision,
        weight=-100.0,
        params={
            "left_sensor_cfg": SceneEntityCfg("left_foot_contact_forces"),
            "right_sensor_cfg": SceneEntityCfg("right_foot_contact_forces"),
        },
    )

    feet_air_time = RewTerm(
        func=mdp.feet_air_time_positive_biped,
        weight=0.5,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*foot.*"),
            "command_name": "base_velocity",
            "threshold": 0.6,
        },
    )

    both_feet_in_air = RewTerm(
        func=fauna_rewards.all_limbs_in_air,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*foot.*"),
        },
    )

    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.25,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*foot.*"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*foot.*"),
        },
    )
    foot_clearance = RewTerm(
        func=fauna_rewards.raycast_foot_clearance,
        weight=0.5,
        params={
            "sensor_cfg_1": SceneEntityCfg("left_foot_height_scanner"),
            "sensor_cfg_2": SceneEntityCfg("right_foot_height_scanner"),
            "asset_cfg_1": SceneEntityCfg("robot", body_names=".*left_foot.*"),
            "asset_cfg_2": SceneEntityCfg("robot", body_names=".*right_foot.*"),
            "std": 0.05,
            "tanh_mult": 2.0,
            "target_height": 0.13,
        },
    )

    alive = RewTerm(func=mdp.is_alive, weight=1.0)
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)


@configclass
class SproutWalkRewardsCfg(WalkRewardsCfg):
    """Sprout-specific walk rewards with tuned weights and commanded deviation funcs."""

    track_lin_vel_xy_exp = RewTerm(
        func=fauna_rewards.track_lin_vel_xy_exp,
        weight=2.0,
        params={
            "command_name": "base_velocity",
            "std": math.sqrt(0.25),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*torso.*"),
        },
    )
    track_ang_vel_z_exp = RewTerm(
        func=fauna_rewards.track_ang_vel_z_exp,
        weight=1.5,
        params={
            "command_name": "base_velocity",
            "std": math.sqrt(0.25),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*torso.*"),
        },
    )
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.2)
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.5,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*foot.*"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*foot.*"),
        },
    )
    foot_clearance = RewTerm(
        func=fauna_rewards.raycast_foot_clearance,
        weight=2.0,
        params={
            "sensor_cfg_1": SceneEntityCfg("left_foot_height_scanner"),
            "sensor_cfg_2": SceneEntityCfg("right_foot_height_scanner"),
            "asset_cfg_1": SceneEntityCfg("robot", body_names=".*left_foot.*"),
            "asset_cfg_2": SceneEntityCfg("robot", body_names=".*right_foot.*"),
            "std": 0.05,
            "tanh_mult": 2.0,
            "target_height": 0.13,
        },
    )
    tight_deviation_l1 = RewTerm(
        func=fauna_rewards.commanded_joint_deviation_l1,
        weight=-0.2,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names="(.*knee.*|.*hip.*|.*shoulder.*|.*waist.*|.*neck.*|.*elbow.*|.*wrist.*|.*gripper.*|.*ankle.*)",
            )
        },
    )
    loose_deviation_l1 = RewTerm(
        func=fauna_rewards.commanded_joint_deviation_l1,
        weight=-0.01,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names="(.*ankle.*)")},
    )


@configclass
class SproutCompliantWalkRewardsCfg(SproutWalkRewardsCfg):
    """Compliant walk rewards: compliant action funcs, pelvis tracking, constellation velocity."""

    action_rate_l2 = RewTerm(func=fauna_rewards.compliant_first_order_difference_l2, weight=-0.05)
    second_order_difference_l2 = RewTerm(func=fauna_rewards.compliant_second_order_difference_l2, weight=-0.05)
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=0.0)
    track_lin_vel_xy_exp = RewTerm(
        func=fauna_rewards.track_lin_vel_xy_exp,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "std": math.sqrt(0.25),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*pelvis.*"),
            "yaw_only": True,
        },
    )
    track_ang_vel_z_exp = RewTerm(
        func=fauna_rewards.track_ang_vel_z_exp,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "std": math.sqrt(0.25),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*pelvis.*"),
            "yaw_only": True,
        },
    )
    action_exceeds_limits = RewTerm(
        func=fauna_rewards.action_exceeds_joint_limits,
        weight=-0.5,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*gripper.*"),
            "action_name": "joint_pos",
        },
    )
    prevent_leaning_back = RewTerm(
        func=fauna_rewards.lean_back,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*torso.*"),
            "threshold": -0.05,
        },
    )
    constellation = RewTerm(
        func=fauna_rewards.track_vel_constellation,
        weight=3.5,
        params={
            "command_name": "base_velocity",
            "std": math.sqrt(0.25) / 50,
            "asset_cfg": SceneEntityCfg("robot", body_names=".*pelvis.*"),
            "n_points": 8,
            "radius": 0.5,
        },
    )
    tight_ankle = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.3,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=".*ankle.*",
            )
        },
    )

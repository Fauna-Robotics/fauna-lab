# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import isaaclab_tasks.core.velocity.mdp as mdp  # type: ignore
from isaaclab.managers import ObservationGroupCfg as ObsGroup  # type: ignore
from isaaclab.managers import ObservationTermCfg as ObsTerm  # type: ignore
from isaaclab.managers import SceneEntityCfg  # type: ignore
from isaaclab.utils import configclass  # type: ignore
from isaaclab.utils.noise import UniformNoiseCfg as Unoise  # type: ignore

from fauna_lab.envs.mdp.observations.body import masses
from fauna_lab.envs.mdp.observations.common import create_delayed_obs_function, default_pose, imu_projected_gravity
from fauna_lab.envs.mdp.observations.sensors import height_scan_nan_safe


########################## Blind based policies ##########################
@configclass
class WalkPolicyCfg(ObsGroup):
    velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})

    base_ang_vel = ObsTerm(
        func=create_delayed_obs_function(mdp.imu_ang_vel, "ang_vel_delay_buffer"),
        noise=Unoise(n_min=-0.2, n_max=0.2),
        params={
            "asset_cfg": SceneEntityCfg("imu"),
            "min_num_time_lags": 0,
            "max_num_time_lags": 1,
        },
    )

    projected_gravity = ObsTerm(
        func=create_delayed_obs_function(imu_projected_gravity, "proj_gravity_delay_buffer"),
        noise=Unoise(n_min=-0.05, n_max=0.05),
        params={
            "asset_cfg": SceneEntityCfg("imu"),
            "min_num_time_lags": 0,
            "max_num_time_lags": 1,
        },
    )

    joint_pos = ObsTerm(
        func=create_delayed_obs_function(mdp.joint_pos_rel, "joint_pos_delay_buffer"),
        noise=Unoise(n_min=-0.01, n_max=0.01),
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "min_num_time_lags": 0,
            "max_num_time_lags": 1,
        },
    )

    joint_vel = ObsTerm(
        create_delayed_obs_function(mdp.joint_vel_rel, "joint_vel_delay_buffer"),
        noise=Unoise(n_min=-1.0, n_max=1.0),
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "min_num_time_lags": 0,
            "max_num_time_lags": 1,
        },
    )

    last_actions = ObsTerm(func=mdp.last_action)

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True


@configclass
class WalkCriticCfg(WalkPolicyCfg):
    base_lin_vel = ObsTerm(func=mdp.base_lin_vel)

    left_foot_height_scan = ObsTerm(
        func=height_scan_nan_safe,
        params={"sensor_cfg": SceneEntityCfg("left_foot_height_scanner")},
        clip=(-1.0, 1.0),
    )

    right_foot_height_scan = ObsTerm(
        func=height_scan_nan_safe,
        params={"sensor_cfg": SceneEntityCfg("right_foot_height_scanner")},
        clip=(-1.0, 1.0),
    )

    default_joint_pos = ObsTerm(func=default_pose)

    mass = ObsTerm(func=masses)

    height_scan = ObsTerm(
        func=height_scan_nan_safe,
        params={"sensor_cfg": SceneEntityCfg("height_scanner")},
        clip=(-1.0, 1.0),
    )

    def __post_init__(self):
        super().__post_init__()
        self.enable_corruption = False

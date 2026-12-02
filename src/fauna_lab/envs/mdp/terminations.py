# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Termination functions."""

import torch
from isaaclab.assets import Articulation
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg

ROBOT = SceneEntityCfg("robot")


def joint_pos_out_of_limit(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = ROBOT) -> torch.Tensor:
    """Terminate when the asset's joint positions are outside of the soft joint
    limits."""
    asset: Articulation = env.scene[asset_cfg.name]
    out_of_upper_limits = torch.any(
        asset.data.joint_pos[:, asset_cfg.joint_ids] > asset.data.soft_joint_pos_limits[:, asset_cfg.joint_ids, 1],
        dim=1,
    )
    out_of_lower_limits = torch.any(
        asset.data.joint_pos[:, asset_cfg.joint_ids] < asset.data.soft_joint_pos_limits[:, asset_cfg.joint_ids, 0],
        dim=1,
    )
    return torch.logical_or(out_of_upper_limits, out_of_lower_limits)


def robot_state_diverged(
    env: ManagerBasedRLEnv, max_joint_vel: float = 1.0e4, asset_cfg: SceneEntityCfg = ROBOT
) -> torch.Tensor:
    """Terminate envs whose physics state blew up: any non-finite root or joint state, or a
    joint speed above ``max_joint_vel`` (rad/s or m/s).

    A diverged env otherwise runs on to its timeout, since comparisons against NaN never
    trigger the task's own terminations, and its rewards overflow into the rollout.
    """
    data = env.scene[asset_cfg.name].data
    state = torch.cat(
        (data.root_pos_w, data.root_quat_w, data.root_lin_vel_w, data.root_ang_vel_w, data.joint_pos, data.joint_vel),
        dim=-1,
    )
    nonfinite = ~torch.isfinite(state).all(dim=-1)
    return nonfinite | (data.joint_vel.abs() > max_joint_vel).any(dim=-1)

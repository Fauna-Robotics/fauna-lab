# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
import torch  # type: ignore
from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg

from .common import (
    ROBOT,
    _get_commanded_target_pose,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def commanded_joint_deviation_l1(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = ROBOT) -> torch.Tensor:
    """Penalize joint positions that deviate from the commanded target pose."""
    asset = env.scene[asset_cfg.name]
    target = _get_commanded_target_pose(env, asset_cfg, asset_cfg.joint_ids)
    angle = asset.data.joint_pos[:, asset_cfg.joint_ids] - target
    return torch.sum(torch.abs(angle), dim=1)


def lean_back(env, asset_cfg: SceneEntityCfg, threshold: float = -0.05, dim: int = 0) -> torch.Tensor:
    """Penalize leaning back by checking the angle of the torso."""
    asset: RigidObject = env.scene[asset_cfg.name]
    if isinstance(asset_cfg.body_ids, slice):  # Use root angular velocity
        projected_gravity = asset.data.projected_gravity_b
    else:
        assert len(asset_cfg.body_ids) == 1, "Only supports single bodies"
        quat_w = asset.data.body_quat_w[:, asset_cfg.body_ids, :].squeeze(1)
        gravity_dir = torch.tensor([0, 0, -1], dtype=torch.float, device=env.device)
        expanded_gravity_dir = gravity_dir.expand(quat_w.shape[0], -1)

        # Compute the projected gravity direction in the IMU frame
        projected_gravity = math_utils.quat_apply_inverse(quat_w, expanded_gravity_dir)
    return projected_gravity[:, dim] < threshold

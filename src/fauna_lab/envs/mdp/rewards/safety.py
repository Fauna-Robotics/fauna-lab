# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch  # type: ignore
from isaaclab.managers import SceneEntityCfg

from fauna_lab.envs.utils.entity_ids import id_list

from .common import ROBOT


def _force_matrix_torch(contact_sensor) -> torch.Tensor:
    """Return the sensor's force_matrix_w as a torch tensor (Newton ProxyArray)."""
    fm = contact_sensor.data.force_matrix_w
    if hasattr(fm, "torch"):
        fm = fm.torch
    return fm


def self_collision(
    env,
    left_sensor_cfg: SceneEntityCfg,
    right_sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Terminate when the contact force on the sensor exceeds the force threshold."""
    # Filtered contacts only, not the net forces. force_matrix_w is
    # (N, S, F, 3) -- envs, sensors, filter objects, force components; reduce
    # every non-batch dim.
    left_fm = _force_matrix_torch(env.scene.sensors[left_sensor_cfg.name])
    right_fm = _force_matrix_torch(env.scene.sensors[right_sensor_cfg.name])
    left_contact = (left_fm != 0).flatten(start_dim=1).any(dim=1)
    right_contact = (right_fm != 0).flatten(start_dim=1).any(dim=1)

    return left_contact | right_contact


def action_exceeds_joint_limits(env, asset_cfg=ROBOT, action_name: str = "joint_pos", pad: float = 0.0):
    """Count joints commanded past their position limits, per env.

    ``prev_action`` is in the policy's action space, ``asset_cfg.joint_ids`` are
    articulation indices; they coincide only for full-control terms. Partial-control
    terms emit only ``controllable_joint_ids``, so requested joints the policy never
    commands drop out.
    """
    asset = env.scene[asset_cfg.name]
    action_term = env.action_manager.get_term(action_name)
    prev_action = env.action_manager.prev_action
    limits = asset.data.joint_pos_limits

    controllable = getattr(action_term, "controllable_joint_ids", None)
    if controllable is None:
        action_cols = asset_cfg.joint_ids
        joint_ids = asset_cfg.joint_ids
    else:
        # prev_action column k holds articulation joint controllable[k].
        column_of = {joint_id: col for col, joint_id in enumerate(controllable)}
        requested = id_list(asset_cfg.joint_ids, limits.shape[1])
        emitted = [(column_of[j], j) for j in requested if j in column_of]
        if not emitted:
            return torch.zeros(env.num_envs, dtype=torch.long, device=prev_action.device)
        action_cols = [col for col, _ in emitted]
        joint_ids = [j for _, j in emitted]

    # Compute the commanded joint position
    scale = action_term._scale
    offset = action_term._offset[:, joint_ids]
    commanded_joint_pos = prev_action[:, action_cols] * scale + offset

    # Compute the number of joints that exceed their limits
    lower_limits = limits[:, :, 0][:, joint_ids] - pad
    upper_limits = limits[:, :, 1][:, joint_ids] + pad
    n_joints_exceeded = torch.sum((commanded_joint_pos < lower_limits) | (commanded_joint_pos > upper_limits), dim=-1)
    return n_joints_exceeded

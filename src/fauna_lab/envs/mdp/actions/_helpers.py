# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def resolve_action_dim(asset, joint_ids) -> int:
    if isinstance(joint_ids, slice):  # noqa: SIM108
        return len(asset.data.joint_names)
    return len(joint_ids)


def emitted_action_affine(action_term, offset=None):
    """Return ``(ids, scale, offset)`` for an action term's emitted-joint columns.

    ``ids`` also indexes the emitted columns of any full-width per-joint history. ``_offset`` is
    full articulation width and is narrowed; ``_scale`` is scalar (or already action width) and
    must never be indexed with articulation ids.
    """
    ids = getattr(action_term, "controllable_joint_ids", None)
    offset = action_term._offset if offset is None else offset
    if ids is None:
        return slice(None), action_term._scale, offset
    if isinstance(offset, torch.Tensor) and offset.dim() >= 1:
        offset = offset[..., ids]
    return ids, action_term._scale, offset


def initialize_compliant_action_tensors(term, env: ManagerBasedEnv, n_actions: int) -> None:
    num_envs = env.num_envs
    device = env.device

    term._uncontrolled_actions = torch.zeros((num_envs, n_actions), device=device)
    term._processed_actions = torch.zeros((num_envs, n_actions), device=device)
    term._total_raw_actions = torch.zeros((num_envs, n_actions), device=device)
    term._total_prev_raw_actions = torch.zeros((num_envs, n_actions), device=device)
    term._total_prev_prev_raw_actions = torch.zeros((num_envs, n_actions), device=device)

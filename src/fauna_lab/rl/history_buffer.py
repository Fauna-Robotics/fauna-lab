# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-torch observation-history buffer ops (no ``isaaclab`` / ``isaaclab_rl``).

The depth resolution and the roll/reset tensor algebra for the estimator's
observation-history buffer live here so they are host-importable and unit-testable
without Isaac Lab.

This module imports only ``torch``.
"""

from __future__ import annotations

import torch


def roll_history(history: torch.Tensor, newest_obs: torch.Tensor) -> torch.Tensor:
    """Roll the flat history buffer back by one one-step-obs width, writing the newest
    observation into the front slots.

    ``history`` is ``(num_envs, num_one_step_obs * depth)`` and ``newest_obs`` is
    ``(num_envs, num_one_step_obs)``. Returns the rolled buffer (``torch.roll``
    allocates a new tensor; the front-slot write is in place on that result), matching
    :class:`HIMRslRlVecEnvWrapper` verbatim.
    """
    obs_dim = newest_obs.shape[-1]
    history = torch.roll(history, obs_dim, dims=-1)
    history[..., :obs_dim] = newest_obs
    return history


def reset_history_masked(
    history: torch.Tensor,
    dones: torch.Tensor,
    current_obs: torch.Tensor,
    depth: int,
) -> torch.Tensor:
    """Sync-free counterpart to :func:`reset_history_rows`.

    Refills terminated envs' entire history window with their post-reset obs via a masked
    ``torch.where`` instead of ``nonzero()`` + boolean-index assignment, so it adds no
    per-step GPU->CPU sync to the rollout. Non-terminated rows keep the rolled history.

    ``dones`` is ``(num_envs,)`` (any truthy dtype). Returns the updated buffer
    (``torch.where`` allocates), matching :func:`roll_history`'s return style.
    """
    done_mask = (dones > 0).reshape(-1, 1, 1)
    window = history.reshape(history.shape[0], depth, -1)
    return torch.where(done_mask, current_obs.unsqueeze(1), window).reshape(history.shape[0], -1)

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

import torch  # type: ignore

from fauna_lab.envs.mdp.actions._helpers import emitted_action_affine

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def second_order_difference_l2(env) -> torch.Tensor:
    """Penalize the square of the second-order difference of the action."""
    action = env.action_manager.action
    prev_action = env.action_manager.prev_action
    if not hasattr(env.action_manager, "prev_prev_action"):
        env.action_manager.prev_prev_action = torch.zeros_like(action, device=env.device)
    prev_prev_action = env.action_manager.prev_prev_action
    rew = torch.sum(torch.square(action - 2 * prev_action + prev_prev_action), dim=1)
    env.action_manager.prev_prev_action = prev_action.clone()
    return rew


def _emitted_canonical(raw: torch.Tensor, scale, offset) -> torch.Tensor:
    # Joint-space then back to action scale, so smoothing is invariant to changing offsets/scales.
    return (raw * scale + offset) / scale


def compliant_second_order_difference_l2(env, action_name: str = "joint_pos") -> torch.Tensor:
    """Penalize the square of the second-order difference of the emitted action.

    Teacher-forcing (intentional): the current frame is the policy's raw output, the previous two
    are the *applied* targets -- on uncontrolled joints the random-walk perturbation, so the policy
    learns to track it as it must at deploy. Differencing applied-vs-applied strips that signal.
    """
    action_term = env.action_manager._terms[action_name]
    if not hasattr(action_term, "_total_prev_prev_raw_actions"):
        raise AttributeError(
            f"'{type(action_term).__name__}' has no attribute '_total_prev_prev_raw_actions'. "
            f"compliant_second_order_difference_l2 requires an action term that tracks total action "
            f"history (e.g. CompliantJointPositionAction)."
        )
    ids, scale, offset = emitted_action_affine(action_term)
    canonical = _emitted_canonical(action_term._raw_actions, scale, offset)
    canonical_prev = _emitted_canonical(action_term._total_prev_raw_actions[..., ids], scale, offset)
    canonical_prev_prev = _emitted_canonical(action_term._total_prev_prev_raw_actions[..., ids], scale, offset)
    sq = torch.square(canonical - 2 * canonical_prev + canonical_prev_prev)
    return torch.sum(sq, dim=1)


def compliant_first_order_difference_l2(env: ManagerBasedRLEnv, action_name: str = "joint_pos") -> torch.Tensor:
    """Penalize the rate of change of the emitted action using L2 squared kernel.

    Same teacher-forcing rationale as :func:`compliant_second_order_difference_l2`.
    """
    action_term = env.action_manager._terms[action_name]
    if not hasattr(action_term, "_total_prev_raw_actions"):
        raise AttributeError(
            f"'{type(action_term).__name__}' has no attribute '_total_prev_raw_actions'. "
            f"compliant_first_order_difference_l2 requires an action term that tracks total action "
            f"history (e.g. CompliantJointPositionAction)."
        )
    ids, scale, offset = emitted_action_affine(action_term)
    curr_canonical = _emitted_canonical(action_term._raw_actions, scale, offset)
    prev_canonical = _emitted_canonical(action_term._total_prev_raw_actions[..., ids], scale, offset)
    sq = torch.square(curr_canonical - prev_canonical)
    return torch.sum(sq, dim=1)

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fauna curricula."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from isaaclab.envs import ManagerBasedEnv

from fauna_lab.envs.mdp.actions.compliant import CompliantJointPositionAction

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def update_command_magnitude(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,  # pylint: disable=unused-argument
    final_step: int,
):
    orig_lin_vel_x = env.cfg.commands.base_velocity.ranges.lin_vel_x
    orig_lin_vel_y = env.cfg.commands.base_velocity.ranges.lin_vel_y
    orig_ang_vel_z = env.cfg.commands.base_velocity.ranges.ang_vel_z

    fraction_completed = 1.0 if final_step <= 0 else float(env.common_step_counter) / float(final_step)
    fraction_completed = min(max(fraction_completed, 0.0), 1.0)
    env.command_manager.cfg.base_velocity.ranges.lin_vel_x = [vel * fraction_completed for vel in orig_lin_vel_x]
    env.command_manager.cfg.base_velocity.ranges.lin_vel_y = [vel * fraction_completed for vel in orig_lin_vel_y]
    env.command_manager.cfg.base_velocity.ranges.ang_vel_z = [vel * fraction_completed for vel in orig_ang_vel_z]


def compliant_actions(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    final_step: int,
    initial_step: int = 0,
    starting_multiplier: float = 0.0,
    ending_multiplier: float = 1.0,
) -> torch.Tensor:
    """Scale compliant-action noise proportions by a curriculum multiplier, re-initializing noise models.

    The multiplier equals ``starting_multiplier`` before ``initial_step``, interpolates linearly to
    ``ending_multiplier`` by ``final_step``, and holds there after. Returns the applied multiplier.
    """
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)

    action_term = env.action_manager._terms["joint_pos"]
    assert isinstance(action_term, CompliantJointPositionAction), (
        "Expected joint_pos action to be CompliantJointPositionAction"
    )

    new_multiplier = ending_multiplier
    if env.common_step_counter < final_step:
        fraction_completed = (env.common_step_counter - initial_step) / (final_step - initial_step)
        fraction_completed = min(max(fraction_completed, 0.0), 1.0)
        new_multiplier = starting_multiplier + (ending_multiplier - starting_multiplier) * fraction_completed

    noise_groups = action_term.cfg.noise_groups
    original_noise_groups = env.cfg.actions.joint_pos.noise_groups.copy()
    for group, original_group in zip(noise_groups, original_noise_groups, strict=True):
        group.proportion_envs = original_group.proportion_envs * new_multiplier

    action_term.initialize_noise_models(env, env_ids)
    return new_multiplier

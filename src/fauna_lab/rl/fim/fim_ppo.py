# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch

from fauna_lab.rl.fim.fim_actor_critic import FIMActorCritic
from fauna_lab.rl.him.him_ppo import HIMPPO


def _get_fim_estimator_losses(
    actor_critic,
    obs_batch: torch.Tensor,
    critic_obs_batch: torch.Tensor,
    next_critic_obs_batch: torch.Tensor,
    learning_rate: float,
) -> dict[str, torch.Tensor]:
    """Update the forward model (target at t+1), then the inverse model (target at t), and merge their losses."""
    losses = dict(actor_critic.estimator.update(obs_batch, next_critic_obs_batch, lr=learning_rate))
    losses.update(actor_critic.inverse_estimator.update(obs_batch, critic_obs_batch, lr=learning_rate))
    return losses


class FIMPPO(HIMPPO):
    """PPO with separately optimised forward and inverse models sharing the rollout buffer."""

    actor_critic: FIMActorCritic

    def _get_estimator_losses(
        self,
        obs_batch: torch.Tensor,
        critic_obs_batch: torch.Tensor,
        next_critic_obs_batch: torch.Tensor,
        _dones_batch: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        return _get_fim_estimator_losses(
            self.actor_critic, obs_batch, critic_obs_batch, next_critic_obs_batch, self.learning_rate
        )

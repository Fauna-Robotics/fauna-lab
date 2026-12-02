# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.distributions import Normal

from fauna_lab.rl.fim.inverse_estimator import InverseEstimator
from fauna_lab.rl.him.him_actor_critic import HIMActorCritic
from fauna_lab.rl.utils import build_mlp, get_activation

if TYPE_CHECKING:
    from fauna_lab.rl.fim.fim_network_cfg import FIMActorCriticCfg


class FIMActorCritic(HIMActorCritic):
    """HIM actor-critic whose actor additionally sees the inverse model's estimate of the commanded base velocity.

    Actor input: `[o_t, forward-model explicit estimates, normalised latent z_t, inverse estimate]`, every estimator
    output detached.
    """

    is_recurrent = False

    def __init__(
        self,
        cfg: FIMActorCriticCfg,
        group_obs_term_dims: dict,
        group_obs_term_names: dict,
        n_history: int,
        num_actions: int,
        **kwargs,
    ):
        super().__init__(cfg, group_obs_term_dims, group_obs_term_names, n_history, num_actions, **kwargs)

        self.inverse_estimator = InverseEstimator(
            self.cfg.inverse_estimator,
            self.obs_spec,
            self.n_history,
            name=f"InverseEstimator ({type(self).__name__})",
        )
        self.inverse_estimator_obs_inds = self.inverse_estimator.obs_inds

        self.n_actor_obs = (
            self.num_one_step_obs
            + self.estimator.estimated_obs_dim
            + self.cfg.estimator.n_latents
            + self.inverse_estimator.estimated_actions_dim
        )
        # Reassigning keeps `actor` at its original position in the state dict.
        self.actor = build_mlp(
            self.n_actor_obs,
            self.cfg.actor.mlp_hidden_dims,
            get_activation(self.cfg.actor.activation_fn),
            num_actions,
        )

    def _fim_actor_input(self, obs_history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the actor input and the forward model's explicit estimate for a full policy history."""
        with torch.no_grad():
            estimated_obs, latent = self.estimator(obs_history)
            inverse_estimate = self.inverse_estimator(obs_history[:, self.inverse_estimator_obs_inds])
        current_obs = obs_history[:, self.policy_obs_inds]
        actor_input = torch.cat((current_obs, estimated_obs, latent, inverse_estimate), dim=-1)
        return actor_input, estimated_obs

    def update_distribution(self, obs_history: torch.Tensor) -> None:
        actor_input, _ = self._fim_actor_input(obs_history)
        std = self._noise_std()
        mean = self._clipped_mean(actor_input).to(std.dtype)
        self.distribution = Normal(mean, std)

    def act_inference(self, obs_history: torch.Tensor, return_estimate: bool = False):
        actor_input, estimated_obs = self._fim_actor_input(obs_history)
        action = self._clipped_mean(actor_input)
        if return_estimate:
            return action, estimated_obs
        return action

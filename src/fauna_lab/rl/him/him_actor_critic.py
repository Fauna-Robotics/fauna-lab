# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Actor-critic driven by the hybrid internal embedding (paper Fig. 2 / 3b)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.distributions import Distribution, Normal

from fauna_lab.rl.him.him_estimator import HIMEstimator
from fauna_lab.rl.utils import build_mlp, get_activation

if TYPE_CHECKING:
    from fauna_lab.rl.him.him_network_cfg import HIMActorCriticCfg


def build_obs_spec(group_obs_term_dims: dict, group_obs_term_names: dict) -> dict[str, dict[str, tuple]]:
    """`{group: {term_name: (width,)}}` from the trainer's per-group dims and names."""
    obs_spec = {}
    for group, dims in group_obs_term_dims.items():
        names = group_obs_term_names[group]
        obs_spec[group] = {name: tuple(dim) for name, dim in zip(names, dims, strict=True)}
    return obs_spec


def group_width(group_spec: dict[str, tuple]) -> int:
    return int(sum(math.prod(dim) for dim in group_spec.values()))


class HIMActorCritic(nn.Module):
    is_recurrent = False

    def __init__(
        self,
        cfg: HIMActorCriticCfg,
        group_obs_term_dims: dict,
        group_obs_term_names: dict,
        n_history: int,
        num_actions: int,
        **kwargs,
    ):
        super().__init__()
        for key, value in kwargs.items():
            setattr(self, key, value)
        Distribution.set_default_validate_args(False)

        self.cfg = cfg
        self.n_history = n_history
        self.num_actions = num_actions
        self.obs_spec = build_obs_spec(group_obs_term_dims, group_obs_term_names)
        self.num_one_step_obs = group_width(self.obs_spec["policy"])
        self.n_critic_obs = group_width(self.obs_spec["critic"])
        # The newest step occupies the first `num_one_step_obs` columns of the history.
        self.policy_obs_inds = torch.arange(self.num_one_step_obs, dtype=torch.long)

        self.std = nn.Parameter(torch.full((num_actions,), float(cfg.init_noise_std)))
        if cfg.fixed_noise_std:
            self.std.requires_grad_(False)
            device = getattr(self, "device", None) or "cpu"
            self.fixed_std = torch.tensor(float(cfg.init_noise_std), device=device)

        self.estimator = HIMEstimator(
            cfg.estimator, self.obs_spec, n_history, name=f"HIMEstimator ({type(self).__name__})"
        )
        self.estimated_obs_inds = self.estimator.estimated_obs_inds

        self.n_actor_obs = self.num_one_step_obs + self.estimator.estimated_obs_dim + int(cfg.estimator.n_latents)
        self.actor = build_mlp(
            self.n_actor_obs, cfg.actor.mlp_hidden_dims, get_activation(cfg.actor.activation_fn), num_actions
        )
        self.critic = build_mlp(
            self.n_critic_obs,
            cfg.critic.mlp_hidden_dims,
            get_activation(cfg.critic.activation_fn),
            cfg.num_value_heads,
        )
        self.distribution = None

    def _noise_std(self) -> Tensor:
        fixed_std = getattr(self, "fixed_std", None)
        return self.std if fixed_std is None else fixed_std

    def _actor_input(self, obs_history: Tensor) -> tuple[Tensor, Tensor]:
        estimated_obs, latent = self.estimator(obs_history)
        actor_input = torch.cat((obs_history[:, : self.num_one_step_obs], estimated_obs, latent), dim=-1)
        return actor_input, estimated_obs

    def _clipped_mean(self, actor_input: Tensor) -> Tensor:
        action_lim = self.cfg.action_lim
        return torch.clamp(self.actor(actor_input), -action_lim, action_lim)

    def update_distribution(self, obs_history: Tensor) -> None:
        actor_input, _ = self._actor_input(obs_history)
        std = self._noise_std()
        mean = self._clipped_mean(actor_input).to(std.dtype)
        self.distribution = Normal(mean, std)

    def act(self, obs_history: Tensor = None, **kwargs) -> Tensor:
        self.update_distribution(obs_history)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions: Tensor) -> Tensor:
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, obs_history: Tensor, return_estimate: bool = False):
        actor_input, estimated_obs = self._actor_input(obs_history)
        actions = self._clipped_mean(actor_input)
        if return_estimate:
            return actions, estimated_obs
        return actions

    def evaluate(self, critic_observations: Tensor, **kwargs) -> Tensor:
        return self.critic(critic_observations)

    @property
    def action_mean(self) -> Tensor:
        return self.distribution.mean

    @property
    def action_std(self) -> Tensor:
        return self.distribution.stddev

    @property
    def entropy(self) -> Tensor:
        return self.distribution.entropy().sum(dim=-1)

    def reset(self, dones=None) -> None:
        pass

    def forward(self):
        raise NotImplementedError

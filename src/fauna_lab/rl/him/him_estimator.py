# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hybrid internal model (HIM) estimator and its Hybrid Internal Optimisation step."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from fauna_lab.rl.lr_sync import follow_learning_rate
from fauna_lab.rl.optimizers import keep_implementation_on_load
from fauna_lab.rl.utils import build_mlp, get_activation, get_inds, prune_and_log_estimator_obs

if TYPE_CHECKING:
    from fauna_lab.rl.him.him_network_cfg import HIMEstimatorCfg

SINKHORN_EPSILON = 0.05
SINKHORN_ITERATIONS = 3


def sinkhorn_knopp(scores: Tensor, epsilon: float = SINKHORN_EPSILON, iterations: int = SINKHORN_ITERATIONS) -> Tensor:
    """Equipartitioned soft cluster assignments `(B, K)` from prototype scores `(B, K)`."""
    # Scores of unit latents against unit prototypes lie in [-1, 1], so exp(scores / epsilon) stays finite.
    q = torch.exp(scores.float() / epsilon).t()
    num_prototypes, batch_size = q.shape
    q = q / q.sum()
    for _ in range(iterations):
        q = q / q.sum(dim=1, keepdim=True) / num_prototypes
        q = q / q.sum(dim=0, keepdim=True) / batch_size
    return (q * batch_size).t()


def swapped_assignment_loss(
    source_latent: Tensor, target_latent: Tensor, prototypes: Tensor, temperature: float
) -> Tensor:
    """Swapped prediction loss between L2-normalised source and target latents (paper Eq. 1-2)."""
    source_scores = source_latent @ prototypes.t()
    target_scores = target_latent @ prototypes.t()
    with torch.no_grad():
        source_q = sinkhorn_knopp(source_scores.detach())
        target_q = sinkhorn_knopp(target_scores.detach())
    source_log_p = F.log_softmax(source_scores / temperature, dim=-1)
    target_log_p = F.log_softmax(target_scores / temperature, dim=-1)
    # Averaged over rows and prototypes alike.
    cross_entropy = source_q * target_log_p + target_q * source_log_p
    return -0.5 * cross_entropy.mean()


def _build_adam(params, lr: float) -> torch.optim.Optimizer:
    params = list(params)
    try:
        optimizer = torch.optim.Adam(params, lr=lr, fused=True)
    except (RuntimeError, TypeError, ValueError):
        optimizer = torch.optim.Adam(params, lr=lr)
    return keep_implementation_on_load(optimizer)


class HIMEstimator(nn.Module):
    """Source encoder (explicit estimate + implicit latent), target encoder and prototypes."""

    def __init__(self, cfg: HIMEstimatorCfg, obs_spec: dict, n_history: int, name: str = "HIMEstimator"):
        super().__init__()
        prune_and_log_estimator_obs(
            name, cfg, obs_spec, [("obs", "policy"), ("estimated_obs", "critic"), ("target_obs", "critic")]
        )
        self.cfg = cfg
        self.obs_spec = obs_spec
        self.n_history = n_history
        self.n_latents = int(cfg.n_latents)

        policy_spec = obs_spec["policy"]
        self.num_obs = int(sum(policy_spec[term][0] for term in cfg.obs if term in policy_spec))
        self.estimated_obs_inds = get_inds(obs_spec["critic"], list(cfg.estimated_obs))
        self.estimated_obs_dim = int(self.estimated_obs_inds.numel())
        self.target_inds = get_inds(obs_spec["critic"], list(cfg.target_obs))

        self.encoder = build_mlp(
            self.num_obs * n_history,
            cfg.mlp_hidden_dims,
            get_activation(cfg.activation_fn),
            self.estimated_obs_dim + self.n_latents,
        )
        self.target = build_mlp(
            int(self.target_inds.numel()),
            cfg.mlp_hidden_dims,
            get_activation(cfg.activation_fn),
            self.n_latents,
        )
        self.proto = nn.Embedding(cfg.num_prototype, self.n_latents)

        # Device-following copies of the index tensors; non-persistent so the state dict is unchanged.
        self.register_buffer("_estimated_obs_inds_dev", self.estimated_obs_inds.clone(), persistent=False)
        self.register_buffer("_target_inds_dev", self.target_inds.clone(), persistent=False)

        self.learning_rate = cfg.learning_rate
        self.optimizer = _build_adam(self.parameters(), self.learning_rate)

    def encode(self, obs_history: Tensor) -> tuple[Tensor, Tensor]:
        """Explicit estimate and normalised latent, attached to the encoder graph."""
        output = self.encoder(obs_history)
        estimated_obs = output[..., : self.estimated_obs_dim]
        latent = F.normalize(output[..., self.estimated_obs_dim :], dim=-1)
        return estimated_obs, latent

    def forward(self, obs_history: Tensor) -> tuple[Tensor, Tensor]:
        with torch.no_grad():
            estimated_obs, latent = self.encode(obs_history.detach())
        return estimated_obs.detach(), latent.detach()

    def get_latent(self, obs_history: Tensor) -> tuple[Tensor, Tensor]:
        return self.forward(obs_history)

    def update(
        self,
        obs_history: Tensor,
        next_critic_obs: Tensor,
        lr: float | None = None,
        dones: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """One Hybrid Internal Optimisation step on a minibatch of transitions."""
        follow_learning_rate(self, lr)

        obs_history = obs_history.detach()
        next_critic_obs = next_critic_obs.detach()
        if dones is not None:
            keep = dones.reshape(-1).to(obs_history.device) == 0
            obs_history = obs_history[keep]
            next_critic_obs = next_critic_obs[keep]
            if obs_history.shape[0] == 0:
                device = self.proto.weight.device
                return {
                    "estimation_loss": torch.zeros((), device=device),
                    "swap_loss": torch.zeros((), device=device),
                }

        estimate_target = next_critic_obs[:, self._estimated_obs_inds_dev]
        target_input = next_critic_obs[:, self._target_inds_dev]

        with torch.no_grad():
            self.proto.weight.copy_(F.normalize(self.proto.weight, dim=-1))

        estimated_obs, source_latent = self.encode(obs_history)
        target_latent = F.normalize(self.target(target_input), dim=-1)

        if self.estimated_obs_dim > 0:
            estimation_loss = F.mse_loss(estimated_obs, estimate_target)
        else:
            estimation_loss = torch.zeros((), device=obs_history.device)
        swap_loss = swapped_assignment_loss(source_latent, target_latent, self.proto.weight, self.cfg.temperature)

        loss = estimation_loss + swap_loss
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), self.cfg.max_grad_norm)
        self.optimizer.step()

        return {"estimation_loss": estimation_loss.detach(), "swap_loss": swap_loss.detach()}

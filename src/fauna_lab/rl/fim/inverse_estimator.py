# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.nn import functional as F

from fauna_lab.rl.lr_sync import follow_learning_rate
from fauna_lab.rl.optimizers import keep_implementation_on_load
from fauna_lab.rl.utils import build_mlp, get_activation, get_inds, prune_and_log_estimator_obs

if TYPE_CHECKING:
    from fauna_lab.rl.fim.fim_network_cfg import InverseEstimatorCfg


class InverseEstimator(nn.Module):
    """Inverse model: estimates the commanded base velocity (forward, lateral, yaw) from the proprioceptive history.

    Trained by its own Adam optimizer with a plain MSE loss against privileged critic terms of the same time step.
    """

    def __init__(self, cfg: InverseEstimatorCfg, obs_spec: dict, n_history: int, name: str = "InverseEstimator"):
        super().__init__()
        prune_and_log_estimator_obs(name, cfg, obs_spec, [("obs", "policy"), ("estimated_actions", "critic")])

        self.cfg = cfg
        self.obs_spec = obs_spec
        self.n_history = n_history

        policy_spec = obs_spec["policy"]
        critic_spec = obs_spec["critic"]
        self.obs_inds = get_inds(policy_spec, list(cfg.obs), n_history=n_history)
        self.num_obs = int(get_inds(policy_spec, list(cfg.obs)).numel())
        self.estimated_actions_inds = get_inds(critic_spec, list(cfg.estimated_actions))
        self.estimated_actions_dim = int(self.estimated_actions_inds.numel())

        self.encoder = build_mlp(
            self.num_obs * n_history,
            cfg.mlp_hidden_dims,
            get_activation(cfg.activation_fn),
            self.estimated_actions_dim,
        )

        # Device-following copies used for indexing; `obs_inds` / `estimated_actions_inds` stay on the CPU.
        self.register_buffer("_obs_inds_device", self.obs_inds.clone(), persistent=False)
        self.register_buffer("_estimated_actions_inds_device", self.estimated_actions_inds.clone(), persistent=False)

        self.learning_rate = float(cfg.learning_rate)
        self.optimizer = keep_implementation_on_load(torch.optim.Adam(self.parameters(), lr=self.learning_rate))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Estimate the commanded base velocity from already column-selected history `obs_history[:, obs_inds]`."""
        return self.encoder(obs.detach())

    def update(
        self, obs_history: torch.Tensor, critic_obs: torch.Tensor, lr: float | None = None
    ) -> dict[str, torch.Tensor]:
        """One supervised step on a minibatch.

        `obs_history` is the full policy history; `critic_obs` is the critic observation of the newest history step.
        """
        follow_learning_rate(self, lr)

        obs = obs_history[:, self._obs_inds_device]
        target = critic_obs[:, self._estimated_actions_inds_device].detach()

        estimate = self.forward(obs)
        loss = F.mse_loss(estimate, target)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), self.cfg.max_grad_norm)
        self.optimizer.step()

        return {"inverse_estimation_loss": loss.detach()}

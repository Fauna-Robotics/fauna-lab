# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy

import torch
from torch.nn import functional as F

from fauna_lab.rl.inference.him import HIMPolicyWrapper


class FIMPolicyWrapper(HIMPolicyWrapper):
    """Deploy/export wrapper for `FIMActorCritic`: forward model, inverse model and actor in one graph."""

    def __init__(
        self,
        actor_critic,
        input_keys,
        action_keys,
        action_dim,
        joint_params,
        motor_params,
        norm_params,
        num_envs=1,
        *args,
        **kwargs,
    ):
        super().__init__(
            actor_critic,
            input_keys,
            action_keys,
            action_dim,
            joint_params,
            motor_params,
            norm_params,
            num_envs,
            *args,
            **kwargs,
        )
        self._inverse_estimator = copy.deepcopy(actor_critic.inverse_estimator.encoder).to(self._inference_device)
        self.register_buffer(
            "_inverse_estimator_obs_inds",
            actor_critic.inverse_estimator.obs_inds.detach().clone().to(self._inference_device),
        )

    def inference(self, normalized_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self._estimator(normalized_obs)
        estimated_obs = encoded[:, : self._estimated_obs_dim]
        latent = F.normalize(encoded[:, self._estimated_obs_dim :], dim=-1)
        inverse_estimate = self._inverse_estimator(normalized_obs[:, self._inverse_estimator_obs_inds])
        actor_input = torch.cat(
            (normalized_obs[:, : self._num_one_step_obs], estimated_obs, latent, inverse_estimate), dim=-1
        )
        action = torch.clamp(self._actor(actor_input), -self._action_lim, self._action_lim)
        return action, estimated_obs

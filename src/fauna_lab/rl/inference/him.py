# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inference / ONNX-export wrapper for `HIMActorCritic` policies."""

from __future__ import annotations

import copy
from collections import OrderedDict

import torch
import torch.nn.functional as F
from torch import Tensor

from fauna_lab.rl.inference.policy_wrapper import PolicyWrapper


class HIMPolicyWrapper(PolicyWrapper):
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
        self._estimator = copy.deepcopy(actor_critic.estimator.encoder).to(self._inference_device)
        self._estimated_obs_dim = int(actor_critic.estimator.estimated_obs_dim)

    @property
    def carry_items(self) -> OrderedDict:
        return OrderedDict(
            [
                ("obs_hist", (self._num_envs, self._num_one_step_obs * self._n_history)),
                ("last_actions", (self._num_envs, self._action_dim)),
            ]
        )

    def inference(self, normalized_obs: Tensor) -> tuple[Tensor, Tensor]:
        output = self._estimator(normalized_obs)
        estimated_obs = output[..., : self._estimated_obs_dim]
        latent = F.normalize(output[..., self._estimated_obs_dim :], dim=-1)
        actor_input = torch.cat((normalized_obs[:, : self._num_one_step_obs], estimated_obs, latent), dim=-1)
        actions = torch.clamp(self._actor(actor_input), -self._action_lim, self._action_lim)
        return actions, estimated_obs

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Isaac Lab RSL-RL wrapper that maintains the stacked policy observation history."""

from __future__ import annotations

import torch
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from torch import Tensor

from fauna_lab.rl.history_buffer import reset_history_masked, roll_history


def _copy_observations(obs):
    if hasattr(obs, "clone"):
        return obs.clone()
    return {key: value.clone() for key, value in obs.items()}


class HIMRslRlVecEnvWrapper(RslRlVecEnvWrapper):
    publish_reward_terms: bool = False

    def __init__(self, env):
        super().__init__(env)
        base_env = self.env.unwrapped
        if not hasattr(base_env.cfg, "n_history"):
            raise ValueError("HIMRslRlVecEnvWrapper requires the environment config to define `n_history`.")
        self.n_history = int(base_env.cfg.n_history)
        self.num_one_step_obs = int(self.unwrapped.observation_manager.compute()["policy"].shape[-1])
        self.num_obs = self.num_one_step_obs * self.n_history
        base_env.observation_history = torch.zeros(self.num_envs, self.num_obs, device=self.device)

    def reward_terms(self) -> Tensor:
        """Per-term rewards of the last step in reward-per-step units, `(num_envs, num_terms)`."""
        base_env = self.unwrapped
        return (base_env.reward_manager._step_reward * base_env.step_dt).clone()

    def get_observations(self) -> tuple[Tensor, dict]:
        obs = self.unwrapped.observation_manager.compute()
        base_env = self.env.unwrapped
        history = base_env.observation_history.clone()
        history[:, : self.num_one_step_obs] = obs["policy"]
        base_env.observation_history = history
        return history, {"observations": obs}

    def step(self, actions: Tensor) -> tuple[Tensor, Tensor, Tensor, dict]:
        obs, rewards, dones, extras = super().step(actions)
        if self.publish_reward_terms:
            extras["reward_terms"] = self.reward_terms()
        extras["observations"] = _copy_observations(obs)

        base_env = self.env.unwrapped
        policy_obs = obs["policy"]
        history = roll_history(base_env.observation_history, policy_obs)
        history = reset_history_masked(history, dones, policy_obs, self.n_history)
        base_env.observation_history = history
        return history, rewards, dones, extras

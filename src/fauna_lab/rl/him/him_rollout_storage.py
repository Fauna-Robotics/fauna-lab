# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""On-policy rollout buffer that also keeps the successor critic observation of every transition."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import torch
from torch import Tensor


class Transition:
    """One environment step for all environments."""

    def __init__(self):
        self.clear()

    def clear(self) -> None:
        self.observations = None
        self.critic_observations = None
        self.actions = None
        self.rewards = None
        self.dones = None
        self.values = None
        self.actions_log_prob = None
        self.action_mean = None
        self.action_sigma = None
        self.next_critic_observations = None


def _per_env(x: Tensor) -> Tensor:
    return x.unsqueeze(-1) if x.dim() == 1 else x


@dataclass
class HIMMiniBatch:
    obs: Tensor | None
    critic_obs: Tensor | None
    next_critic_obs: Tensor | None
    actions: Tensor
    old_values: Tensor
    advantages: Tensor
    returns: Tensor
    old_log_prob: Tensor
    old_mu: Tensor
    old_sigma: Tensor
    dones: Tensor

    def drop_observations(self) -> None:
        """Let go of the three observation tensors, the widest of the batch."""
        self.obs = None
        self.critic_obs = None
        self.next_critic_obs = None


_BATCH_SOURCES = {
    "obs": "observations",
    "critic_obs": "privileged_observations",
    "next_critic_obs": "next_privileged_observations",
    "actions": "actions",
    "old_values": "values",
    "advantages": "advantages",
    "returns": "returns",
    "old_log_prob": "actions_log_prob",
    "old_mu": "mu",
    "old_sigma": "sigma",
    "dones": "dones",
}


def _gather_batch(sources: dict[str, Tensor | None], rows: Tensor) -> HIMMiniBatch:
    picked = {field: flat[rows] for field, flat in sources.items() if flat is not None}
    picked.setdefault("critic_obs", picked["obs"])
    picked.setdefault("next_critic_obs", picked["obs"])
    return HIMMiniBatch(**picked)


class HIMRolloutStorage:
    def __init__(
        self,
        num_envs: int,
        num_transitions_per_env: int,
        obs_shape: tuple,
        privileged_obs_shape: tuple,
        actions_shape: tuple,
        device="cpu",
    ):
        self.device = device
        self.obs_shape = obs_shape
        self.privileged_obs_shape = privileged_obs_shape
        self.actions_shape = actions_shape
        self.num_envs = num_envs
        self.num_transitions_per_env = num_transitions_per_env
        self.step = 0

        def allocate(*trailing, dtype=torch.float32) -> Tensor:
            return torch.zeros(num_transitions_per_env, num_envs, *trailing, dtype=dtype, device=device)

        self.observations = allocate(*obs_shape)
        if privileged_obs_shape[0] is None:
            self.privileged_observations = None
            self.next_privileged_observations = None
        else:
            self.privileged_observations = allocate(*privileged_obs_shape)
            self.next_privileged_observations = allocate(*privileged_obs_shape)
        self.rewards = allocate(1)
        self.values = allocate(1)
        self.returns = allocate(1)
        self.advantages = allocate(1)
        self.actions_log_prob = allocate(1)
        self.dones = allocate(1, dtype=torch.uint8)
        self.actions = allocate(*actions_shape)
        self.mu = allocate(*actions_shape)
        self.sigma = allocate(*actions_shape)

    @property
    def has_privileged(self) -> bool:
        return self.privileged_observations is not None

    def add_transitions(self, transition) -> None:
        if self.step >= self.num_transitions_per_env:
            raise AssertionError("Rollout buffer overflow")
        slot = self.step
        self.observations[slot].copy_(transition.observations)
        if self.has_privileged:
            self.privileged_observations[slot].copy_(transition.critic_observations)
            self.next_privileged_observations[slot].copy_(transition.next_critic_observations)
        self.actions[slot].copy_(transition.actions)
        per_env_fields = (
            (self.rewards, transition.rewards),
            (self.dones, transition.dones),
            (self.values, transition.values),
            (self.actions_log_prob, transition.actions_log_prob),
        )
        for buffer, value in per_env_fields:
            buffer[slot].copy_(_per_env(value))
        self.mu[slot].copy_(transition.action_mean)
        self.sigma[slot].copy_(transition.action_sigma)
        self.step += 1

    def clear(self) -> None:
        self.step = 0

    def compute_returns(self, last_values: Tensor, gamma: float, lam: float) -> None:
        """Generalised advantage estimation; advantages are standardised over the whole buffer."""
        advantage = 0
        for step in reversed(range(self.num_transitions_per_env)):
            next_values = last_values if step == self.num_transitions_per_env - 1 else self.values[step + 1]
            not_done = 1.0 - self.dones[step].float()
            delta = self.rewards[step] + not_done * gamma * next_values - self.values[step]
            advantage = delta + not_done * gamma * lam * advantage
            self.returns[step] = advantage + self.values[step]

        self.advantages = self.returns - self.values
        self.advantages = (self.advantages - self.advantages.mean()) / (self.advantages.std() + 1e-8)

    def get_statistics(self) -> tuple[Tensor, Tensor]:
        """Mean trajectory length (the last step counts as an episode end) and mean reward."""
        done = self.dones.clone()
        done[-1] = 1
        flat_dones = done.permute(1, 0, 2).reshape(-1, 1)
        done_indices = torch.cat(
            (
                torch.tensor([-1], dtype=torch.int64, device=flat_dones.device),
                flat_dones.nonzero(as_tuple=False)[:, 0],
            )
        )
        trajectory_lengths = done_indices[1:] - done_indices[:-1]
        return trajectory_lengths.float().mean(), self.rewards.mean()

    def _flat_sources(self) -> dict[str, Tensor | None]:
        sources = {}
        for field, attribute in _BATCH_SOURCES.items():
            buffer = getattr(self, attribute)
            sources[field] = None if buffer is None else buffer.flatten(0, 1)
        return sources

    def mini_batch_generator(self, num_mini_batches: int, num_epochs: int = 8) -> Iterator[HIMMiniBatch]:
        sources = self._flat_sources()
        num_samples = self.num_envs * self.num_transitions_per_env
        batch_size = num_samples // num_mini_batches
        # Rows past the last whole minibatch are never drawn.
        order = torch.randperm(num_mini_batches * batch_size, device=self.device)
        selections = [order[i * batch_size : (i + 1) * batch_size] for i in range(num_mini_batches)]
        for _ in range(num_epochs):
            for rows in selections:
                yield _gather_batch(sources, rows)

# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PPO for `HIMActorCritic`, alternating with the hybrid internal optimisation per minibatch."""

from __future__ import annotations

import contextlib
import os

import torch
from torch import Tensor, nn

from fauna_lab.rl.him.him_rollout_storage import HIMRolloutStorage, Transition
from fauna_lab.rl.lr_sync import set_optimizer_lr
from fauna_lab.rl.optimizers import build_optimizer


def _is_symmetry_manager(obj) -> bool:
    if obj is None:
        return False
    try:
        from fauna_lab.envs.mdp.symmetry import SymmetryManager
    except ImportError:
        return False
    return isinstance(obj, SymmetryManager)


def _squeeze_last(x: Tensor) -> Tensor:
    return x.squeeze(-1) if x.dim() > 1 and x.shape[-1] == 1 else x


def _mean_gaussian_kl(sigma: Tensor, old_sigma: Tensor, mu: Tensor, old_mu: Tensor) -> float:
    with torch.no_grad():
        sigma, old_sigma, mu, old_mu = (x.float() for x in (sigma, old_sigma, mu, old_mu))
        per_sample = torch.sum(
            torch.log(sigma / old_sigma + 1e-5)
            + (torch.square(old_sigma) + torch.square(old_mu - mu)) / (2.0 * torch.square(sigma))
            - 0.5,
            dim=-1,
        )
        return float(per_sample.mean())


def _kl_adapted_lr(lr: float, kl: float, desired_kl: float) -> float:
    # Evaluated in float32, so the adapted rate is always a float32 value.
    rate = torch.tensor(lr, dtype=torch.float32)
    kl = torch.tensor(kl, dtype=torch.float32)
    if kl > 2 * desired_kl:
        rate = torch.clamp(rate / 1.5, min=1e-5)
    elif 0 < kl < desired_kl / 2:
        rate = torch.clamp(rate * 1.5, max=1e-2)
    return float(rate)


class _LossLedger:
    def __init__(self):
        self._sums: dict = {}

    def record(self, losses: dict) -> None:
        for name, value in losses.items():
            if isinstance(value, Tensor):
                value = value.detach().float()
            self._sums[name] = value if name not in self._sums else self._sums[name] + value

    def averages(self, count: int, device) -> dict[str, float]:
        tensor_names = [name for name, total in self._sums.items() if isinstance(total, Tensor)]
        tensor_means = {}
        if tensor_names:
            stacked = torch.stack([self._sums[name].reshape(()).float().to(device) / count for name in tensor_names])
            tensor_means = dict(zip(tensor_names, stacked.tolist(), strict=True))
        return {
            name: tensor_means[name] if name in tensor_means else float(total) / count
            for name, total in self._sums.items()
        }


class HIMPPO:
    def __init__(
        self,
        actor_critic,
        num_learning_epochs=1,
        num_mini_batches=1,
        clip_param=0.2,
        gamma=0.998,
        lam=0.95,
        value_loss_coef=1.0,
        entropy_coef=0.0,
        learning_rate=1e-3,
        max_grad_norm=1.0,
        use_clipped_value_loss=True,
        schedule="fixed",
        desired_kl=0.01,
        device="cpu",
        class_name="HIMPPO",
        symmetry_beta=1.0,
        symmetry_manager=None,
        use_amp=False,
        optimizer="adam",
        weight_decay=0.0,
    ):
        self.class_name = class_name
        self.device = device
        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.symmetry_beta = symmetry_beta
        self.symmetry_manager = symmetry_manager
        self.use_amp = bool(use_amp) or os.environ.get("FAUNA_PPO_AMP") == "1"
        self.optimizer_name = optimizer
        self.weight_decay = weight_decay
        self._num_updates = 0

        self.actor_critic = actor_critic
        self.actor_critic.to(self.device)
        self.storage = None
        self.optimizer = build_optimizer(
            optimizer, self.actor_critic.parameters(), lr=learning_rate, weight_decay=weight_decay, fused=True
        )
        self.transition = Transition()

    def _autocast(self):
        if self.use_amp:
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def init_storage(self, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape) -> None:
        self.storage = HIMRolloutStorage(
            num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape, device=self.device
        )

    def test_mode(self):
        self.actor_critic.eval()

    def train_mode(self):
        self.actor_critic.train()

    def act(self, obs: Tensor, critic_obs: Tensor) -> Tensor:
        actions = self.actor_critic.act(obs).detach()
        values = self.actor_critic.evaluate(critic_obs).detach()
        self.transition.actions = actions
        self.transition.values = values
        self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(actions).detach()
        self.transition.action_mean = self.actor_critic.action_mean.detach()
        self.transition.action_sigma = self.actor_critic.action_std.detach()
        self.transition.observations = obs
        self.transition.critic_observations = critic_obs
        return actions

    def process_env_step(self, rewards: Tensor, dones: Tensor, infos: dict) -> None:
        self.transition.next_critic_observations = infos["observations"]["critic"].clone()
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        if "time_outs" in infos:
            time_outs = infos["time_outs"].unsqueeze(1).to(self.transition.values.device)
            self.transition.rewards += self.gamma * torch.squeeze(self.transition.values * time_outs, 1)
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.actor_critic.reset(dones)

    def compute_returns(self, last_critic_obs: Tensor) -> None:
        last_values = self.actor_critic.evaluate(last_critic_obs).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam)

    def _get_surrogate_loss(self, actions_log_prob_batch, old_actions_log_prob_batch, advantages_batch) -> Tensor:
        log_prob = _squeeze_last(actions_log_prob_batch)
        old_log_prob = _squeeze_last(old_actions_log_prob_batch)
        advantages = _squeeze_last(advantages_batch)
        ratio = torch.exp(log_prob - old_log_prob)
        surrogate = -advantages * ratio
        surrogate_clipped = -advantages * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
        return torch.max(surrogate, surrogate_clipped).mean()

    def _get_value_loss(self, value_batch, target_values_batch, returns_batch) -> Tensor:
        if self.use_clipped_value_loss:
            value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                -self.clip_param, self.clip_param
            )
            value_losses = (value_batch - returns_batch).square()
            value_losses_clipped = (value_clipped - returns_batch).square()
            return torch.max(value_losses, value_losses_clipped).mean()
        return (returns_batch - value_batch).square().mean()

    def _get_symmetry_loss(self, obs_batch, critic_obs_batch, mu_batch, value_batch) -> tuple[Tensor, Tensor]:
        if not _is_symmetry_manager(self.symmetry_manager):
            return torch.zeros((), device=self.device), torch.zeros((), device=self.device)
        manager = self.symmetry_manager
        # Sampled, not only evaluated: the draw is part of the global RNG sequence of an update.
        self.actor_critic.act(manager.flip_obs(obs_batch))
        mirrored_mean = self.actor_critic.action_mean
        mirrored_value = self.actor_critic.evaluate(manager.flip_critic_obs(critic_obs_batch))
        policy_loss = self.symmetry_beta * nn.functional.mse_loss(manager.flip_last_actions(mu_batch), mirrored_mean)
        value_loss = self.symmetry_beta * nn.functional.mse_loss(mirrored_value, value_batch)
        return policy_loss, value_loss

    def update(self) -> dict[str, float]:
        ledger = _LossLedger()
        batches = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for batch in batches:
            ledger.record(self._train_on_batch(batch))
        updates_done = self.num_learning_epochs * self.num_mini_batches
        return self._release_storage(ledger.averages(updates_done, self.device))

    def _release_storage(self, summary: dict[str, float]) -> dict[str, float]:
        # The averages are already computed (they are the argument), so clearing here is safe.
        self.storage.clear()
        self._num_updates += 1
        return summary

    def _train_on_batch(self, batch) -> dict:
        policy = self.actor_critic
        with self._autocast():
            policy.act(batch.obs)
            log_prob = policy.get_actions_log_prob(batch.actions)
            value = policy.evaluate(batch.critic_obs)
            mu = policy.action_mean
            sigma = policy.action_std
            entropy = policy.entropy

        self._adapt_learning_rate(sigma, batch.old_sigma, mu, batch.old_mu)
        estimator_losses = self._get_estimator_losses(batch.obs, batch.critic_obs, batch.next_critic_obs, batch.dones)

        with self._autocast():
            surrogate = self._get_surrogate_loss(log_prob, batch.old_log_prob, batch.advantages)
            value_loss = self._get_value_loss(value, batch.old_values, batch.returns)
            sym_policy, sym_value = self._get_symmetry_loss(batch.obs, batch.critic_obs, mu, value)
            loss = (
                surrogate
                + self.value_loss_coef * value_loss
                - self.entropy_coef * entropy.mean()
                + sym_policy
                + sym_value
            )

        # Frees the observation batches before the backward, which lowers its peak memory. Not in the first update:
        # cuDNN's benchmark mode sizes the convolution plans it keeps for the whole run to the memory free then.
        if self._num_updates > 0:
            batch.drop_observations()
        self._apply_ppo_gradient(loss)
        return {
            "symmetry_policy_loss": sym_policy,
            "symmetry_value_loss": sym_value,
            "value_loss": value_loss,
            "surrogate_loss": surrogate,
            **estimator_losses,
        }

    def _apply_ppo_gradient(self, loss: Tensor) -> None:
        # Clearing here, after the estimator step, drops the estimator's own gradients from PPO's step.
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
        self.optimizer.step()

    def _adapt_learning_rate(self, sigma: Tensor, old_sigma: Tensor, mu: Tensor, old_mu: Tensor) -> None:
        if self.desired_kl is None or self.schedule != "adaptive":
            return
        kl = self._mean_kl(sigma, old_sigma, mu, old_mu)
        self.learning_rate = _kl_adapted_lr(float(self.learning_rate), kl, self.desired_kl)
        set_optimizer_lr(self.optimizer, self.learning_rate)

    def _mean_kl(self, sigma: Tensor, old_sigma: Tensor, mu: Tensor, old_mu: Tensor) -> float:
        """The mean KL from the old to the new action distribution that the adaptive schedule follows."""
        return _mean_gaussian_kl(sigma, old_sigma, mu, old_mu)

    def _get_estimator_losses(self, obs: Tensor, critic_obs: Tensor, next_critic_obs: Tensor, dones=None) -> dict:
        return self.actor_critic.estimator.update(obs, next_critic_obs, lr=self.learning_rate, dones=dones)

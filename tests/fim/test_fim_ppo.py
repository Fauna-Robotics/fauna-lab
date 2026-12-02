# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from fauna_lab.rl.fim.fim_ppo import FIMPPO, _get_fim_estimator_losses
from fauna_lab.rl.him.him_ppo import HIMPPO


class _RecordingEstimator:
    def __init__(self, tag, calls, result):
        self.tag = tag
        self.calls = calls
        self.result = result

    def update(self, *args, **kwargs):
        self.calls.append((self.tag, args, kwargs))
        return dict(self.result)


def _stub_actor_critic(calls):
    return SimpleNamespace(
        estimator=_RecordingEstimator(
            "forward", calls, {"estimation_loss": torch.tensor(1.0), "swap_loss": torch.tensor(2.0)}
        ),
        inverse_estimator=_RecordingEstimator("inverse", calls, {"inverse_estimation_loss": torch.tensor(3.0)}),
    )


def test_get_fim_estimator_losses_order_and_arguments():
    calls = []
    ac = _stub_actor_critic(calls)
    obs, critic, next_critic = torch.zeros(2, 3), torch.ones(2, 4), torch.full((2, 4), 2.0)

    losses = _get_fim_estimator_losses(ac, obs, critic, next_critic, 0.007)

    assert [c[0] for c in calls] == ["forward", "inverse"]
    _, fwd_args, fwd_kwargs = calls[0]
    assert len(fwd_args) == 2
    assert fwd_args[0] is obs
    assert fwd_args[1] is next_critic
    assert fwd_kwargs == {"lr": 0.007}
    _, inv_args, inv_kwargs = calls[1]
    assert len(inv_args) == 2
    assert inv_args[0] is obs
    assert inv_args[1] is critic
    assert inv_kwargs == {"lr": 0.007}

    assert list(losses.keys()) == ["estimation_loss", "swap_loss", "inverse_estimation_loss"]
    assert float(losses["inverse_estimation_loss"]) == 3.0


def test_fim_ppo_hook_delegates_and_ignores_dones():
    calls = []
    alg = FIMPPO.__new__(FIMPPO)
    alg.actor_critic = _stub_actor_critic(calls)
    alg.learning_rate = 0.0031
    obs, critic, next_critic = torch.zeros(2, 3), torch.ones(2, 4), torch.full((2, 4), 2.0)

    losses = alg._get_estimator_losses(obs, critic, next_critic, torch.ones(2, dtype=torch.bool))

    assert [c[0] for c in calls] == ["forward", "inverse"]
    assert calls[0][1][1] is next_critic
    assert calls[1][1][1] is critic
    assert "dones" not in calls[0][2]
    assert calls[0][2] == {"lr": 0.0031}
    assert calls[1][2] == {"lr": 0.0031}
    assert list(losses.keys()) == ["estimation_loss", "swap_loss", "inverse_estimation_loss"]

    calls.clear()
    alg._get_estimator_losses(obs, critic, next_critic)
    assert [c[0] for c in calls] == ["forward", "inverse"]


def test_fim_ppo_class_shape():
    assert issubclass(FIMPPO, HIMPPO)
    assert "actor_critic" in FIMPPO.__annotations__
    assert "actor_critic" not in vars(FIMPPO)
    overridden = {name for name, value in vars(FIMPPO).items() if callable(value) and not name.startswith("__")}
    assert overridden == {"_get_estimator_losses"}


def _loss_dict(result):
    if isinstance(result, dict):
        return result
    for item in result:
        if isinstance(item, dict):
            return item
    raise AssertionError(f"update() returned no loss dict: {result!r}")


def test_fim_ppo_full_cycle(make_actor_critic, layout):
    num_envs, steps, n_history = 8, 6, 3
    hist_width = layout.policy_width * n_history
    ac = make_actor_critic(n_history=n_history, num_envs=num_envs)
    alg = FIMPPO(ac, num_learning_epochs=2, num_mini_batches=2, device="cpu")
    alg.init_storage(num_envs, steps, (hist_width,), (layout.critic_width,), (layout.num_actions,))

    inverse_before = [p.detach().clone() for p in ac.inverse_estimator.parameters()]
    actor_before = [p.detach().clone() for p in ac.actor.parameters()]

    torch.manual_seed(0)
    obs = torch.randn(num_envs, hist_width)
    critic_obs = torch.randn(num_envs, layout.critic_width)
    for step in range(steps):
        actions = alg.act(obs, critic_obs)
        assert actions.shape == (num_envs, layout.num_actions)
        next_critic_obs = torch.randn(num_envs, layout.critic_width)
        rewards = torch.randn(num_envs)
        dones = torch.zeros(num_envs, dtype=torch.long)
        if step == steps - 2:
            dones[0] = 1
        alg.process_env_step(rewards, dones, {"observations": {"critic": next_critic_obs}})
        obs = torch.randn(num_envs, hist_width)
        critic_obs = next_critic_obs
    alg.compute_returns(critic_obs)

    losses = _loss_dict(alg.update())

    for key in ("estimation_loss", "swap_loss", "inverse_estimation_loss"):
        assert key in losses, f"missing {key}: {sorted(losses)}"
    for key, value in losses.items():
        if "_loss" in key:
            assert math.isfinite(float(torch.as_tensor(value).detach().float().mean())), key

    assert any(not torch.equal(b, p) for b, p in zip(inverse_before, ac.inverse_estimator.parameters(), strict=True))
    assert any(not torch.equal(b, p) for b, p in zip(actor_before, ac.actor.parameters(), strict=True))
    assert ac.inverse_estimator.learning_rate == pytest.approx(alg.learning_rate)
    for group in ac.inverse_estimator.optimizer.param_groups:
        assert group["lr"] == pytest.approx(alg.learning_rate)

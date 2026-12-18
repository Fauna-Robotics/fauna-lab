# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math

import pytest
import torch

from fauna_lab.rl.him.him_ppo import HIMPPO
from fauna_lab.rl.him.him_rollout_storage import HIMRolloutStorage

HISTORY_WIDTH = 21 * 3
CRITIC_WIDTH = 30
NUM_ACTIONS = 4
EXPECTED_KEYS = {
    "value_loss",
    "surrogate_loss",
    "symmetry_policy_loss",
    "symmetry_value_loss",
    "estimation_loss",
    "swap_loss",
}


def _make_alg(make_actor_critic, **kwargs):
    ac = make_actor_critic(num_actions=NUM_ACTIONS)
    params = {
        "num_learning_epochs": 2,
        "num_mini_batches": 2,
        "learning_rate": 1e-3,
        "schedule": "adaptive",
        "gamma": 0.99,
        "lam": 0.95,
        "entropy_coef": 0.01,
        "desired_kl": 0.01,
        "max_grad_norm": 1.0,
        "value_loss_coef": 1.0,
        "use_clipped_value_loss": True,
        "clip_param": 0.2,
        "symmetry_beta": 0.5,
        "optimizer": "adam",
        "weight_decay": 0.0,
    }
    params.update(kwargs)
    return HIMPPO(ac, device="cpu", **params)


def _run_cycle(alg, num_envs=8, num_steps=6, seed=0):
    generator = torch.Generator().manual_seed(seed)
    alg.init_storage(num_envs, num_steps, (HISTORY_WIDTH,), (CRITIC_WIDTH,), (NUM_ACTIONS,))
    obs = torch.randn(num_envs, HISTORY_WIDTH, generator=generator)
    critic = torch.randn(num_envs, CRITIC_WIDTH, generator=generator)
    with torch.inference_mode():
        for _ in range(num_steps):
            actions = alg.act(obs, critic)
            assert actions.shape == (num_envs, NUM_ACTIONS)
            next_obs = torch.randn(num_envs, HISTORY_WIDTH, generator=generator)
            next_critic = torch.randn(num_envs, CRITIC_WIDTH, generator=generator)
            rewards = torch.randn(num_envs, generator=generator)
            dones = torch.rand(num_envs, generator=generator) < 0.2
            time_outs = dones & (torch.rand(num_envs, generator=generator) < 0.5)
            infos = {"observations": {"policy": next_obs, "critic": next_critic}, "time_outs": time_outs}
            alg.process_env_step(rewards, dones, infos)
            obs, critic = next_obs, next_critic
        alg.compute_returns(critic)
    return alg.update()


def test_init_attributes(make_actor_critic):
    alg = _make_alg(make_actor_critic)
    assert alg.class_name == "HIMPPO"
    assert alg.device == "cpu"
    assert alg.storage is None
    assert alg.symmetry_manager is None
    assert alg.learning_rate == 1e-3
    assert alg.symmetry_beta == 0.5
    optimizer_params = [p for group in alg.optimizer.param_groups for p in group["params"]]
    assert [id(p) for p in optimizer_params] == [id(p) for p in alg.actor_critic.parameters()]


def test_use_amp_env_variable(make_actor_critic, monkeypatch):
    monkeypatch.delenv("FAUNA_PPO_AMP", raising=False)
    assert _make_alg(make_actor_critic).use_amp is False
    assert _make_alg(make_actor_critic, use_amp=True).use_amp is True
    monkeypatch.setenv("FAUNA_PPO_AMP", "1")
    assert _make_alg(make_actor_critic).use_amp is True


def test_process_env_step_bootstraps_time_outs(make_actor_critic):
    alg = _make_alg(make_actor_critic)
    alg.init_storage(4, 2, (HISTORY_WIDTH,), (CRITIC_WIDTH,), (NUM_ACTIONS,))
    critic = torch.randn(4, CRITIC_WIDTH)
    with torch.inference_mode():
        alg.act(torch.randn(4, HISTORY_WIDTH), critic)
        values = alg.transition.values.clone()
        next_critic = torch.randn(4, CRITIC_WIDTH)
        rewards = torch.ones(4)
        dones = torch.tensor([False, True, True, False])
        time_outs = torch.tensor([False, True, False, False])
        alg.process_env_step(rewards, dones, {"observations": {"critic": next_critic}, "time_outs": time_outs})
    storage = alg.storage
    assert storage.step == 1
    expected = torch.ones(4)
    expected[1] += 0.99 * values[1, 0]
    torch.testing.assert_close(storage.rewards[0, :, 0], expected)
    assert torch.all(rewards == 1.0)
    torch.testing.assert_close(storage.next_privileged_observations[0], next_critic)
    torch.testing.assert_close(storage.privileged_observations[0], critic)
    assert storage.dones[0, :, 0].tolist() == [0, 1, 1, 0]
    assert alg.transition.observations is None


def test_full_cycle_without_symmetry(make_actor_critic):
    alg = _make_alg(make_actor_critic)
    before = {k: v.clone() for k, v in alg.actor_critic.state_dict().items()}
    losses = _run_cycle(alg)
    assert set(losses) == EXPECTED_KEYS
    for key, value in losses.items():
        assert isinstance(value, float), key
        assert math.isfinite(value), key
    assert losses["symmetry_policy_loss"] == 0.0
    assert losses["symmetry_value_loss"] == 0.0
    assert alg.storage.step == 0
    after = alg.actor_critic.state_dict()
    assert not torch.equal(before["actor.0.weight"], after["actor.0.weight"])
    assert not torch.equal(before["critic.0.weight"], after["critic.0.weight"])
    assert not torch.equal(before["estimator.encoder.0.weight"], after["estimator.encoder.0.weight"])
    assert not torch.equal(before["estimator.target.0.weight"], after["estimator.target.0.weight"])
    assert isinstance(alg.learning_rate, float)
    assert 1e-5 <= alg.learning_rate <= 1e-2
    assert alg.actor_critic.estimator.learning_rate == alg.learning_rate


def test_full_cycle_fixed_noise_std(make_actor_critic):
    ac = make_actor_critic(num_actions=NUM_ACTIONS, fixed_noise_std=True, init_noise_std=0.5)
    alg = HIMPPO(ac, num_learning_epochs=1, num_mini_batches=2, device="cpu")
    losses = _run_cycle(alg)
    assert all(math.isfinite(v) for v in losses.values())
    torch.testing.assert_close(ac.std.detach(), torch.full((NUM_ACTIONS,), 0.5))


def _fake_symmetry_manager():
    try:
        from fauna_lab.envs.mdp.symmetry import SymmetryManager
    except Exception as exc:
        pytest.skip(f"SymmetryManager not importable: {exc}")

    class FakeSymmetryManager(SymmetryManager):
        def flip_obs(self, obs_history):
            return -obs_history

        def flip_critic_obs(self, critic_obs):
            return critic_obs.flip(-1)

        def flip_last_actions(self, actions):
            return actions.flip(-1)

    return FakeSymmetryManager.__new__(FakeSymmetryManager)


def test_full_cycle_with_symmetry(make_actor_critic):
    manager = _fake_symmetry_manager()
    alg = _make_alg(make_actor_critic, symmetry_manager=manager)
    losses = _run_cycle(alg)
    assert set(losses) == EXPECTED_KEYS
    assert all(math.isfinite(v) for v in losses.values())
    assert losses["symmetry_policy_loss"] > 0.0
    assert losses["symmetry_value_loss"] > 0.0


def test_symmetry_loss_values_and_gradients(make_actor_critic):
    manager = _fake_symmetry_manager()
    alg = _make_alg(make_actor_critic, symmetry_manager=manager, symmetry_beta=2.0)
    ac = alg.actor_critic
    obs = torch.randn(5, HISTORY_WIDTH)
    critic = torch.randn(5, CRITIC_WIDTH)
    ac.update_distribution(obs)
    mu = ac.action_mean
    value = ac.evaluate(critic)
    policy_loss, value_loss = alg._get_symmetry_loss(obs, critic, mu, value)
    with torch.no_grad():
        mirrored_mu = ac.act_inference(-obs)
        mirrored_value = ac.evaluate(critic.flip(-1))
        expected_policy = 2.0 * torch.mean((mu.flip(-1) - mirrored_mu) ** 2)
        expected_value = 2.0 * torch.mean((mirrored_value - value) ** 2)
    torch.testing.assert_close(policy_loss.detach(), expected_policy)
    torch.testing.assert_close(value_loss.detach(), expected_value)
    (policy_loss + value_loss).backward()
    assert ac.actor[0].weight.grad is not None
    assert ac.critic[0].weight.grad is not None


def test_symmetry_loss_zero_without_manager(make_actor_critic):
    alg = _make_alg(make_actor_critic)
    p, v = alg._get_symmetry_loss(None, None, None, None)
    assert p.dim() == 0 and v.dim() == 0
    assert p.item() == 0.0 and v.item() == 0.0


def test_surrogate_loss(make_actor_critic):
    alg = _make_alg(make_actor_critic)
    old = torch.zeros(2, 1)
    new = torch.full((2,), math.log(2.0))
    adv = torch.tensor([[1.0], [-1.0]])
    # ratio 2: positive advantage is clipped to 1.2, negative keeps the unclipped 2.
    loss = alg._get_surrogate_loss(new, old, adv)
    assert loss.dim() == 0
    assert loss.item() == pytest.approx((-1.2 + 2.0) / 2)
    unit = alg._get_surrogate_loss(torch.zeros(2), old, adv)
    assert unit.item() == pytest.approx(0.0)


def test_value_loss(make_actor_critic):
    alg = _make_alg(make_actor_critic)
    value = torch.tensor([[1.0], [1.0]])
    target = torch.zeros(2, 1)
    returns = torch.tensor([[0.5], [2.0]])
    assert alg._get_value_loss(value, target, returns).item() == pytest.approx((0.25 + 3.24) / 2)
    alg.use_clipped_value_loss = False
    assert alg._get_value_loss(value, target, returns).item() == pytest.approx((0.25 + 1.0) / 2)
    alg.use_clipped_value_loss = True
    wide = alg._get_value_loss(value.repeat(1, 3), target.repeat(1, 3), returns.repeat(1, 3))
    assert wide.item() == pytest.approx((0.25 + 3.24) / 2)


def test_adaptive_learning_rate_bounds(make_actor_critic):
    alg = _make_alg(make_actor_critic, learning_rate=1.2e-5)
    mu = torch.zeros(4, NUM_ACTIONS)
    sigma = torch.ones(4, NUM_ACTIONS)

    alg._adapt_learning_rate(sigma * 3.0, sigma, mu + 1.0, mu)
    assert alg.learning_rate == pytest.approx(1e-5)
    assert all(g["lr"] == pytest.approx(1e-5) for g in alg.optimizer.param_groups)
    alg._adapt_learning_rate(sigma * 3.0, sigma, mu + 1.0, mu)
    assert alg.learning_rate == pytest.approx(1e-5)

    alg.learning_rate = 9e-3
    alg._adapt_learning_rate(sigma, sigma, mu, mu)
    assert alg.learning_rate == pytest.approx(1e-2)
    alg._adapt_learning_rate(sigma, sigma, mu, mu)
    assert alg.learning_rate == pytest.approx(1e-2)
    assert isinstance(alg.learning_rate, float)
    assert all(g["lr"] == pytest.approx(1e-2) for g in alg.optimizer.param_groups)

    alg.learning_rate = 1e-3
    # KL = 4 * 0.07**2 / 2 ~= 0.0098, inside [desired_kl / 2, 2 * desired_kl]: unchanged.
    alg._adapt_learning_rate(sigma, sigma, mu + 0.07, mu)
    assert alg.learning_rate == pytest.approx(1e-3)

    alg.schedule = "fixed"
    alg._adapt_learning_rate(sigma * 3.0, sigma, mu + 1.0, mu)
    assert alg.learning_rate == pytest.approx(1e-3)


def test_adaptive_learning_rate_follows_the_mean_kl_hook(make_actor_critic):
    alg = _make_alg(make_actor_critic, learning_rate=1e-3)
    mu = torch.zeros(4, NUM_ACTIONS)
    sigma = torch.ones(4, NUM_ACTIONS)
    seen = []

    def mean_kl(*args):
        seen.append(args)
        return 1.0

    alg._mean_kl = mean_kl
    # Identical distributions, but the hook's KL of 1.0 is above 2 * desired_kl: the rate drops.
    alg._adapt_learning_rate(sigma, sigma, mu, mu)
    assert len(seen) == 1
    assert alg.learning_rate == pytest.approx(1e-3 / 1.5)


def test_init_storage(make_actor_critic):
    alg = _make_alg(make_actor_critic)
    alg.init_storage(4, 3, (HISTORY_WIDTH,), (CRITIC_WIDTH,), (NUM_ACTIONS,))
    assert isinstance(alg.storage, HIMRolloutStorage)
    assert alg.storage.observations.shape == (3, 4, HISTORY_WIDTH)
    alg.test_mode()
    assert not alg.actor_critic.training
    alg.train_mode()
    assert alg.actor_critic.training

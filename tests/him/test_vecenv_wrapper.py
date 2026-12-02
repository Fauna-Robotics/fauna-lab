# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Wrapper tests with a fake Isaac Lab env; the RSL-RL base class methods are patched out."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest
import torch

NUM_ENVS = 3
WIDTH = 2
N_HISTORY = 3


def _modules():
    try:
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

        from fauna_lab.rl.him.him_vecenv_wrapper import HIMRslRlVecEnvWrapper
    except Exception as exc:
        pytest.skip(f"isaaclab_rl not importable: {exc}")
    return RslRlVecEnvWrapper, HIMRslRlVecEnvWrapper


class _FakeObservationManager:
    def __init__(self, env):
        self._env = env

    def compute(self):
        return {"policy": self._env.policy_obs.clone(), "critic": self._env.policy_obs.sum(-1, keepdim=True)}


class _FakeEnv:
    def __init__(self, with_history: bool = True):
        self.num_envs = NUM_ENVS
        self.device = "cpu"
        self.cfg = SimpleNamespace(n_history=N_HISTORY) if with_history else SimpleNamespace()
        self.policy_obs = torch.full((NUM_ENVS, WIDTH), 0.5)
        self.observation_manager = _FakeObservationManager(self)
        self.step_dt = 0.02
        self.reward_manager = SimpleNamespace(
            active_terms=["track", "energy"], _step_reward=torch.tensor([[1.0, -2.0]] * NUM_ENVS)
        )
        self.next_dones = torch.zeros(NUM_ENVS, dtype=torch.bool)
        self.counter = 0

    @property
    def unwrapped(self):
        return self


@pytest.fixture
def wrapper_factory(monkeypatch):
    base_cls, wrapper_cls = _modules()

    def fake_init(self, env):
        self.env = env
        for name, value in (("num_envs", env.num_envs), ("device", env.device), ("cfg", env.cfg)):
            # Some of these are read-only properties on the real base class.
            with contextlib.suppress(AttributeError):
                setattr(self, name, value)

    def fake_step(self, actions):
        env = self.env.unwrapped
        env.counter += 1
        env.policy_obs = torch.full((NUM_ENVS, WIDTH), float(env.counter))
        obs = env.observation_manager.compute()
        dones = env.next_dones.clone()
        extras = {"time_outs": torch.zeros(NUM_ENVS, dtype=torch.bool)}
        return obs, torch.ones(NUM_ENVS), dones, extras

    monkeypatch.setattr(base_cls, "__init__", fake_init)
    monkeypatch.setattr(base_cls, "step", fake_step)
    if not isinstance(getattr(base_cls, "unwrapped", None), property):
        monkeypatch.setattr(base_cls, "unwrapped", property(lambda self: self.env.unwrapped), raising=False)

    def make(**env_kwargs):
        env = _FakeEnv(**env_kwargs)
        return wrapper_cls(env), env

    return make


def test_requires_n_history(wrapper_factory):
    with pytest.raises(ValueError):
        wrapper_factory(with_history=False)


def test_history_init_and_get_observations(wrapper_factory):
    wrapper, env = wrapper_factory()
    assert wrapper.n_history == N_HISTORY
    assert wrapper.num_one_step_obs == WIDTH
    assert wrapper.num_obs == WIDTH * N_HISTORY
    assert torch.equal(env.observation_history, torch.zeros(NUM_ENVS, WIDTH * N_HISTORY))

    history, extras = wrapper.get_observations()
    assert history.shape == (NUM_ENVS, WIDTH * N_HISTORY)
    assert torch.all(history[:, :WIDTH] == 0.5)
    assert torch.all(history[:, WIDTH:] == 0.0)
    assert torch.all(extras["observations"]["policy"] == 0.5)
    assert torch.equal(env.observation_history, history)


def test_step_rolls_and_resets(wrapper_factory):
    wrapper, env = wrapper_factory()
    wrapper.get_observations()
    actions = torch.zeros(NUM_ENVS, 1)

    history, rewards, dones, extras = wrapper.step(actions)
    assert history[0].tolist() == [1.0, 1.0, 0.5, 0.5, 0.0, 0.0]
    assert "reward_terms" not in extras
    assert torch.all(extras["observations"]["policy"] == 1.0)

    env.next_dones = torch.tensor([False, True, False])
    history, _, _, extras = wrapper.step(actions)
    assert history[0].tolist() == [2.0, 2.0, 1.0, 1.0, 0.5, 0.5]
    assert history[1].tolist() == [2.0] * (WIDTH * N_HISTORY)
    assert torch.equal(env.observation_history, history)

    extras["observations"]["policy"].add_(100.0)
    assert torch.all(history[:, :WIDTH] == 2.0)


def test_reward_terms(wrapper_factory):
    wrapper, env = wrapper_factory()
    wrapper.publish_reward_terms = True
    terms = wrapper.reward_terms()
    torch.testing.assert_close(terms, torch.tensor([[0.02, -0.04]] * NUM_ENVS))
    terms.add_(1.0)
    assert env.reward_manager._step_reward[0, 0].item() == 1.0
    _, _, _, extras = wrapper.step(torch.zeros(NUM_ENVS, 1))
    assert extras["reward_terms"].shape == (NUM_ENVS, 2)

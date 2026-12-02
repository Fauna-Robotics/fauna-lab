# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch

from fauna_lab.rl.him.him_rollout_storage import HIMRolloutStorage, Transition


def _transition(num_envs: int, obs_dim: int, priv_dim: int, act_dim: int, fill: float = 0.0) -> Transition:
    t = Transition()
    t.observations = torch.full((num_envs, obs_dim), fill)
    t.critic_observations = torch.full((num_envs, priv_dim), fill + 0.5)
    t.next_critic_observations = torch.full((num_envs, priv_dim), fill + 0.25)
    t.actions = torch.full((num_envs, act_dim), fill)
    t.rewards = torch.full((num_envs,), fill)
    t.dones = torch.zeros(num_envs, dtype=torch.bool)
    t.values = torch.full((num_envs, 1), fill)
    t.actions_log_prob = torch.full((num_envs,), fill)
    t.action_mean = torch.full((num_envs, act_dim), fill)
    t.action_sigma = torch.full((num_envs, act_dim), fill + 1.0)
    return t


def test_transition_clear():
    t = Transition()
    names = [
        "observations",
        "critic_observations",
        "actions",
        "rewards",
        "dones",
        "values",
        "actions_log_prob",
        "action_mean",
        "action_sigma",
        "next_critic_observations",
    ]
    for name in names:
        assert getattr(t, name) is None
        setattr(t, name, 1)
    t.clear()
    for name in names:
        assert getattr(t, name) is None


def test_shapes_and_dtypes():
    s = HIMRolloutStorage(3, 5, (7,), (9,), (2,))
    assert s.step == 0
    assert s.num_envs == 3 and s.num_transitions_per_env == 5
    assert s.obs_shape == (7,) and s.privileged_obs_shape == (9,) and s.actions_shape == (2,)
    assert s.observations.shape == (5, 3, 7)
    assert s.privileged_observations.shape == (5, 3, 9)
    assert s.next_privileged_observations.shape == (5, 3, 9)
    for name in ("rewards", "actions_log_prob", "values", "returns", "advantages"):
        assert getattr(s, name).shape == (5, 3, 1)
        assert getattr(s, name).dtype == torch.float32
    assert s.dones.shape == (5, 3, 1) and s.dones.dtype == torch.uint8
    assert s.actions.shape == (5, 3, 2) and s.mu.shape == (5, 3, 2) and s.sigma.shape == (5, 3, 2)

    no_priv = HIMRolloutStorage(3, 5, (7,), (None,), (2,))
    assert no_priv.privileged_observations is None
    assert no_priv.next_privileged_observations is None


def test_add_transitions_and_overflow():
    s = HIMRolloutStorage(2, 3, (4,), (6,), (2,))
    for i in range(3):
        t = _transition(2, 4, 6, 2, fill=float(i))
        t.dones[1] = True
        s.add_transitions(t)
    assert s.step == 3
    assert torch.all(s.observations[2] == 2.0)
    assert torch.all(s.privileged_observations[1] == 1.5)
    assert torch.all(s.next_privileged_observations[1] == 1.25)
    assert torch.all(s.rewards[2] == 2.0)
    assert torch.all(s.actions_log_prob[1] == 1.0)
    assert torch.all(s.sigma[0] == 1.0)
    assert s.dones[:, :, 0].tolist() == [[0, 1], [0, 1], [0, 1]]
    with pytest.raises(AssertionError):
        s.add_transitions(_transition(2, 4, 6, 2))
    s.clear()
    assert s.step == 0
    s.add_transitions(_transition(2, 4, 6, 2))
    assert s.step == 1


def test_gae_hand_computed():
    s = HIMRolloutStorage(1, 3, (1,), (1,), (1,))
    s.rewards[:, 0, 0] = torch.tensor([1.0, 2.0, 3.0])
    s.values[:, 0, 0] = torch.tensor([0.5, 1.0, 1.5])
    s.dones[:, 0, 0] = torch.tensor([0, 1, 0], dtype=torch.uint8)
    s.compute_returns(torch.tensor([[2.0]]), gamma=0.9, lam=0.5)
    # t=2: delta = 3 + 0.9*2 - 1.5 = 3.3; t=1 (done): delta = 2 - 1 = 1; t=0: 1 + 0.9*1 - 0.5 + 0.45*1 = 1.85
    expected_returns = torch.tensor([2.35, 2.0, 4.8])
    torch.testing.assert_close(s.returns[:, 0, 0], expected_returns)
    raw = torch.tensor([1.85, 1.0, 3.3])
    expected_adv = (raw - raw.mean()) / (raw.std() + 1e-8)
    torch.testing.assert_close(s.advantages[:, 0, 0], expected_adv)


def test_statistics():
    s = HIMRolloutStorage(2, 4, (1,), (1,), (1,))
    s.dones[1, 0, 0] = 1
    s.rewards[:] = 2.0
    mean_len, mean_rew = s.get_statistics()
    assert mean_len.item() == pytest.approx(8.0 / 3.0)
    assert mean_rew.item() == pytest.approx(2.0)

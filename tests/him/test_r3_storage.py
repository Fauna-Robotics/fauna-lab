# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import inspect
from types import SimpleNamespace

import pytest
import torch

from fauna_lab.rl.him.him_rollout_storage import HIMRolloutStorage

E, T, OBS, PRIV, ACT = 3, 4, 5, 7, 2
N = E * T

OFFSETS = {
    "obs": 0.0,
    "critic": 10.0,
    "next_critic": 20.0,
    "actions": 30.0,
    "mu": 40.0,
    "sigma": 50.0,
    "reward": 60.0,
    "value": 70.0,
    "log_prob": 80.0,
    "returns": 90.0,
    "advantages": 95.0,
}


def make_storage(privileged=True):
    priv_shape = (PRIV,) if privileged else (None,)
    return HIMRolloutStorage(E, T, (OBS,), priv_shape, (ACT,), device="cpu")


def code(t, e, width, kind):
    return (t * E + e) * 100.0 + OFFSETS[kind] + torch.arange(width, dtype=torch.float32)


def step_rows(t, width, kind):
    return torch.stack([code(t, e, width, kind) for e in range(E)])


def is_done(t, e):
    return (t + 2 * e) % 3 == 0


def make_transition(t, privileged=True):
    return SimpleNamespace(
        observations=step_rows(t, OBS, "obs"),
        critic_observations=step_rows(t, PRIV, "critic") if privileged else None,
        next_critic_observations=step_rows(t, PRIV, "next_critic") if privileged else None,
        actions=step_rows(t, ACT, "actions"),
        rewards=step_rows(t, 1, "reward")[:, 0],
        dones=torch.tensor([is_done(t, e) for e in range(E)]),
        values=step_rows(t, 1, "value"),
        actions_log_prob=step_rows(t, 1, "log_prob")[:, 0],
        action_mean=step_rows(t, ACT, "mu"),
        action_sigma=step_rows(t, ACT, "sigma"),
        teacher_mu=None,
        teacher_sigma=None,
        teacher_mask=None,
    )


def filled_storage(privileged=True):
    storage = make_storage(privileged)
    for t in range(T):
        storage.add_transitions(make_transition(t, privileged))
    for t in range(T):
        storage.returns[t] = step_rows(t, 1, "returns")
        storage.advantages[t] = step_rows(t, 1, "advantages")
    return storage


def sample_index(batch):
    return (batch.obs[:, 0] / 100.0).round().long()


def test_shapes_and_dtypes_with_privileged():
    storage = make_storage()
    assert storage.step == 0
    assert (storage.num_envs, storage.num_transitions_per_env) == (E, T)
    assert storage.obs_shape == (OBS,) and storage.privileged_obs_shape == (PRIV,)
    assert storage.actions_shape == (ACT,)
    expected = {
        "observations": (T, E, OBS),
        "privileged_observations": (T, E, PRIV),
        "next_privileged_observations": (T, E, PRIV),
        "rewards": (T, E, 1),
        "values": (T, E, 1),
        "returns": (T, E, 1),
        "advantages": (T, E, 1),
        "actions_log_prob": (T, E, 1),
        "actions": (T, E, ACT),
        "mu": (T, E, ACT),
        "sigma": (T, E, ACT),
    }
    for name, shape in expected.items():
        buffer = getattr(storage, name)
        assert buffer.shape == shape, name
        assert buffer.dtype == torch.float32, name
        assert torch.count_nonzero(buffer) == 0, name
    assert storage.dones.shape == (T, E, 1)
    assert storage.dones.dtype == torch.uint8


def test_shapes_without_privileged():
    storage = make_storage(privileged=False)
    assert storage.privileged_observations is None
    assert storage.next_privileged_observations is None
    assert storage.observations.shape == (T, E, OBS)
    assert storage.dones.dtype == torch.uint8


def test_add_transitions_writes_each_field_into_its_slot():
    storage = make_storage()
    for t in range(T):
        storage.add_transitions(make_transition(t))
        assert storage.step == t + 1
    for t in range(T):
        assert torch.equal(storage.observations[t], step_rows(t, OBS, "obs"))
        assert torch.equal(storage.privileged_observations[t], step_rows(t, PRIV, "critic"))
        assert torch.equal(storage.next_privileged_observations[t], step_rows(t, PRIV, "next_critic"))
        assert torch.equal(storage.actions[t], step_rows(t, ACT, "actions"))
        assert torch.equal(storage.mu[t], step_rows(t, ACT, "mu"))
        assert torch.equal(storage.sigma[t], step_rows(t, ACT, "sigma"))
        assert torch.equal(storage.rewards[t], step_rows(t, 1, "reward"))
        assert torch.equal(storage.values[t], step_rows(t, 1, "value"))
        assert torch.equal(storage.actions_log_prob[t], step_rows(t, 1, "log_prob"))
        expected_dones = torch.tensor([[int(is_done(t, e))] for e in range(E)], dtype=torch.uint8)
        assert torch.equal(storage.dones[t], expected_dones)
    assert storage.dones.dtype == torch.uint8


def test_add_transitions_without_privileged_ignores_critic_fields():
    storage = make_storage(privileged=False)
    transition = make_transition(0, privileged=True)
    storage.add_transitions(transition)
    storage.add_transitions(make_transition(1, privileged=False))
    assert storage.step == 2
    assert torch.equal(storage.observations[1], step_rows(1, OBS, "obs"))


def test_overflow_raises_and_writes_nothing():
    storage = filled_storage()
    before = {
        name: getattr(storage, name).clone()
        for name in (
            "observations",
            "privileged_observations",
            "next_privileged_observations",
            "actions",
            "rewards",
            "dones",
            "values",
            "actions_log_prob",
            "mu",
            "sigma",
        )
    }
    extra = make_transition(0)
    extra.observations = torch.full((E, OBS), -1.0)
    with pytest.raises(AssertionError, match="Rollout buffer overflow"):
        storage.add_transitions(extra)
    assert storage.step == T
    for name, value in before.items():
        assert torch.equal(getattr(storage, name), value), name


def test_clear_resets_step_and_keeps_contents():
    storage = filled_storage()
    observations = storage.observations.clone()
    storage.clear()
    assert storage.step == 0
    assert torch.equal(storage.observations, observations)
    storage.add_transitions(make_transition(2))
    assert storage.step == 1
    assert torch.equal(storage.observations[0], step_rows(2, OBS, "obs"))


def test_next_critic_observation_stays_with_its_step():
    storage = filled_storage()
    assert storage.dones.sum() > 0
    done_rows_seen = 0
    torch.manual_seed(0)
    for batch in storage.mini_batch_generator(num_mini_batches=4, num_epochs=2):
        assert batch.dones.dtype == torch.uint8
        assert batch.dones.shape == (N // 4, 1)
        for row, index in enumerate(sample_index(batch).tolist()):
            t, e = divmod(index, E)
            assert torch.equal(batch.obs[row], code(t, e, OBS, "obs"))
            assert torch.equal(batch.critic_obs[row], code(t, e, PRIV, "critic"))
            assert torch.equal(batch.next_critic_obs[row], code(t, e, PRIV, "next_critic"))
            assert torch.equal(batch.actions[row], code(t, e, ACT, "actions"))
            assert torch.equal(batch.old_mu[row], code(t, e, ACT, "mu"))
            assert torch.equal(batch.old_sigma[row], code(t, e, ACT, "sigma"))
            assert torch.equal(batch.old_values[row], code(t, e, 1, "value"))
            assert torch.equal(batch.old_log_prob[row], code(t, e, 1, "log_prob"))
            assert torch.equal(batch.returns[row], code(t, e, 1, "returns"))
            assert torch.equal(batch.advantages[row], code(t, e, 1, "advantages"))
            assert int(batch.dones[row, 0]) == int(is_done(t, e))
            done_rows_seen += int(is_done(t, e))
    assert done_rows_seen > 0


@pytest.mark.parametrize("num_mini_batches", [1, 4, 5])
def test_generator_coverage_and_order(num_mini_batches):
    storage = make_storage()
    storage.observations[..., 0] = torch.arange(N, dtype=torch.float32).reshape(T, E)
    num_epochs = 3
    batch_size = N // num_mini_batches

    torch.manual_seed(123)
    batches = list(storage.mini_batch_generator(num_mini_batches, num_epochs))
    after = torch.rand(4)
    torch.manual_seed(123)
    used = torch.randperm(num_mini_batches * batch_size)
    expected_after = torch.rand(4)

    assert len(batches) == num_epochs * num_mini_batches
    for batch in batches:
        for field in (
            "obs",
            "critic_obs",
            "next_critic_obs",
            "actions",
            "old_values",
            "advantages",
            "returns",
            "old_log_prob",
            "old_mu",
            "old_sigma",
            "dones",
        ):
            assert getattr(batch, field).shape[0] == batch_size
    for epoch in range(num_epochs):
        epoch_batches = batches[epoch * num_mini_batches : (epoch + 1) * num_mini_batches]
        order = torch.cat([batch.obs[:, 0] for batch in epoch_batches]).long()
        assert order.unique().numel() == order.numel()
        assert torch.equal(order, used)
    assert torch.equal(after, expected_after)


def test_generator_is_lazy():
    storage = make_storage()
    generator = storage.mini_batch_generator(2, 3)
    assert inspect.isgenerator(generator)
    first = next(generator)
    assert first.obs.shape == (N // 2, OBS)
    assert sum(1 for _ in generator) == 5


def test_without_privileged_critic_views_are_actor_observations():
    storage = make_storage(privileged=False)
    storage.observations.copy_(torch.randn(T, E, OBS))
    storage.observations[..., 0] = torch.arange(N, dtype=torch.float32).reshape(T, E)
    storage.advantages = torch.arange(N, dtype=torch.float32).reshape(T, E, 1) + 0.25
    torch.manual_seed(1)
    for batch in storage.mini_batch_generator(3, 2):
        assert torch.equal(batch.critic_obs, batch.obs)
        assert torch.equal(batch.next_critic_obs, batch.obs)
        assert torch.equal(batch.advantages[:, 0], batch.obs[:, 0] + 0.25)


def test_advantages_rebound_before_iteration_are_served():
    storage = make_storage()
    storage.observations[..., 0] = torch.arange(N, dtype=torch.float32).reshape(T, E)
    generator = storage.mini_batch_generator(2, 1)
    storage.advantages = -torch.arange(N, dtype=torch.float32).reshape(T, E, 1)
    for batch in generator:
        assert torch.equal(batch.advantages[:, 0], -batch.obs[:, 0])

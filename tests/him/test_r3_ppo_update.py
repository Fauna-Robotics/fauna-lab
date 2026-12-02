# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import inspect
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.distributions import Normal

from fauna_lab.rl.fim.fim_ppo import FIMPPO
from fauna_lab.rl.him.him_ppo import HIMPPO
from fauna_lab.rl.him.him_rollout_storage import HIMRolloutStorage
from fauna_lab.rl.lr_sync import follow_learning_rate, set_optimizer_lr

E, T, OBS, PRIV, ACT = 4, 6, 6, 5, 3
N = E * T

POLICY_PARAMETERS = ("actor.weight", "actor.bias", "log_std", "critic.weight", "critic.bias")
PPO_KEYS = ["symmetry_policy_loss", "symmetry_value_loss", "value_loss", "surrogate_loss"]

BASE_KWARGS = dict(
    num_learning_epochs=1,
    num_mini_batches=1,
    clip_param=0.2,
    gamma=0.99,
    lam=0.95,
    value_loss_coef=1.0,
    entropy_coef=0.01,
    learning_rate=1e-3,
    max_grad_norm=0.5,
    use_clipped_value_loss=True,
    schedule="fixed",
    desired_kl=0.01,
    device="cpu",
    symmetry_beta=0.0,
    symmetry_manager=None,
    use_amp=False,
)


class FakeEstimator(nn.Module):
    def __init__(self, in_dim, out_dim, loss_name, learning_rate=1e-3):
        super().__init__()
        self.net = nn.Linear(in_dim, out_dim)
        self.learning_rate = learning_rate
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=learning_rate)
        self.loss_name = loss_name
        self.calls = []
        self.snapshots = []
        self.returned = []

    def update(self, obs_history, target, lr=None, dones=None):
        follow_learning_rate(self, lr)
        loss = (self.net(obs_history) - target).pow(2).mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.calls.append(
            SimpleNamespace(
                obs=obs_history.detach().clone(),
                target=target.detach().clone(),
                lr=lr,
                dones=None if dones is None else dones.clone(),
            )
        )
        self.snapshots.append(
            SimpleNamespace(
                params=[p.detach().clone() for p in self.net.parameters()],
                grads=[p.grad.detach().clone() for p in self.net.parameters()],
            )
        )
        losses = {self.loss_name: loss.detach(), f"{self.loss_name}_count": float(len(self.calls) - 1)}
        self.returned.append(losses)
        return losses


class FakeActorCritic(nn.Module):
    def __init__(self, with_inverse=False):
        super().__init__()
        self.actor = nn.Linear(OBS, ACT)
        self.log_std = nn.Parameter(torch.full((ACT,), -0.5))
        self.critic = nn.Linear(PRIV, 1)
        self.estimator = FakeEstimator(OBS, PRIV, "estimation_loss")
        if with_inverse:
            self.inverse_estimator = FakeEstimator(OBS, PRIV, "inverse_loss")
        self.distribution = None

    def update_distribution(self, obs):
        mean = self.actor(obs)
        self.distribution = Normal(mean, self.log_std.exp().expand_as(mean))

    def act(self, obs):
        self.update_distribution(obs)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def evaluate(self, critic_obs):
        return self.critic(critic_obs)

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)


def fill_rollout(storage, model, seed):
    generator = torch.Generator().manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, generator=generator)

    obs = randn(T, E, OBS)
    critic = randn(T, E, PRIV)
    with torch.no_grad():
        mean = model.actor(obs)
        std = model.log_std.exp().expand_as(mean)
        actions = mean + std * randn(T, E, ACT)
        log_prob = Normal(mean, std).log_prob(actions).sum(dim=-1, keepdim=True)
        values = model.critic(critic)
    storage.observations.copy_(obs)
    storage.privileged_observations.copy_(critic)
    storage.next_privileged_observations.copy_(randn(T, E, PRIV))
    storage.actions.copy_(actions)
    storage.actions_log_prob.copy_(log_prob + 0.3 * randn(T, E, 1))
    storage.values.copy_(values + 0.3 * randn(T, E, 1))
    storage.returns.copy_(values + randn(T, E, 1))
    storage.advantages = randn(T, E, 1)
    storage.mu.copy_(mean + 0.05 * randn(T, E, ACT))
    storage.sigma.copy_(std * (1.0 + 0.1 * torch.rand(T, E, ACT, generator=generator)))
    storage.dones.copy_(torch.rand(T, E, 1, generator=generator) < 0.2)
    storage.rewards.copy_(randn(T, E, 1))
    storage.step = T


def make_alg(cls=HIMPPO, with_inverse=False, **overrides):
    torch.manual_seed(0)
    model = FakeActorCritic(with_inverse)
    kwargs = {**BASE_KWARGS, **overrides}
    parameters = inspect.signature(cls.__init__).parameters
    if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        kwargs = {name: value for name, value in kwargs.items() if name in parameters}
    alg = cls(model, **kwargs)
    alg.storage = HIMRolloutStorage(E, T, (OBS,), (PRIV,), (ACT,), device="cpu")
    fill_rollout(alg.storage, alg.actor_critic, seed=1)
    return alg


def flat_rollout(storage):
    sources = {
        "obs": storage.observations,
        "critic_obs": storage.privileged_observations,
        "next_critic_obs": storage.next_privileged_observations,
        "actions": storage.actions,
        "old_values": storage.values,
        "advantages": storage.advantages,
        "returns": storage.returns,
        "old_log_prob": storage.actions_log_prob,
        "old_mu": storage.mu,
        "old_sigma": storage.sigma,
        "dones": storage.dones,
    }
    return {name: buffer.flatten(0, 1).clone() for name, buffer in sources.items()}


def reference_optimizer(alg, model):
    group = alg.optimizer.param_groups[0]
    return torch.optim.Adam(
        model.parameters(),
        lr=alg.learning_rate,
        betas=group["betas"],
        eps=group["eps"],
        weight_decay=group["weight_decay"],
        amsgrad=group.get("amsgrad", False),
        fused=True,
    )


def reference_step(alg, model, optimizer, batch):
    clip = alg.clip_param
    model.act(batch["obs"])
    log_prob = model.get_actions_log_prob(batch["actions"])
    value = model.evaluate(batch["critic_obs"])
    entropy = model.entropy

    ratio = torch.exp(log_prob - batch["old_log_prob"].squeeze(-1))
    advantages = batch["advantages"].squeeze(-1)
    surrogate = torch.max(-advantages * ratio, -advantages * torch.clamp(ratio, 1.0 - clip, 1.0 + clip)).mean()
    old_values, returns = batch["old_values"], batch["returns"]
    clipped = old_values + (value - old_values).clamp(-clip, clip)
    value_loss = torch.max((value - returns).pow(2), (clipped - returns).pow(2)).mean()
    loss = surrogate + alg.value_loss_coef * value_loss - alg.entropy_coef * entropy.mean()

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), alg.max_grad_norm)
    optimizer.step()
    return surrogate.item(), value_loss.item()


def record_outputs(alg, method_name):
    original = getattr(alg, method_name)
    outputs = []

    def recording(*args, **kwargs):
        result = original(*args, **kwargs)
        outputs.append(result.detach().float().clone())
        return result

    setattr(alg, method_name, recording)
    return outputs


def running_mean(values, count):
    total = values[0]
    for value in values[1:]:
        total = total + value
    return float(total.reshape(()).float() / count)


def batch_rows(permutation, index, num_mini_batches):
    size = N // num_mini_batches
    position = index % num_mini_batches
    return permutation[position * size : (position + 1) * size]


def test_single_batch_update_matches_reference():
    alg = make_alg()
    model = alg.actor_critic
    reference = FakeActorCritic()
    reference.load_state_dict(model.state_dict())
    optimizer = reference_optimizer(alg, reference)
    flat = flat_rollout(alg.storage)
    initial = {name: p.detach().clone() for name, p in model.named_parameters()}

    torch.manual_seed(42)
    result = alg.update()
    torch.manual_seed(42)
    rows = torch.randperm(N)
    batch = {name: values[rows] for name, values in flat.items()}
    surrogate, value_loss = reference_step(alg, reference, optimizer, batch)

    assert list(result) == PPO_KEYS + ["estimation_loss", "estimation_loss_count"]
    assert all(isinstance(value, float) for value in result.values())
    assert result["symmetry_policy_loss"] == 0.0
    assert result["symmetry_value_loss"] == 0.0
    assert result["surrogate_loss"] == pytest.approx(surrogate, rel=1e-5, abs=1e-6)
    assert result["value_loss"] == pytest.approx(value_loss, rel=1e-5, abs=1e-6)
    estimator = model.estimator
    assert result["estimation_loss"] == float(estimator.returned[0]["estimation_loss"].float() / 1)
    assert result["estimation_loss_count"] == 0.0

    (call,) = estimator.calls
    assert torch.equal(call.obs, batch["obs"])
    assert torch.equal(call.target, batch["next_critic_obs"])
    assert torch.equal(call.dones, batch["dones"])
    assert call.lr == alg.learning_rate

    updated = dict(model.named_parameters())
    expected = dict(reference.named_parameters())
    for name in POLICY_PARAMETERS:
        assert not torch.equal(updated[name].detach(), initial[name]), name
        torch.testing.assert_close(updated[name].detach(), expected[name].detach(), rtol=1e-5, atol=1e-6)
    assert alg.storage.step == 0


def test_two_epochs_two_batches_average_and_route_rows():
    alg = make_alg(num_learning_epochs=2, num_mini_batches=2)
    value_losses = record_outputs(alg, "_get_value_loss")
    surrogate_losses = record_outputs(alg, "_get_surrogate_loss")
    flat = flat_rollout(alg.storage)

    torch.manual_seed(5)
    result = alg.update()
    torch.manual_seed(5)
    permutation = torch.randperm(N)

    estimator = alg.actor_critic.estimator
    assert len(estimator.calls) == 4
    for index, call in enumerate(estimator.calls):
        rows = batch_rows(permutation, index, 2)
        assert call.obs.shape[0] == N // 2
        assert torch.equal(call.obs, flat["obs"][rows])
        assert torch.equal(call.target, flat["next_critic_obs"][rows])
        assert torch.equal(call.dones, flat["dones"][rows])
        assert call.lr == alg.learning_rate

    assert list(result) == PPO_KEYS + ["estimation_loss", "estimation_loss_count"]
    assert len(value_losses) == len(surrogate_losses) == 4
    assert result["value_loss"] == running_mean(value_losses, 4)
    assert result["surrogate_loss"] == running_mean(surrogate_losses, 4)
    estimation = [losses["estimation_loss"].float() for losses in estimator.returned]
    assert result["estimation_loss"] == running_mean(estimation, 4)
    assert result["estimation_loss_count"] == (0.0 + 1.0 + 2.0 + 3.0) / 4
    assert result["symmetry_policy_loss"] == 0.0
    assert result["symmetry_value_loss"] == 0.0
    assert alg.storage.step == 0


@pytest.mark.parametrize("epochs,mini_batches", [(1, 1), (2, 2)])
def test_ppo_step_does_not_move_estimator_parameters(epochs, mini_batches):
    alg = make_alg(num_learning_epochs=epochs, num_mini_batches=mini_batches)
    estimator = alg.actor_critic.estimator
    ppo_parameters = {id(p) for group in alg.optimizer.param_groups for p in group["params"]}
    assert all(id(p) in ppo_parameters for p in estimator.net.parameters())
    initial = [p.detach().clone() for p in estimator.net.parameters()]

    torch.manual_seed(3)
    alg.update()

    last = estimator.snapshots[-1]
    assert any(bool(grad.abs().sum() > 0) for grad in last.grads)
    for parameter, snapshot, start in zip(estimator.net.parameters(), last.params, initial, strict=True):
        assert not torch.equal(snapshot, start)
        assert torch.equal(parameter.detach(), snapshot)


@pytest.mark.parametrize("cls", [HIMPPO, FIMPPO])
def test_estimators_receive_lr_after_adaptation(cls):
    with_inverse = cls is FIMPPO
    alg = make_alg(
        cls, with_inverse=with_inverse, schedule="adaptive", desired_kl=1e3, num_learning_epochs=2, num_mini_batches=2
    )
    flat = flat_rollout(alg.storage)
    adapted = []
    adapt = alg._adapt_learning_rate

    def recording_adapt(*args):
        adapt(*args)
        adapted.append(alg.learning_rate)

    alg._adapt_learning_rate = recording_adapt
    lr = alg.learning_rate
    expected = []
    for _ in range(4):
        lr = f32(min(f32(1e-2), f32(lr) * 1.5))
        expected.append(lr)

    torch.manual_seed(9)
    result = alg.update()
    torch.manual_seed(9)
    permutation = torch.randperm(N)

    assert adapted == expected
    model = alg.actor_critic
    estimators = [model.estimator] + ([model.inverse_estimator] if with_inverse else [])
    for estimator in estimators:
        assert [call.lr for call in estimator.calls] == expected
        assert estimator.learning_rate == expected[-1]
        assert all(group["lr"] == expected[-1] for group in estimator.optimizer.param_groups)
    assert all(group["lr"] == expected[-1] for group in alg.optimizer.param_groups)
    if with_inverse:
        for index, call in enumerate(model.inverse_estimator.calls):
            assert torch.equal(call.target, flat["critic_obs"][batch_rows(permutation, index, 2)])
        assert "inverse_loss" in result


def gaussians(delta, batch=4, dims=1):
    sigma = torch.ones(batch, dims)
    mu = torch.full((batch, dims), delta)
    return sigma, sigma.clone(), mu, torch.zeros(batch, dims)


def adaptive_alg():
    alg = make_alg(schedule="adaptive", desired_kl=0.01)
    alg.optimizer.add_param_group({"params": [nn.Parameter(torch.zeros(2))], "lr": 0.5})
    return alg


def f32(x):
    """`x` rounded to float32: the adaptive schedule evaluates in float32."""
    return float(torch.tensor(x, dtype=torch.float32))


def assert_lr_everywhere(alg, lr):
    assert isinstance(alg.learning_rate, float)
    assert alg.learning_rate == lr
    assert all(group["lr"] == lr for group in alg.optimizer.param_groups)


def test_large_kl_divides_down_to_floor():
    alg = adaptive_alg()
    expected = alg.learning_rate
    for _ in range(30):
        alg._adapt_learning_rate(*gaussians(1.0))
        expected = max(f32(1e-5), f32(f32(expected) / 1.5))
        assert_lr_everywhere(alg, expected)
    assert alg.learning_rate == f32(1e-5)


def test_small_kl_multiplies_up_to_cap():
    alg = adaptive_alg()
    expected = alg.learning_rate
    for _ in range(15):
        alg._adapt_learning_rate(*gaussians(0.0))
        expected = min(f32(1e-2), f32(f32(expected) * 1.5))
        assert_lr_everywhere(alg, expected)
    assert alg.learning_rate == f32(1e-2)


@pytest.mark.parametrize("inputs", [gaussians(0.15), gaussians(0.0, dims=0)], ids=["between", "zero"])
def test_kl_between_or_zero_keeps_lr_but_resyncs_groups(inputs):
    alg = adaptive_alg()
    lr = alg.learning_rate
    set_optimizer_lr(alg.optimizer, 0.123)
    alg._adapt_learning_rate(*inputs)
    assert_lr_everywhere(alg, f32(lr))


@pytest.mark.parametrize("schedule,desired_kl", [("fixed", 0.01), ("adaptive", None)])
def test_inactive_schedule_changes_nothing(schedule, desired_kl):
    alg = adaptive_alg()
    alg.schedule = schedule
    alg.desired_kl = desired_kl
    lr = alg.learning_rate
    set_optimizer_lr(alg.optimizer, 0.123)
    alg._adapt_learning_rate(*gaussians(1.0))
    assert alg.learning_rate == lr
    assert all(group["lr"] == 0.123 for group in alg.optimizer.param_groups)


def test_kl_matches_hand_computation():
    generator = torch.Generator().manual_seed(4)
    mu = torch.randn(16, ACT, generator=generator, dtype=torch.float64).requires_grad_()
    old_mu = mu.detach() + 0.2 * torch.randn(16, ACT, generator=generator, dtype=torch.float64)
    sigma = (0.5 + torch.rand(16, ACT, generator=generator, dtype=torch.float64)).requires_grad_()
    old_sigma = sigma.detach() * (1.0 + 0.3 * torch.rand(16, ACT, generator=generator, dtype=torch.float64))

    s, os_, m, om = (x.detach().float() for x in (sigma, old_sigma, mu, old_mu))
    per_sample = (torch.log(s / os_ + 1e-5) + (os_**2 + (om - m) ** 2) / (2.0 * s**2) - 0.5).sum(dim=-1)
    kl = float(per_sample.mean())
    assert kl > 0

    cases = [
        (kl / 2 * (1 - 1e-4), f32(f32(1e-3) / 1.5)),
        (kl / 2 * (1 + 1e-4), f32(1e-3)),
        (2 * kl * (1 - 1e-4), f32(1e-3)),
        (2 * kl * (1 + 1e-4), f32(f32(1e-3) * 1.5)),
    ]
    alg = adaptive_alg()
    for desired_kl, expected in cases:
        alg.learning_rate = 1e-3
        alg.desired_kl = desired_kl
        alg._adapt_learning_rate(sigma, old_sigma, mu, old_mu)
        assert_lr_everywhere(alg, expected)


def lr_holder():
    first, second = nn.Parameter(torch.zeros(2)), nn.Parameter(torch.zeros(3))
    optimizer = torch.optim.Adam([{"params": [first], "lr": 1e-3}, {"params": [second], "lr": 2e-3}])
    tensor_lr = torch.tensor(5e-4)
    optimizer.param_groups[1]["lr"] = tensor_lr
    return SimpleNamespace(learning_rate=7e-4, optimizer=optimizer), tensor_lr


def test_follow_learning_rate_none_leaves_everything():
    holder, tensor_lr = lr_holder()
    follow_learning_rate(holder, None)
    assert holder.learning_rate == 7e-4
    assert holder.optimizer.param_groups[0]["lr"] == 1e-3
    assert holder.optimizer.param_groups[1]["lr"] is tensor_lr


def test_follow_learning_rate_value_sets_attribute_and_groups():
    holder, _ = lr_holder()
    follow_learning_rate(holder, 3e-4)
    assert holder.learning_rate == 3e-4
    assert all(group["lr"] == 3e-4 for group in holder.optimizer.param_groups)

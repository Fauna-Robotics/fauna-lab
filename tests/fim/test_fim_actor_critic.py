# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import io

import torch
from torch import nn

from fauna_lab.rl.fim.inverse_estimator import InverseEstimator


def _history(layout, n_history, batch=16, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(batch, layout.policy_width * n_history, generator=gen)


class _ProbeActor(nn.Module):
    def __init__(self, num_actions):
        super().__init__()
        self.num_actions = num_actions
        self.last_input = None

    def forward(self, x):
        self.last_input = x.detach().clone()
        return x[:, : self.num_actions] * 0.0


def test_is_not_recurrent():
    from fauna_lab.rl.fim.fim_actor_critic import FIMActorCritic
    from fauna_lab.rl.him.him_actor_critic import HIMActorCritic

    assert FIMActorCritic.is_recurrent is False
    assert issubclass(FIMActorCritic, HIMActorCritic)


def test_attributes_and_shapes(make_actor_critic, layout):
    n_history = 3
    ac = make_actor_critic(n_history=n_history, num_envs=5)

    assert ac.num_envs == 5
    assert isinstance(ac.inverse_estimator, InverseEstimator)
    assert ac.inverse_estimator_obs_inds is ac.inverse_estimator.obs_inds
    assert ac.inverse_estimator.num_obs == layout.inverse_num_obs
    assert ac.inverse_estimator.estimated_actions_dim == len(layout.inverse_target_inds)
    assert ac.cfg.inverse_estimator.obs == layout.inverse_obs_present

    one_step = list(range(layout.inverse_num_obs))
    expected = [i + k * layout.policy_width for k in range(n_history) for i in one_step]
    assert ac.inverse_estimator_obs_inds.tolist() == expected

    expected_actor_obs = (
        layout.policy_width + layout.estimated_obs_dim + layout.n_latents + len(layout.inverse_target_inds)
    )
    assert ac.estimator.estimated_obs_dim == layout.estimated_obs_dim
    assert ac.n_actor_obs == expected_actor_obs
    assert ac.actor[0].in_features == expected_actor_obs
    assert ac.actor[-1].out_features == layout.num_actions
    assert ac.inverse_estimator.encoder[0].in_features == layout.inverse_num_obs * n_history


def test_state_dict_key_order(make_actor_critic):
    ac = make_actor_critic()
    keys = list(ac.state_dict().keys())

    def prefix(key):
        return key.split(".")[0]

    groups = []
    for key in keys:
        if not groups or groups[-1] != prefix(key):
            groups.append(prefix(key))
    assert groups == ["std", "estimator", "actor", "critic", "inverse_estimator"]
    assert keys[0] == "std"

    estimator_keys = [k for k in keys if k.startswith("estimator.")]
    assert any(k.startswith("estimator.encoder.") for k in estimator_keys)
    assert any(k.startswith("estimator.target.") for k in estimator_keys)
    assert "estimator.proto.weight" in estimator_keys

    linear = [f"{i}.{p}" for i in (0, 2, 4, 6) for p in ("weight", "bias")]
    assert [k for k in keys if k.startswith("actor.")] == [f"actor.{s}" for s in linear]
    assert [k for k in keys if k.startswith("critic.")] == [f"critic.{s}" for s in linear]
    assert [k for k in keys if k.startswith("inverse_estimator.")] == [
        f"inverse_estimator.encoder.{i}.{p}" for i in (0, 2, 4) for p in ("weight", "bias")
    ]


def test_parameters_include_inverse_estimator_last(make_actor_critic):
    ac = make_actor_critic()
    params = list(ac.parameters())
    inverse_params = list(ac.inverse_estimator.parameters())
    assert all(a is b for a, b in zip(params[-len(inverse_params) :], inverse_params, strict=True))


def test_inverse_optimizer_discoverable(make_actor_critic):
    ac = make_actor_critic()
    found = {
        name: module.optimizer
        for name, module in ac.named_modules()
        if isinstance(getattr(module, "optimizer", None), torch.optim.Optimizer)
    }
    assert "inverse_estimator" in found
    assert "estimator" in found
    assert found["inverse_estimator"] is not found["estimator"]


def test_checkpoint_roundtrip_strict(make_actor_critic, layout):
    src = make_actor_critic(seed=1)
    dst = make_actor_critic(seed=2)
    x = _history(layout, 3)

    buffer = io.BytesIO()
    torch.save(src.state_dict(), buffer)
    buffer.seek(0)
    dst.load_state_dict(torch.load(buffer, weights_only=True), strict=True)

    torch.testing.assert_close(dst.act_inference(x), src.act_inference(x))


def test_actor_input_order(make_actor_critic, layout):
    n_history = 3
    ac = make_actor_critic(n_history=n_history)
    x = _history(layout, n_history)
    probe = _ProbeActor(layout.num_actions)
    ac.actor = probe

    ac.act_inference(x)
    actor_input = probe.last_input

    with torch.no_grad():
        estimated_obs, latent = ac.estimator(x)
        inverse = ac.inverse_estimator(x[:, ac.inverse_estimator_obs_inds])
    expected = torch.cat((x[:, : layout.policy_width], estimated_obs, latent, inverse), dim=-1)
    assert actor_input.shape == (x.shape[0], ac.n_actor_obs)
    torch.testing.assert_close(actor_input, expected)

    ac.update_distribution(x)
    torch.testing.assert_close(probe.last_input, expected)


def test_act_inference_shapes_and_estimate(make_actor_critic, layout):
    ac = make_actor_critic()
    x = _history(layout, 3)

    action = ac.act_inference(x)
    assert action.shape == (x.shape[0], layout.num_actions)

    action2, estimate = ac.act_inference(x, return_estimate=True)
    torch.testing.assert_close(action2, action)
    assert estimate.shape == (x.shape[0], layout.estimated_obs_dim)
    torch.testing.assert_close(estimate, ac.estimator(x)[0])


def test_update_distribution_and_act(make_actor_critic, layout):
    ac = make_actor_critic()
    x = _history(layout, 3)

    ac.update_distribution(x)
    dist = ac.distribution
    assert dist.mean.shape == (x.shape[0], layout.num_actions)
    torch.testing.assert_close(dist.mean, ac.act_inference(x))
    torch.testing.assert_close(dist.stddev, ac._noise_std().expand_as(dist.mean))
    assert dist.mean.dtype == ac._noise_std().dtype

    sample = ac.act(x)
    assert sample.shape == (x.shape[0], layout.num_actions)
    assert torch.isfinite(sample).all()


def test_clipping(make_actor_critic, layout):
    lim = 0.5
    ac = make_actor_critic(action_lim=lim)
    x = _history(layout, 3)
    last = ac.actor[-1]
    with torch.no_grad():
        last.weight.zero_()
        last.bias.copy_(torch.tensor([10.0, -10.0, 0.2, -0.3]))

    expected = torch.tensor([lim, -lim, 0.2, -0.3]).expand(x.shape[0], -1)
    torch.testing.assert_close(ac.act_inference(x), expected)
    ac.update_distribution(x)
    torch.testing.assert_close(ac.distribution.mean, expected)


def test_no_gradient_reaches_estimators(make_actor_critic, layout):
    ac = make_actor_critic()
    x = _history(layout, 3)
    ac.zero_grad(set_to_none=True)

    ac.update_distribution(x)
    actions = ac.distribution.sample()
    loss = ac.distribution.mean.pow(2).sum() + ac.distribution.log_prob(actions).sum()
    loss = loss + ac.act_inference(x).sum()
    loss.backward()

    for name, p in ac.estimator.named_parameters():
        assert p.grad is None, f"estimator.{name} received a gradient"
    for name, p in ac.inverse_estimator.named_parameters():
        assert p.grad is None, f"inverse_estimator.{name} received a gradient"
    assert ac.actor[0].weight.grad is not None
    assert ac.actor[0].weight.grad.abs().sum() > 0
    assert ac.std.grad is not None


def test_mirrored_history_through_act(make_actor_critic, layout):
    """The symmetry loss evaluates the actor-critic on a second (e.g. mirrored) batch."""
    ac = make_actor_critic()
    x = _history(layout, 3)
    both = torch.cat((x, -x), dim=0)
    actions = ac.act(both)
    assert actions.shape == (2 * x.shape[0], layout.num_actions)

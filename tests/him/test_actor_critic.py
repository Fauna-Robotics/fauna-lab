# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch

HISTORY_WIDTH = 21 * 3


def test_attributes_and_obs_spec(make_actor_critic):
    ac = make_actor_critic()
    assert ac.is_recurrent is False
    assert ac.num_envs == 8
    assert ac.device == "cpu"
    assert ac.n_history == 3
    assert list(ac.obs_spec) == ["policy", "critic", "extra"]
    assert ac.obs_spec["policy"] == {
        "base_ang_vel": (3,),
        "projected_gravity": (3,),
        "joint_pos": (4,),
        "joint_vel": (4,),
        "last_actions": (4,),
        "velocity_commands": (3,),
    }
    assert ac.obs_spec["extra"] == {"extra_term": (2,)}
    assert ac.num_one_step_obs == 21
    assert ac.policy_obs_inds.tolist() == list(range(21))
    assert ac.n_critic_obs == 30
    assert ac.estimated_obs_inds.tolist() == [0, 1, 2, 24, 25, 26, 27, 28]
    assert ac.n_actor_obs == 21 + 8 + 16
    assert ac.distribution is None
    assert not hasattr(ac, "fixed_std")
    assert ac.std.requires_grad
    torch.testing.assert_close(ac.std.detach(), torch.ones(4))


def test_state_dict_keys_and_shapes(make_actor_critic):
    ac = make_actor_critic()
    assert [name for name, _ in ac.named_children()] == ["estimator", "actor", "critic"]
    state = ac.state_dict()
    expected = ["std"]
    expected += [f"estimator.encoder.{i}.{p}" for i in (0, 2, 4) for p in ("weight", "bias")]
    expected += [f"estimator.target.{i}.{p}" for i in (0, 2, 4) for p in ("weight", "bias")]
    expected += ["estimator.proto.weight"]
    expected += [f"actor.{i}.{p}" for i in (0, 2, 4) for p in ("weight", "bias")]
    expected += [f"critic.{i}.{p}" for i in (0, 2, 4) for p in ("weight", "bias")]
    assert list(state.keys()) == expected
    assert tuple(state["estimator.encoder.0.weight"].shape) == (32, HISTORY_WIDTH)
    assert tuple(state["estimator.encoder.4.weight"].shape) == (24, 16)
    assert tuple(state["estimator.target.0.weight"].shape) == (32, 26)
    assert tuple(state["estimator.proto.weight"].shape) == (8, 16)
    assert tuple(state["actor.0.weight"].shape) == (32, 45)
    assert tuple(state["actor.4.weight"].shape) == (4, 32)
    assert tuple(state["critic.0.weight"].shape) == (32, 30)
    assert tuple(state["critic.4.weight"].shape) == (1, 32)
    # Strict round trip.
    other = make_actor_critic(seed=7)
    other.load_state_dict(state, strict=True)
    # Parameter order (used by the PPO optimizer) starts with std then the estimator.
    names = [name for name, _ in ac.named_parameters()]
    assert names[0] == "std"
    assert names[1] == "estimator.encoder.0.weight"


def test_act_distribution_shapes_and_gradients(make_actor_critic):
    ac = make_actor_critic()
    obs = torch.randn(6, HISTORY_WIDTH)
    actions = ac.act(obs)
    assert actions.shape == (6, 4)
    assert ac.action_mean.shape == (6, 4)
    assert ac.action_std.shape == (6, 4)
    assert ac.entropy.shape == (6,)
    log_prob = ac.get_actions_log_prob(actions)
    assert log_prob.shape == (6,)
    (log_prob.sum() + ac.entropy.sum()).backward()
    assert ac.std.grad is not None
    assert ac.actor[0].weight.grad is not None
    assert all(p.grad is None for p in ac.estimator.parameters())
    assert ac.evaluate(torch.randn(6, 30)).shape == (6, 1)


def test_act_inference_matches_manual_and_clips(make_actor_critic):
    ac = make_actor_critic(action_lim=0.05)
    obs = torch.randn(5, HISTORY_WIDTH)
    actions, estimate = ac.act_inference(obs, return_estimate=True)
    assert actions.shape == (5, 4) and estimate.shape == (5, 8)
    assert actions.abs().max() <= 0.05 + 1e-7
    est, latent = ac.estimator(obs)
    manual = ac.actor(torch.cat((obs[:, ac.policy_obs_inds], est, latent), dim=-1)).clamp(-0.05, 0.05)
    torch.testing.assert_close(actions, manual)
    torch.testing.assert_close(ac.act_inference(obs), manual)
    ac.update_distribution(obs)
    torch.testing.assert_close(ac.action_mean, manual)


def test_fixed_noise_std(make_actor_critic):
    ac = make_actor_critic(fixed_noise_std=True, init_noise_std=0.3)
    assert hasattr(ac, "fixed_std")
    assert ac.fixed_std.dim() == 0
    assert ac.fixed_std.item() == pytest.approx(0.3)
    assert not ac.std.requires_grad
    ac.act(torch.randn(4, HISTORY_WIDTH))
    torch.testing.assert_close(ac.action_std, torch.full((4, 4), 0.3))
    assert ac.entropy.shape == (4,)


def test_multi_value_heads(make_actor_critic):
    ac = make_actor_critic(num_value_heads=3)
    assert ac.evaluate(torch.randn(2, 30)).shape == (2, 3)


def test_reset_and_forward(make_actor_critic):
    ac = make_actor_critic()
    assert ac.reset(torch.ones(3)) is None
    with pytest.raises(NotImplementedError):
        ac.forward()

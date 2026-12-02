# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy

import pytest
import torch
from torch import nn

HISTORY_WIDTH = 21 * 3


def _wrapper_cls():
    try:
        from fauna_lab.rl.inference.him import HIMPolicyWrapper
    except Exception as exc:
        pytest.skip(f"policy wrapper not importable: {exc}")
    return HIMPolicyWrapper


def _bare_wrapper(actor_critic, num_envs=2, action_dim=4):
    """Wrapper with only the attributes `inference` and `carry_items` need (bypasses PolicyWrapper.__init__)."""
    cls = _wrapper_cls()
    wrapper = cls.__new__(cls)
    nn.Module.__init__(wrapper)
    wrapper._num_envs = num_envs
    wrapper._action_dim = action_dim
    wrapper._inference_device = torch.device("cpu")
    wrapper._actor = copy.deepcopy(actor_critic.actor)
    wrapper._action_lim = actor_critic.cfg.action_lim
    wrapper._num_one_step_obs = actor_critic.num_one_step_obs
    wrapper._n_history = actor_critic.n_history
    wrapper._estimator = copy.deepcopy(actor_critic.estimator.encoder)
    wrapper._estimated_obs_dim = actor_critic.estimator.estimated_obs_dim
    return wrapper


@pytest.mark.parametrize("action_lim", [5.0, 0.05])
def test_inference_matches_act_inference(make_actor_critic, action_lim):
    ac = make_actor_critic(action_lim=action_lim)
    wrapper = _bare_wrapper(ac)
    obs = torch.randn(7, HISTORY_WIDTH)
    with torch.no_grad():
        actions, estimate = wrapper.inference(obs)
    expected_actions, expected_estimate = ac.act_inference(obs, return_estimate=True)
    torch.testing.assert_close(actions, expected_actions)
    torch.testing.assert_close(estimate, expected_estimate)
    assert actions.shape == (7, 4) and estimate.shape == (7, 8)


def test_carry_items(make_actor_critic):
    ac = make_actor_critic()
    wrapper = _bare_wrapper(ac, num_envs=3, action_dim=4)
    items = wrapper.carry_items
    assert list(items.keys()) == ["obs_hist", "last_actions"]
    assert items["obs_hist"] == (3, HISTORY_WIDTH)
    assert items["last_actions"] == (3, 4)


def test_inference_is_traceable(make_actor_critic):
    ac = make_actor_critic()
    wrapper = _bare_wrapper(ac)

    class InferenceOnly(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            return self.inner.inference(x)

    module = InferenceOnly(wrapper)
    example = torch.randn(1, HISTORY_WIDTH)
    traced = torch.jit.trace(module, example, check_trace=False)
    obs = torch.randn(1, HISTORY_WIDTH)
    with torch.no_grad():
        traced_actions, traced_estimate = traced(obs)
        actions, estimate = module(obs)
    torch.testing.assert_close(traced_actions, actions)
    torch.testing.assert_close(traced_estimate, estimate)

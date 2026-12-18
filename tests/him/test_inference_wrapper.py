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


def _wrapper_with_bus_masks(actor_critic):
    """Full wrapper with four joints on two CAN buses, and a separate current-estimate grouping."""
    joint_names = [f"joint_{i}" for i in range(4)]
    gains = torch.zeros(2, 4)
    joint_params = {
        "joint_names": joint_names,
        "articulation_joint_names": joint_names,
        "default_stiffness": gains,
        "default_damping": gains,
        "action_bias_stiffness": gains,
        "can_bus_config": {"CAN1": (["joint_0", "joint_1"], 10.0), "CAN2": (["joint_2", "joint_3"], 20.0)},
        "current_estimate_bus_config": {"left": (["joint_0", "joint_2"], 0.0), "right": (["joint_1", "joint_3"], 0.0)},
    }
    envelope = torch.ones(4)
    motor_params = {"saturation_effort": envelope, "velocity_limit": envelope, "effort_limit": envelope}
    return _wrapper_cls()(actor_critic, ["obs"], ["joint_pos"], 4, joint_params, motor_params, {}, num_envs=2)


def test_bus_masks_follow_the_module_to_another_device(make_actor_critic):
    wrapper = _wrapper_with_bus_masks(make_actor_critic())
    wrapper.to("meta")

    assert [mask.device.type for mask in wrapper._can_bus_masks] == ["meta", "meta"]
    assert [mask.device.type for mask in wrapper._current_estimate_masks] == ["meta", "meta"]
    assert wrapper._can_bus_masks[1] is wrapper._can_bus_mask_1
    assert wrapper._current_estimate_masks[0] is wrapper._current_estimate_mask_0
    per_bus = wrapper._compute_per_bus_current(torch.zeros(2, 4, device="meta"), wrapper._can_bus_masks)
    assert per_bus.device.type == "meta" and per_bus.shape == (2, 2)


def test_bus_masks_follow_a_buffer_swap(make_actor_critic):
    wrapper = _wrapper_with_bus_masks(make_actor_critic())
    wrapper.load_state_dict({name: value.clone() for name, value in wrapper.state_dict().items()}, assign=True)
    assert wrapper._can_bus_masks[1] is wrapper._can_bus_mask_1
    assert wrapper._current_estimate_masks[0] is wrapper._current_estimate_mask_0

    wrapper._can_bus_mask_0 = torch.ones(4)
    assert wrapper._can_bus_masks[0] is wrapper._can_bus_mask_0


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

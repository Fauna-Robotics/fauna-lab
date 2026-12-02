# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy

import torch
from torch import nn

from fauna_lab.rl.inference import him as him_inference
from fauna_lab.rl.inference.fim import FIMPolicyWrapper


def _bare_wrapper(ac):
    """Wrapper with only the attributes `inference` needs, bypassing `HIMPolicyWrapper.__init__`."""
    wrapper = FIMPolicyWrapper.__new__(FIMPolicyWrapper)
    nn.Module.__init__(wrapper)
    wrapper._inference_device = torch.device("cpu")
    wrapper._actor = copy.deepcopy(ac.actor)
    wrapper._estimator = copy.deepcopy(ac.estimator.encoder)
    wrapper._estimated_obs_dim = ac.estimator.estimated_obs_dim
    wrapper._num_one_step_obs = ac.num_one_step_obs
    wrapper._n_history = ac.n_history
    wrapper._action_lim = ac.cfg.action_lim
    wrapper._inverse_estimator = copy.deepcopy(ac.inverse_estimator.encoder)
    wrapper.register_buffer("_inverse_estimator_obs_inds", ac.inverse_estimator.obs_inds.clone())
    return wrapper


class _InferenceModule(nn.Module):
    def __init__(self, wrapper):
        super().__init__()
        self.wrapper = wrapper

    def forward(self, x):
        return self.wrapper.inference(x)


def _history(layout, n_history, batch=16, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(batch, layout.policy_width * n_history, generator=gen)


def test_inference_matches_act_inference(make_actor_critic, layout):
    ac = make_actor_critic(n_history=3)
    wrapper = _bare_wrapper(ac)
    x = _history(layout, 3)

    with torch.no_grad():
        action, estimate = wrapper.inference(x)
        ref_action, ref_estimate = ac.act_inference(x, return_estimate=True)

    torch.testing.assert_close(action, ref_action)
    torch.testing.assert_close(estimate, ref_estimate)


def test_inference_matches_act_inference_when_clipping(make_actor_critic, layout):
    ac = make_actor_critic(n_history=3, action_lim=0.05)
    wrapper = _bare_wrapper(ac)
    x = 10.0 * _history(layout, 3)

    with torch.no_grad():
        action, _ = wrapper.inference(x)
        ref_action = ac.act_inference(x)
    assert action.abs().max() <= 0.05 + 1e-7
    torch.testing.assert_close(action, ref_action)


def test_inference_is_traceable(make_actor_critic, layout):
    ac = make_actor_critic(n_history=3)
    wrapper = _bare_wrapper(ac)
    module = _InferenceModule(wrapper)
    x = _history(layout, 3, seed=1)

    with torch.no_grad():
        traced = torch.jit.trace(module, (x,))
        x2 = _history(layout, 3, seed=2)
        traced_action, traced_estimate = traced(x2)
        action, estimate = wrapper.inference(x2)

    torch.testing.assert_close(traced_action, action)
    torch.testing.assert_close(traced_estimate, estimate)


def test_init_forwards_arguments_and_copies_inverse_model(monkeypatch, make_actor_critic):
    calls = []

    def fake_init(self, *args, **kwargs):
        nn.Module.__init__(self)
        calls.append((args, kwargs))
        self._inference_device = torch.device("cpu")

    monkeypatch.setattr(him_inference.HIMPolicyWrapper, "__init__", fake_init)
    ac = make_actor_critic(n_history=3)
    joint_params, motor_params, norm_params = {"j": 1}, {"m": 2}, {"n": 3}

    wrapper = FIMPolicyWrapper(ac, ["obs"], ["act"], 4, joint_params, motor_params, norm_params, 2, "extra", flag=True)

    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args[0] is ac
    assert args[1:] == (["obs"], ["act"], 4, joint_params, motor_params, norm_params, 2, "extra")
    assert kwargs == {"flag": True}

    assert wrapper._inverse_estimator is not ac.inverse_estimator.encoder
    ref_state = ac.inverse_estimator.encoder.state_dict()
    copy_state = wrapper._inverse_estimator.state_dict()
    assert list(copy_state) == list(ref_state)
    for key, value in ref_state.items():
        assert torch.equal(copy_state[key], value)
        assert copy_state[key].data_ptr() != value.data_ptr()

    buffers = dict(wrapper.named_buffers())
    assert "_inverse_estimator_obs_inds" in buffers
    assert buffers["_inverse_estimator_obs_inds"] is wrapper._inverse_estimator_obs_inds
    assert torch.equal(wrapper._inverse_estimator_obs_inds, ac.inverse_estimator.obs_inds)
    assert wrapper._inverse_estimator_obs_inds is not ac.inverse_estimator.obs_inds

    wrapper.to(torch.float64)
    assert wrapper._inverse_estimator_obs_inds.dtype == torch.long


def test_carry_items_inherited():
    assert "carry_items" not in vars(FIMPolicyWrapper)

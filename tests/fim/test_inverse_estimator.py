# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import io

import pytest
import torch
from torch.nn import functional as F

from fauna_lab.rl.fim.inverse_estimator import InverseEstimator


def _batch(layout, n_history, batch=32, seed=0):
    gen = torch.Generator().manual_seed(seed)
    obs_history = torch.randn(batch, layout.policy_width * n_history, generator=gen)
    critic_obs = torch.randn(batch, layout.critic_width, generator=gen)
    return obs_history, critic_obs


def test_attributes_and_shapes(make_inverse_cfg, obs_spec, layout):
    est = InverseEstimator(make_inverse_cfg(), obs_spec, n_history=2)

    assert est.cfg.obs == layout.inverse_obs_present
    assert est.cfg.estimated_actions == layout.inverse_targets_present
    assert est.obs_spec is obs_spec

    assert est.num_obs == layout.inverse_num_obs
    one_step = list(range(layout.inverse_num_obs))
    assert est.obs_inds.tolist() == one_step + [i + layout.policy_width for i in one_step]
    assert est.obs_inds.dtype == torch.long
    assert est.obs_inds.device.type == "cpu"

    assert est.estimated_actions_inds.tolist() == layout.inverse_target_inds
    assert est.estimated_actions_inds.device.type == "cpu"
    assert est.estimated_actions_dim == len(layout.inverse_target_inds)

    assert est.encoder[0].in_features == layout.inverse_num_obs * 2
    assert est.encoder[0].out_features == 16
    assert est.encoder[-1].out_features == est.estimated_actions_dim
    assert est.learning_rate == pytest.approx(1e-3)


def test_index_order_follows_names(make_inverse_cfg, obs_spec, layout):
    cfg = make_inverse_cfg(
        obs=["joint_vel", "not_a_term", "base_ang_vel"],
        estimated_actions=["joint_torques", "velocity_commands"],
    )
    est = InverseEstimator(cfg, obs_spec, n_history=3)

    assert cfg.obs == ["joint_vel", "base_ang_vel"]
    one_step = [10, 11, 12, 13, 0, 1, 2]
    expected = [i + k * layout.policy_width for k in range(3) for i in one_step]
    assert est.obs_inds.tolist() == expected
    assert est.num_obs == 7
    assert est.estimated_actions_inds.tolist() == [24, 25, 26, 27, 21, 22, 23]
    assert est.encoder[0].in_features == 21


def test_state_dict_keys(make_inverse_cfg, obs_spec):
    est = InverseEstimator(make_inverse_cfg(), obs_spec, n_history=2)
    assert list(est.state_dict().keys()) == [
        "encoder.0.weight",
        "encoder.0.bias",
        "encoder.2.weight",
        "encoder.2.bias",
        "encoder.4.weight",
        "encoder.4.bias",
    ]
    assert [n for n, _ in est.named_parameters()] == list(est.state_dict().keys())


def test_forward_takes_selected_columns(make_inverse_cfg, obs_spec, layout):
    est = InverseEstimator(make_inverse_cfg(), obs_spec, n_history=2)
    obs_history, _ = _batch(layout, 2)
    selected = obs_history[:, est.obs_inds]

    out = est(selected)
    assert out.shape == (obs_history.shape[0], est.estimated_actions_dim)
    torch.testing.assert_close(out, est.encoder(selected))

    with pytest.raises(RuntimeError):
        est(obs_history)


def test_forward_does_not_propagate_into_input(make_inverse_cfg, obs_spec, layout):
    est = InverseEstimator(make_inverse_cfg(), obs_spec, n_history=2)
    obs_history, _ = _batch(layout, 2)
    selected = obs_history[:, est.obs_inds].clone().requires_grad_(True)
    est(selected).sum().backward()
    assert selected.grad is None
    assert est.encoder[0].weight.grad is not None


def test_update_selects_columns_and_targets(make_inverse_cfg, obs_spec, layout):
    est = InverseEstimator(make_inverse_cfg(), obs_spec, n_history=2)
    obs_history, critic_obs = _batch(layout, 2)

    with torch.no_grad():
        expected = F.mse_loss(est(obs_history[:, est.obs_inds]), critic_obs[:, est.estimated_actions_inds])
    before = [p.detach().clone() for p in est.parameters()]

    out = est.update(obs_history, critic_obs)

    assert list(out.keys()) == ["inverse_estimation_loss"]
    loss = out["inverse_estimation_loss"]
    assert isinstance(loss, torch.Tensor)
    assert loss.dim() == 0
    assert not loss.requires_grad
    torch.testing.assert_close(loss, expected)
    assert any(not torch.equal(b, p) for b, p in zip(before, est.parameters(), strict=True))


def test_update_target_is_time_t_critic_obs(make_inverse_cfg, obs_spec, layout):
    """A perfect estimator for the given critic obs has zero loss: the target is taken from the argument as-is."""
    est = InverseEstimator(make_inverse_cfg(), obs_spec, n_history=2)
    obs_history, critic_obs = _batch(layout, 2)
    with torch.no_grad():
        critic_obs[:, est.estimated_actions_inds] = est(obs_history[:, est.obs_inds])
    loss = est.update(obs_history, critic_obs)["inverse_estimation_loss"]
    assert float(loss) == pytest.approx(0.0, abs=1e-10)


def test_update_reduces_loss_on_toy_problem(make_inverse_cfg, obs_spec, layout):
    torch.manual_seed(0)
    est = InverseEstimator(make_inverse_cfg(learning_rate=3e-3, mlp_hidden_dims=(64, 32)), obs_spec, n_history=2)
    obs_history, critic_obs = _batch(layout, 2, batch=256, seed=1)
    weights = torch.randn(est.num_obs * 2, est.estimated_actions_dim, generator=torch.Generator().manual_seed(2))
    critic_obs[:, est.estimated_actions_inds] = obs_history[:, est.obs_inds] @ (0.3 * weights)

    first = float(est.update(obs_history, critic_obs)["inverse_estimation_loss"])
    for _ in range(400):
        last = est.update(obs_history, critic_obs)["inverse_estimation_loss"]
    assert torch.isfinite(last)
    assert float(last) < 0.3 * first


def test_lr_override_updates_all_param_groups(make_inverse_cfg, obs_spec, layout):
    est = InverseEstimator(make_inverse_cfg(), obs_spec, n_history=2)
    est.optimizer.add_param_group({"params": [torch.nn.Parameter(torch.zeros(1))], "lr": 0.5})
    obs_history, critic_obs = _batch(layout, 2)

    est.update(obs_history, critic_obs, lr=0.0123)

    assert est.learning_rate == pytest.approx(0.0123)
    assert len(est.optimizer.param_groups) == 2
    for group in est.optimizer.param_groups:
        assert group["lr"] == pytest.approx(0.0123)


def test_lr_none_leaves_float_param_groups_untouched(make_inverse_cfg, obs_spec, layout):
    est = InverseEstimator(make_inverse_cfg(), obs_spec, n_history=2)
    for group in est.optimizer.param_groups:
        group["lr"] = 0.0042
    obs_history, critic_obs = _batch(layout, 2)

    est.update(obs_history, critic_obs)

    assert est.learning_rate == pytest.approx(1e-3)
    for group in est.optimizer.param_groups:
        assert group["lr"] == 0.0042


def test_lr_none_leaves_tensor_lr_untouched(make_inverse_cfg, obs_spec, layout):
    est = InverseEstimator(make_inverse_cfg(), obs_spec, n_history=2)
    lr_tensor = torch.tensor(0.005)
    for group in est.optimizer.param_groups:
        group["lr"] = lr_tensor
    steps = []
    # The optimizer step itself is not under test here; only the param-group bookkeeping is.
    est.optimizer.step = lambda *args, **kwargs: steps.append(1)
    obs_history, critic_obs = _batch(layout, 2)

    est.update(obs_history, critic_obs)

    assert steps == [1]
    assert est.learning_rate == pytest.approx(1e-3)
    for group in est.optimizer.param_groups:
        assert group["lr"] is lr_tensor
        assert float(group["lr"]) == pytest.approx(0.005)


def test_optimizer_is_plain_adam(make_inverse_cfg, obs_spec, layout):
    est_a = InverseEstimator(make_inverse_cfg(), obs_spec, n_history=2)
    est_b = InverseEstimator(make_inverse_cfg(), obs_spec, n_history=2)

    for est in (est_a, est_b):
        assert type(est.optimizer) is torch.optim.Adam
        assert est.optimizer.param_groups[0]["fused"] is None
        assert est.optimizer.param_groups[0]["lr"] == pytest.approx(1e-3)
        opt_params = [p for g in est.optimizer.param_groups for p in g["params"]]
        assert len(opt_params) == len(list(est.parameters()))
        assert all(a is b for a, b in zip(opt_params, est.parameters(), strict=True))

    obs_history, critic_obs = _batch(layout, 2)
    est_a.update(obs_history, critic_obs)
    buffer = io.BytesIO()
    torch.save(est_a.optimizer.state_dict(), buffer)
    buffer.seek(0)
    est_b.optimizer.load_state_dict(torch.load(buffer, weights_only=False))

    assert est_b.optimizer.param_groups[0]["fused"] is None
    est_b.update(obs_history, critic_obs)
    assert est_b.optimizer.param_groups[0]["fused"] is None


def test_obs_inds_is_plain_cpu_attribute(make_inverse_cfg, obs_spec):
    est = InverseEstimator(make_inverse_cfg(), obs_spec, n_history=2)
    persistent = set(est.state_dict().keys())
    assert all(k.startswith("encoder.") for k in persistent)
    assert "obs_inds" not in dict(est.named_buffers())
    est.to(torch.float64)
    assert est.obs_inds.device.type == "cpu"
    assert est.obs_inds.dtype == torch.long


def test_update_float64(make_inverse_cfg, obs_spec, layout):
    est = InverseEstimator(make_inverse_cfg(), obs_spec, n_history=2).to(torch.float64)
    obs_history, critic_obs = _batch(layout, 2)
    loss = est.update(obs_history.double(), critic_obs.double())["inverse_estimation_loss"]
    assert loss.dtype == torch.float64


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_update_after_to_cuda(make_inverse_cfg, obs_spec, layout):
    est = InverseEstimator(make_inverse_cfg(), obs_spec, n_history=2).to("cuda")
    assert est.obs_inds.device.type == "cpu"
    assert est.estimated_actions_inds.device.type == "cpu"
    obs_history, critic_obs = _batch(layout, 2)
    obs_history, critic_obs = obs_history.cuda(), critic_obs.cuda()

    out = est.update(obs_history, critic_obs, lr=2e-3)
    assert out["inverse_estimation_loss"].device.type == "cuda"
    out = est.update(obs_history, critic_obs)
    assert out["inverse_estimation_loss"].device.type == "cuda"
    assert torch.isfinite(out["inverse_estimation_loss"]).item()
    assert est.optimizer.param_groups[0]["lr"] == pytest.approx(2e-3)

    with torch.no_grad():
        pred = est(obs_history[:, est.obs_inds])
    assert pred.device.type == "cuda"

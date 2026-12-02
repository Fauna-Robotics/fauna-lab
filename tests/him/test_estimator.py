# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch

from fauna_lab.rl.him.him_estimator import sinkhorn_knopp

HISTORY_WIDTH = 21 * 3
CRITIC_WIDTH = 30


def _toy_batch(batch_size: int = 256, seed: int = 1):
    generator = torch.Generator().manual_seed(seed)
    obs = torch.randn(batch_size, HISTORY_WIDTH, generator=generator)
    mixing = torch.randn(HISTORY_WIDTH, CRITIC_WIDTH, generator=generator) / HISTORY_WIDTH**0.5
    next_critic = torch.tanh(obs @ mixing)
    return obs, next_critic


def test_attributes_and_pruning(make_estimator):
    est = make_estimator()
    assert est.cfg.obs == [
        "velocity_commands",
        "base_ang_vel",
        "projected_gravity",
        "joint_pos",
        "joint_vel",
        "last_actions",
    ]
    assert est.cfg.estimated_obs == ["base_lin_vel", "left_foot_height_scan"]
    assert "right_foot_height_scan" not in est.cfg.target_obs
    assert est.num_obs == 21
    assert est.estimated_obs_dim == 8
    assert est.estimated_obs_inds.tolist() == [0, 1, 2, 24, 25, 26, 27, 28]
    assert est.target_inds.tolist() == list(range(3, 21)) + [0, 1, 2] + list(range(24, 29))
    assert est.encoder[0].in_features == HISTORY_WIDTH
    assert est.encoder[-1].out_features == 8 + 16
    assert est.target[0].in_features == 26
    assert est.target[-1].out_features == 16
    assert tuple(est.proto.weight.shape) == (8, 16)
    assert est.learning_rate == 1e-3
    assert hasattr(est.optimizer, "param_groups")


def test_state_dict_and_module_order(make_estimator):
    est = make_estimator()
    assert [name for name, _ in est.named_children()] == ["encoder", "target", "proto"]
    keys = list(est.state_dict().keys())
    assert keys == [
        "encoder.0.weight",
        "encoder.0.bias",
        "encoder.2.weight",
        "encoder.2.bias",
        "encoder.4.weight",
        "encoder.4.bias",
        "target.0.weight",
        "target.0.bias",
        "target.2.weight",
        "target.2.bias",
        "target.4.weight",
        "target.4.bias",
        "proto.weight",
    ]


def test_forward_detached_encode_attached(make_estimator):
    est = make_estimator()
    obs = torch.randn(5, HISTORY_WIDTH, requires_grad=True)
    estimate, latent = est(obs)
    assert estimate.shape == (5, 8)
    assert latent.shape == (5, 16)
    assert not estimate.requires_grad and not latent.requires_grad
    torch.testing.assert_close(latent.norm(dim=-1), torch.ones(5))

    estimate2, latent2 = est.get_latent(obs)
    torch.testing.assert_close(estimate2, estimate)
    torch.testing.assert_close(latent2, latent)

    estimate3, latent3 = est.encode(obs)
    assert estimate3.requires_grad and latent3.requires_grad
    torch.testing.assert_close(estimate3.detach(), estimate)
    torch.testing.assert_close(latent3.detach(), latent)
    (estimate3.sum() + latent3.sum()).backward()
    assert est.encoder[0].weight.grad is not None
    assert est.target[0].weight.grad is None

    raw = est.encoder(obs.detach())
    torch.testing.assert_close(raw[:, :8], estimate)
    torch.testing.assert_close(torch.nn.functional.normalize(raw[:, 8:], dim=-1), latent)


def test_sinkhorn_marginals():
    scores = (
        torch.nn.functional.normalize(torch.randn(64, 8), dim=-1)
        @ torch.nn.functional.normalize(torch.randn(8, 8), dim=-1).t()
    )
    q = sinkhorn_knopp(scores, iterations=50)
    assert q.shape == (64, 8)
    torch.testing.assert_close(q.sum(dim=1), torch.ones(64), atol=1e-4, rtol=0)
    torch.testing.assert_close(q.sum(dim=0), torch.full((8,), 64 / 8), atol=0.05, rtol=0)


def test_update_returns_detached_scalars_and_sets_lr(make_estimator):
    est = make_estimator()
    obs, next_critic = _toy_batch(32)
    losses = est.update(obs, next_critic, lr=5e-4)
    assert set(losses) == {"estimation_loss", "swap_loss"}
    for value in losses.values():
        assert value.dim() == 0
        assert not value.requires_grad
        assert torch.isfinite(value)
    assert est.learning_rate == 5e-4
    assert all(group["lr"] == 5e-4 for group in est.optimizer.param_groups)


def test_update_reduces_losses_on_toy_problem(make_estimator):
    est = make_estimator(temperature=0.2)
    obs, next_critic = _toy_batch(256)
    history = [est.update(obs, next_critic) for _ in range(300)]
    est_losses = torch.stack([h["estimation_loss"] for h in history])
    swap_losses = torch.stack([h["swap_loss"] for h in history])
    assert torch.isfinite(est_losses).all() and torch.isfinite(swap_losses).all()
    assert est_losses[-10:].mean() < 0.5 * est_losses[0]
    assert swap_losses[-10:].mean() < swap_losses[0]


def test_dones_masking_ignores_masked_rows(make_estimator):
    obs, next_critic = _toy_batch(48)
    dones = torch.zeros(48, 1, dtype=torch.uint8)
    dones[::3] = 1
    keep = dones.squeeze(-1) == 0

    garbage_obs = obs.clone()
    garbage_next = next_critic.clone()
    garbage_obs[~keep] = 100.0 * torch.randn_like(garbage_obs[~keep])
    garbage_next[~keep] = 100.0 * torch.randn_like(garbage_next[~keep])

    est_a = make_estimator(seed=3)
    est_b = make_estimator(seed=3)
    est_c = make_estimator(seed=3)
    for _ in range(3):
        losses_a = est_a.update(obs, next_critic, dones=dones)
        losses_b = est_b.update(garbage_obs, garbage_next, dones=dones.squeeze(-1).bool())
        losses_c = est_c.update(obs[keep], next_critic[keep])
        for key in losses_a:
            torch.testing.assert_close(losses_a[key], losses_b[key])
            torch.testing.assert_close(losses_a[key], losses_c[key])
    for p_a, p_b, p_c in zip(est_a.parameters(), est_b.parameters(), est_c.parameters(), strict=True):
        torch.testing.assert_close(p_a, p_b)
        torch.testing.assert_close(p_a, p_c)


def test_all_masked_batch_returns_zeros_without_step(make_estimator):
    est = make_estimator()
    obs, next_critic = _toy_batch(16)
    before = {k: v.clone() for k, v in est.state_dict().items()}
    losses = est.update(obs, next_critic, dones=torch.ones(16, 1, dtype=torch.uint8))
    assert set(losses) == {"estimation_loss", "swap_loss"}
    for value in losses.values():
        assert value.dim() == 0
        assert value.item() == 0.0
        assert value.device == est.proto.weight.device
    assert len(est.optimizer.state) == 0
    for key, value in est.state_dict().items():
        assert torch.equal(value, before[key])

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest


def _cfg_module():
    try:
        from fauna_lab.rl.him import him_network_cfg
    except Exception as exc:
        pytest.skip(f"isaaclab configclass not importable: {exc}")
    return him_network_cfg


def test_defaults():
    module = _cfg_module()
    from fauna_lab.rl.him.him_actor_critic import HIMActorCritic

    cfg = module.HIMActorCriticCfg()
    assert cfg.class_name == "HIMActorCritic"
    assert cfg.class_fn is HIMActorCritic
    assert tuple(cfg.actor.mlp_hidden_dims) == (512, 256, 128)
    assert tuple(cfg.critic.mlp_hidden_dims) == (512, 256, 128)
    assert cfg.actor.activation_fn == "elu" and cfg.critic.activation_fn == "elu"
    assert cfg.action_lim == 5.0 and cfg.cmd_lim == 5.0
    assert cfg.init_noise_std == 1.0 and cfg.fixed_noise_std is False
    assert cfg.num_value_heads == 1 and cfg.device == "cpu"
    est = cfg.estimator
    assert tuple(est.mlp_hidden_dims) == (128, 64)
    assert est.activation_fn == "elu"
    assert est.max_grad_norm == 10.0 and est.beta == 0.0 and est.learning_rate == 1e-3
    assert est.num_prototype == 32 and est.n_latents == 16 and est.temperature == 3.0
    assert est.obs == [
        "velocity_commands",
        "base_ang_vel",
        "projected_gravity",
        "joint_pos",
        "joint_vel",
        "last_actions",
    ]
    assert est.target_obs == [
        "base_ang_vel",
        "projected_gravity",
        "joint_pos",
        "joint_vel",
        "last_actions",
        "base_lin_vel",
        "left_foot_height_scan",
        "right_foot_height_scan",
    ]
    assert est.estimated_obs == ["base_lin_vel", "left_foot_height_scan", "right_foot_height_scan"]


def test_instances_have_independent_lists():
    module = _cfg_module()
    a = module.HIMActorCriticCfg()
    b = module.HIMActorCriticCfg()
    a.estimator.obs[:] = ["joint_pos"]
    a.estimator.estimated_obs.clear()
    assert len(b.estimator.obs) == 6
    assert len(b.estimator.estimated_obs) == 3
    assert len(module.HIMActorCriticCfg().estimator.obs) == 6


def test_actor_critic_from_default_cfg(term_dicts):
    module = _cfg_module()
    from fauna_lab.rl.him.him_actor_critic import HIMActorCritic

    cfg = module.HIMActorCriticCfg()
    dims, names = term_dicts()
    ac = HIMActorCritic(cfg, dims, names, 6, 4, num_envs=2, device="cpu")
    assert ac.estimator.estimated_obs_dim == 8
    assert ac.n_actor_obs == 21 + 8 + 16
    state = ac.state_dict()
    assert tuple(state["estimator.encoder.0.weight"].shape) == (128, 21 * 6)
    assert tuple(state["estimator.encoder.4.weight"].shape) == (8 + 16, 64)
    assert tuple(state["estimator.proto.weight"].shape) == (32, 16)
    assert tuple(state["actor.0.weight"].shape) == (512, 45)
    assert "friction" not in cfg.estimator.target_obs
    assert cfg.estimator.estimated_obs == ["base_lin_vel", "left_foot_height_scan"]


def test_subclass_cfg():
    module = _cfg_module()
    from isaaclab.utils import configclass

    @configclass
    class SubCfg(module.HIMActorCriticCfg):
        class_name: str = "SubActorCritic"
        extra: int = 3

    cfg = SubCfg()
    assert cfg.class_name == "SubActorCritic"
    assert cfg.extra == 3
    assert len(cfg.estimator.obs) == 6

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest

pytest.importorskip("isaaclab")

from fauna_lab.rl.fim.fim_actor_critic import FIMActorCritic  # noqa: E402
from fauna_lab.rl.fim.fim_network_cfg import FIMActorCriticCfg, InverseEstimatorCfg  # noqa: E402
from fauna_lab.rl.him.him_network_cfg import HIMActorCriticCfg  # noqa: E402

DEFAULT_OBS = [
    "base_ang_vel",
    "projected_gravity",
    "joint_pos",
    "joint_vel",
    "last_actions",
]
DEFAULT_TARGETS = ["velocity_commands"]


def test_defaults():
    cfg = FIMActorCriticCfg()
    assert isinstance(cfg, HIMActorCriticCfg)
    assert cfg.class_name == "FIMActorCritic"
    assert cfg.class_fn is FIMActorCritic

    inv = cfg.inverse_estimator
    assert isinstance(inv, InverseEstimatorCfg)
    assert list(inv.obs) == DEFAULT_OBS
    assert list(inv.estimated_actions) == DEFAULT_TARGETS
    assert tuple(inv.mlp_hidden_dims) == (128, 64)
    assert inv.activation_fn == "elu"
    assert inv.max_grad_norm == 10.0
    assert inv.learning_rate == 1e-3
    assert inv.device == "cpu"


def test_instances_do_not_share_lists():
    a = FIMActorCriticCfg()
    b = FIMActorCriticCfg()
    assert a.inverse_estimator is not b.inverse_estimator
    assert a.inverse_estimator.obs is not b.inverse_estimator.obs
    assert a.inverse_estimator.estimated_actions is not b.inverse_estimator.estimated_actions

    a.inverse_estimator.obs[:] = [n for n in a.inverse_estimator.obs if n != "last_actions"]
    a.inverse_estimator.estimated_actions.clear()
    assert list(b.inverse_estimator.obs) == DEFAULT_OBS
    assert list(b.inverse_estimator.estimated_actions) == DEFAULT_TARGETS
    assert list(FIMActorCriticCfg().inverse_estimator.obs) == DEFAULT_OBS


def test_fields_are_assignable():
    cfg = FIMActorCriticCfg()
    cfg.inverse_estimator.mlp_hidden_dims = (32, 16)
    cfg.inverse_estimator.estimated_actions = ["joint_pos"]
    cfg.action_lim = 15.0
    assert cfg.inverse_estimator.mlp_hidden_dims == (32, 16)
    assert cfg.inverse_estimator.estimated_actions == ["joint_pos"]
    assert FIMActorCriticCfg().inverse_estimator.estimated_actions == DEFAULT_TARGETS

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared synthetic observation layout and plain-dataclass configs (no isaaclab needed)."""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest
import torch

POLICY_TERMS = [
    ("base_ang_vel", 3),
    ("projected_gravity", 3),
    ("joint_pos", 4),
    ("joint_vel", 4),
    ("last_actions", 4),
    ("velocity_commands", 3),
]
# Width 30: base_lin_vel at columns 0-2, left_foot_height_scan at 24-28, friction at 29.
CRITIC_TERMS = [
    ("base_lin_vel", 3),
    ("base_ang_vel", 3),
    ("projected_gravity", 3),
    ("joint_pos", 4),
    ("joint_vel", 4),
    ("last_actions", 4),
    ("velocity_commands", 3),
    ("left_foot_height_scan", 5),
    ("friction", 1),
]
EXTRA_TERMS = [("extra_term", 2)]


def _term_dicts():
    groups = {"policy": POLICY_TERMS, "critic": CRITIC_TERMS, "extra": EXTRA_TERMS}
    dims = {group: [(width,) for _, width in terms] for group, terms in groups.items()}
    names = {group: [name for name, _ in terms] for group, terms in groups.items()}
    return dims, names


@dataclass
class EstimatorTestCfg:
    obs: list = field(
        default_factory=lambda: [
            "root_pos_w",
            "velocity_commands",
            "base_ang_vel",
            "projected_gravity",
            "joint_pos",
            "joint_vel",
            "last_actions",
            "height_scan",
        ]
    )
    target_obs: list = field(
        default_factory=lambda: [
            "base_ang_vel",
            "projected_gravity",
            "joint_pos",
            "joint_vel",
            "last_actions",
            "base_lin_vel",
            "left_foot_height_scan",
            "right_foot_height_scan",
        ]
    )
    estimated_obs: list = field(
        default_factory=lambda: ["base_lin_vel", "left_foot_height_scan", "right_foot_height_scan"]
    )
    n_latents: int = 16
    num_prototype: int = 8
    mlp_hidden_dims: tuple = (32, 16)
    activation_fn: str = "elu"
    max_grad_norm: float = 10.0
    beta: float = 0.0
    learning_rate: float = 1e-3
    temperature: float = 3.0
    device: str = "cpu"


@dataclass
class MlpTestCfg:
    mlp_hidden_dims: tuple = (32, 32)
    activation_fn: str = "elu"


@dataclass
class ActorCriticTestCfg:
    estimator: EstimatorTestCfg = field(default_factory=EstimatorTestCfg)
    actor: MlpTestCfg = field(default_factory=MlpTestCfg)
    critic: MlpTestCfg = field(default_factory=MlpTestCfg)
    action_lim: float = 5.0
    cmd_lim: float = 5.0
    init_noise_std: float = 1.0
    fixed_noise_std: bool = False
    num_value_heads: int = 1
    device: str = "cpu"


@pytest.fixture
def term_dicts():
    return _term_dicts


@pytest.fixture
def make_cfg():
    def make(estimator_overrides: dict | None = None, **overrides):
        cfg = ActorCriticTestCfg(**overrides)
        for key, value in (estimator_overrides or {}).items():
            setattr(cfg.estimator, key, value)
        return cfg

    return make


@pytest.fixture
def make_actor_critic(make_cfg):
    from fauna_lab.rl.him.him_actor_critic import HIMActorCritic

    def make(n_history: int = 3, num_actions: int = 4, seed: int = 0, cfg=None, **cfg_overrides):
        torch.manual_seed(seed)
        if cfg is None:
            cfg = make_cfg(**cfg_overrides)
        dims, names = _term_dicts()
        return HIMActorCritic(cfg, dims, names, n_history, num_actions, num_envs=8, device="cpu")

    return make


@pytest.fixture
def make_estimator(make_cfg):
    from fauna_lab.rl.him.him_actor_critic import build_obs_spec
    from fauna_lab.rl.him.him_estimator import HIMEstimator

    def make(n_history: int = 3, seed: int = 0, **estimator_overrides):
        torch.manual_seed(seed)
        cfg = make_cfg(estimator_overrides=estimator_overrides)
        dims, names = _term_dicts()
        return HIMEstimator(cfg.estimator, build_obs_spec(dims, names), n_history)

    return make

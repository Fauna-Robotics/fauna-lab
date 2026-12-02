# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Self-contained fixtures for the FIM package tests (pure PyTorch, CPU)."""

from __future__ import annotations

from dataclasses import MISSING, dataclass, field
from types import SimpleNamespace

import pytest
import torch

POLICY_TERMS = {
    "base_ang_vel": (3,),
    "projected_gravity": (3,),
    "joint_pos": (4,),
    "joint_vel": (4,),
    "last_actions": (4,),
    "velocity_commands": (3,),
}
CRITIC_TERMS = {
    "base_lin_vel": (3,),
    "base_ang_vel": (3,),
    "projected_gravity": (3,),
    "joint_pos": (4,),
    "joint_vel": (4,),
    "last_actions": (4,),
    "velocity_commands": (3,),
    "joint_torques": (4,),
    "feet_height": (2,),
}
NUM_ACTIONS = 4

INVERSE_OBS = [
    "base_ang_vel",
    "projected_gravity",
    "joint_pos",
    "joint_vel",
    "last_actions",
]
INVERSE_TARGETS = ["velocity_commands"]


def _him_cfg_default(name: str, fallback):
    """Default of a `HIMActorCriticCfg` field from the real cfg when importable, else `fallback`."""
    try:
        from fauna_lab.rl.him.him_network_cfg import HIMActorCriticCfg

        value = getattr(HIMActorCriticCfg(), name)
    except Exception:
        return fallback
    if value is MISSING:
        return fallback
    return value


@dataclass
class _HIMEstimatorCfg:
    obs: list = field(default_factory=lambda: list(POLICY_TERMS))
    target_obs: list = field(default_factory=lambda: list(CRITIC_TERMS))
    estimated_obs: list = field(default_factory=lambda: ["base_lin_vel"])
    n_latents: int = 8
    num_prototype: int = 16
    mlp_hidden_dims: tuple = (32, 16)
    activation_fn: str = "elu"
    max_grad_norm: float = 10.0
    beta: float = 1.0
    learning_rate: float = 1e-3
    temperature: float = 3.0
    device: str = "cpu"


@dataclass
class _MLPCfg:
    mlp_hidden_dims: tuple = (32, 32, 16)
    activation_fn: str = "elu"


@dataclass
class _InverseEstimatorCfg:
    obs: list = field(default_factory=lambda: list(INVERSE_OBS))
    estimated_actions: list = field(default_factory=lambda: list(INVERSE_TARGETS))
    mlp_hidden_dims: tuple = (32, 16)
    activation_fn: str = "elu"
    max_grad_norm: float = 10.0
    learning_rate: float = 1e-3
    device: str = "cpu"


@dataclass
class _FIMActorCriticCfg:
    class_name: str = "FIMActorCritic"
    class_fn: object = None
    estimator: _HIMEstimatorCfg = field(default_factory=_HIMEstimatorCfg)
    actor: _MLPCfg = field(default_factory=_MLPCfg)
    critic: _MLPCfg = field(default_factory=_MLPCfg)
    action_lim: float = 5.0
    cmd_lim: object = None
    init_noise_std: float = 1.0
    fixed_noise_std: bool = False
    num_value_heads: int = 1
    device: str = "cpu"
    inverse_estimator: _InverseEstimatorCfg = field(default_factory=_InverseEstimatorCfg)


@pytest.fixture(autouse=True)
def _silence_obs_table(monkeypatch):
    import fauna_lab.rl.utils as rl_utils

    monkeypatch.setattr(rl_utils, "_obs_table", lambda title, rows: "")


@pytest.fixture
def layout():
    policy_width = sum(w[0] for w in POLICY_TERMS.values())
    critic_width = sum(w[0] for w in CRITIC_TERMS.values())
    return SimpleNamespace(
        policy_terms=dict(POLICY_TERMS),
        critic_terms=dict(CRITIC_TERMS),
        policy_width=policy_width,
        critic_width=critic_width,
        num_actions=NUM_ACTIONS,
        inverse_obs_present=["base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "last_actions"],
        inverse_targets_present=["velocity_commands"],
        # Inverse model input width per step and target width for the default name lists.
        inverse_num_obs=18,
        inverse_target_inds=[21, 22, 23],
        estimated_obs_dim=3,
        n_latents=8,
    )


@pytest.fixture
def obs_spec():
    return {"policy": dict(POLICY_TERMS), "critic": dict(CRITIC_TERMS)}


@pytest.fixture
def make_inverse_cfg():
    def _make(**overrides):
        values = {
            "obs": list(INVERSE_OBS),
            "estimated_actions": list(INVERSE_TARGETS),
            "mlp_hidden_dims": (16, 8),
            "activation_fn": "elu",
            "max_grad_norm": 10.0,
            "learning_rate": 1e-3,
        }
        values.update(overrides)
        return SimpleNamespace(**values)

    return _make


@pytest.fixture
def make_fim_cfg():
    def _make(action_lim: float = 5.0):
        return _FIMActorCriticCfg(action_lim=action_lim, cmd_lim=_him_cfg_default("cmd_lim", None))

    return _make


@pytest.fixture
def make_actor_critic(make_fim_cfg):
    from fauna_lab.rl.fim.fim_actor_critic import FIMActorCritic

    def _make(n_history: int = 3, action_lim: float = 5.0, num_envs: int = 8, seed: int = 0):
        torch.manual_seed(seed)
        cfg = make_fim_cfg(action_lim=action_lim)
        group_obs_term_dims = {"policy": list(POLICY_TERMS.values()), "critic": list(CRITIC_TERMS.values())}
        group_obs_term_names = {"policy": list(POLICY_TERMS), "critic": list(CRITIC_TERMS)}
        return FIMActorCritic(
            cfg,
            group_obs_term_dims,
            group_obs_term_names,
            n_history,
            NUM_ACTIONS,
            num_envs=num_envs,
            device="cpu",
        )

    return _make

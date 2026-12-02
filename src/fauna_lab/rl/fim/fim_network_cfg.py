# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import MISSING

from isaaclab.utils import configclass

from fauna_lab.rl.fim.fim_actor_critic import FIMActorCritic
from fauna_lab.rl.him.him_network_cfg import HIMActorCriticCfg


@configclass
class InverseEstimatorCfg:
    """Inverse model of the forward-inverse model: estimates the commanded base velocity from the policy history."""

    obs: list[str] = MISSING
    """Policy-group term names forming the input (per history step)."""

    estimated_actions: list[str] = MISSING
    """Critic-group term names regressed by the model (the commanded base velocity, ``velocity_commands``)."""

    mlp_hidden_dims: tuple = MISSING
    activation_fn: str = MISSING
    max_grad_norm: float = MISSING
    learning_rate: float = MISSING
    device: str = "cpu"


@configclass
class FIMActorCriticCfg(HIMActorCriticCfg):
    """Actor-critic fed by the forward (HIM) and the inverse model."""

    class_name: str = "FIMActorCritic"
    class_fn: type = FIMActorCritic

    inverse_estimator: InverseEstimatorCfg = InverseEstimatorCfg(
        obs=[
            "base_ang_vel",
            "projected_gravity",
            "joint_pos",
            "joint_vel",
            "last_actions",
        ],
        estimated_actions=[
            "velocity_commands",
        ],
        mlp_hidden_dims=(128, 64),
        activation_fn="elu",
        max_grad_norm=10.0,
        learning_rate=1e-3,
    )

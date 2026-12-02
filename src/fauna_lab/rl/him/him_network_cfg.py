# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration classes for the Hybrid Internal Model actor-critic."""

from dataclasses import MISSING

from isaaclab.utils import configclass

from fauna_lab.rl.him.him_actor_critic import HIMActorCritic


@configclass
class HIMEstimatorCfg:
    """Hybrid internal model: source/target encoders and prototypes."""

    obs: list[str] = MISSING
    """Policy-group term names forming the estimator input."""
    target_obs: list[str] = MISSING
    """Critic-group term names forming the successor-state vector of the target encoder."""
    estimated_obs: list[str] = MISSING
    """Critic-group term names predicted explicitly."""
    n_latents: int = MISSING
    num_prototype: int = MISSING
    mlp_hidden_dims: tuple = MISSING
    activation_fn: str = MISSING
    max_grad_norm: float = MISSING
    beta: float = MISSING
    """Reserved regularisation weight."""
    learning_rate: float = MISSING
    temperature: float = MISSING
    device: str = "cpu"


@configclass
class HIMActorCfg:
    mlp_hidden_dims: tuple = MISSING
    activation_fn: str = MISSING


@configclass
class HIMCriticCfg:
    mlp_hidden_dims: tuple = MISSING
    activation_fn: str = MISSING


@configclass
class HIMActorCriticCfg:
    class_name: str = "HIMActorCritic"
    class_fn: type = HIMActorCritic
    estimator: HIMEstimatorCfg = HIMEstimatorCfg(
        obs=[
            "velocity_commands",
            "base_ang_vel",
            "projected_gravity",
            "joint_pos",
            "joint_vel",
            "last_actions",
        ],
        target_obs=[
            "base_ang_vel",
            "projected_gravity",
            "joint_pos",
            "joint_vel",
            "last_actions",
            "base_lin_vel",
            "left_foot_height_scan",
            "right_foot_height_scan",
        ],
        estimated_obs=[
            "base_lin_vel",
            "left_foot_height_scan",
            "right_foot_height_scan",
        ],
        n_latents=16,
        num_prototype=32,
        mlp_hidden_dims=(128, 64),
        activation_fn="elu",
        max_grad_norm=10.0,
        beta=0.0,
        learning_rate=1e-3,
        temperature=3.0,
    )
    actor: HIMActorCfg = HIMActorCfg(mlp_hidden_dims=(512, 256, 128), activation_fn="elu")
    critic: HIMCriticCfg = HIMCriticCfg(mlp_hidden_dims=(512, 256, 128), activation_fn="elu")
    action_lim: float = 5.0
    cmd_lim: float = 5.0
    """Reserved."""
    init_noise_std: float = 1.0
    fixed_noise_std: bool = False
    num_value_heads: int = 1
    device: str = "cpu"

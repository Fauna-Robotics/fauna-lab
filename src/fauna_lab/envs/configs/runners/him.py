# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from isaaclab.utils import configclass  # type: ignore

from fauna_lab.envs.configs.runners.base import FaunaOnPolicyRunnerCfg, FaunaRslRlPpoAlgorithmCfg
from fauna_lab.rl.him.him_network_cfg import HIMActorCriticCfg
from fauna_lab.rl.inference.him import HIMPolicyWrapper


@configclass
class HIMPPORunnerCfg(FaunaOnPolicyRunnerCfg):
    num_steps_per_env = 100
    max_iterations = 40000
    save_interval = 100
    experiment_name = "him_ppo_runner"
    empirical_normalization = False
    exporter = HIMPolicyWrapper
    actor_critic = HIMActorCriticCfg()
    algorithm = FaunaRslRlPpoAlgorithmCfg(
        class_name="HIMPPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class HIMSymmetricPPORunnerCfg(HIMPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.algorithm.symmetry = True

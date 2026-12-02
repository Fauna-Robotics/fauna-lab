# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from isaaclab.utils import configclass  # type: ignore

from fauna_lab.envs.configs.runners.base import FaunaOnPolicyRunnerCfg, FaunaRslRlPpoAlgorithmCfg
from fauna_lab.rl.fim.fim_network_cfg import FIMActorCriticCfg
from fauna_lab.rl.inference.fim import FIMPolicyWrapper


@configclass
class FIMPPORunnerCfg(FaunaOnPolicyRunnerCfg):
    num_steps_per_env = 100
    max_iterations = 40000
    save_interval = 100
    experiment_name = "fim_ppo_runner"
    empirical_normalization = False
    exporter = FIMPolicyWrapper
    actor_critic = FIMActorCriticCfg()
    algorithm = FaunaRslRlPpoAlgorithmCfg(
        class_name="FIMPPO",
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
class FIMSymmetricPPOActionLimRunnerCfg(FIMPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.algorithm.symmetry = True
        self.actor_critic.action_lim = 15.0

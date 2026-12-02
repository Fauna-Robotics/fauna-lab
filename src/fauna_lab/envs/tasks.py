# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Gym registrations of the shipped tasks. Import this module to make them available to ``gym.make``."""

import gymnasium as gym

from fauna_lab.envs.configs.runners.fim import FIMSymmetricPPOActionLimRunnerCfg
from fauna_lab.envs.configs.runners.him import HIMSymmetricPPORunnerCfg
from fauna_lab.envs.configs.walk.base import BaseWalkEnvCfg, SproutWalkEnvPlayCfg
from fauna_lab.envs.configs.walk.compliant import SproutCompliantWalkEnvCfg, SproutCompliantWalkEnvPlayCfg

_MANAGER_BASED_RL_ENV = "fauna_lab.envs.manager_based_rl_env:ManagerBasedRLEnv"

# (task id, env class, env cfg, runner cfg)
TASKS = [
    ("Sprout-Walk-Env-v0", _MANAGER_BASED_RL_ENV, BaseWalkEnvCfg, HIMSymmetricPPORunnerCfg),
    ("Sprout-Walk-Env-Play-v0", _MANAGER_BASED_RL_ENV, SproutWalkEnvPlayCfg, HIMSymmetricPPORunnerCfg),
    (
        "Sprout-Compliant-Walk-Env-v0",
        _MANAGER_BASED_RL_ENV,
        SproutCompliantWalkEnvCfg,
        FIMSymmetricPPOActionLimRunnerCfg,
    ),
    (
        "Sprout-Compliant-Walk-Env-Play-v0",
        _MANAGER_BASED_RL_ENV,
        SproutCompliantWalkEnvPlayCfg,
        FIMSymmetricPPOActionLimRunnerCfg,
    ),
]

for task_id, entry_point, env_cfg, runner_cfg in TASKS:
    gym.register(
        id=task_id,
        entry_point=entry_point,
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": env_cfg, "rsl_rl_cfg_entry_point": runner_cfg},
    )

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import os

from isaaclab.utils import configclass  # type: ignore

from fauna_lab.envs.configs.core.actions.sprout import SproutCompliantActionsCfg
from fauna_lab.envs.configs.core.curriculum import SproutCompliantWalkCurriculumCfg
from fauna_lab.envs.configs.core.events.walk import SproutCompliantWalkEventCfg
from fauna_lab.envs.configs.core.rewards.walk import SproutCompliantWalkRewardsCfg
from fauna_lab.envs.configs.core.scenes.sprout.walk import SproutCompliantWalkSceneCfg
from fauna_lab.envs.configs.core.termination.walk import SproutCompliantWalkTerminationsCfg
from fauna_lab.envs.configs.terrains.terrains import get_terrain_generator
from fauna_lab.envs.configs.walk.base import BaseWalkEnvCfg
from fauna_lab.envs.headless import HEADLESS

use_gamepad = bool(int(os.environ.get("USE_GAMEPAD", 0)))

if not HEADLESS:
    from fauna_lab.envs.commands.controllable.walk import ControllableWalkCommandCfg

    if use_gamepad:
        from fauna_lab.envs.commands.controllable.gamepad import ControllableGamepadWalkCommandCfg


@configclass
class SproutCompliantWalkEnvCfg(BaseWalkEnvCfg):
    """
    Environment for training a compliant walk policy on the Sprout robot.
    """

    scene: SproutCompliantWalkSceneCfg = SproutCompliantWalkSceneCfg(num_envs=4096, env_spacing=2.5)

    actions: SproutCompliantActionsCfg = SproutCompliantActionsCfg()

    rewards: SproutCompliantWalkRewardsCfg = SproutCompliantWalkRewardsCfg()

    terminations: SproutCompliantWalkTerminationsCfg = SproutCompliantWalkTerminationsCfg()

    events: SproutCompliantWalkEventCfg = SproutCompliantWalkEventCfg()

    curriculum: SproutCompliantWalkCurriculumCfg = SproutCompliantWalkCurriculumCfg()


@configclass
class SproutCompliantWalkEnvPlayCfg(SproutCompliantWalkEnvCfg):
    """
    Environment for evaluating a compliant walk policy on the
    sprout robot. The commands for this environment are set through the keyboard.
    """

    def _overrides_for_play(self):
        super()._overrides_for_play()
        self.actions.joint_pos.noise_groups[0].fraction_controlled = 0.0
        self.actions.joint_pos.noise_groups[0].proportion_envs = 0.0
        self.curriculum.compliant_action_curriculum = None
        self.scene.terrain.terrain_generator = get_terrain_generator("flat")
        self.scene.terrain.terrain_generator.num_rows = 1
        self.scene.terrain.terrain_generator.num_cols = 1
        for group in self.actions.joint_pos.noise_groups[1:]:
            group.fraction_controlled = 1.0
            group.proportion_envs = 0.0

        self.events.base_com = None  # type: ignore
        self.terminations.base_contact = None
        if not HEADLESS:
            if use_gamepad:
                self.commands.base_velocity = ControllableGamepadWalkCommandCfg(  # type: ignore
                    vx_scale=0.65,
                    vy_scale=0.5,
                    wz_scale=1.25,
                    debug_vis=True,
                )
            else:
                self.commands.base_velocity = ControllableWalkCommandCfg(  # type: ignore
                    vx_scale=1.0,
                    vy_scale=0.5,
                    wz_scale=2.0,
                    debug_vis=True,
                    ranges=ControllableWalkCommandCfg.Ranges(  # type: ignore
                        vx=(-1.0, 1.0),  # type: ignore
                        vy=(-1.0, 1.0),  # type: ignore
                        wz=(-1.0, 1.0),  # type: ignore
                    ),
                )

    def __post_init__(self):
        super().__post_init__()

        self._overrides_for_play()

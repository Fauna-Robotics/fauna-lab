# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from isaaclab.utils import configclass  # type: ignore

from fauna_lab.envs.configs.base import BaseEnvCfg
from fauna_lab.envs.configs.core.actions.base import BaseActionsCfg
from fauna_lab.envs.configs.core.commands.walk import WalkCommandsCfg
from fauna_lab.envs.configs.core.curriculum import WalkCurriculumCfg
from fauna_lab.envs.configs.core.events.walk import WalkEventCfg
from fauna_lab.envs.configs.core.observations.observations import WalkObservationsCfg
from fauna_lab.envs.configs.core.rewards.walk import SproutWalkRewardsCfg
from fauna_lab.envs.configs.core.scenes.sprout.walk import SproutWalkSceneCfg
from fauna_lab.envs.configs.core.termination.walk import SproutBaseWalkTerminationsCfg
from fauna_lab.envs.headless import HEADLESS
from fauna_lab.envs.mdp.observations.common import disable_frozen_policy_noise

if not HEADLESS:
    from fauna_lab.envs.commands.controllable.walk import ControllableWalkCommandCfg


@configclass
class BaseWalkEnvCfg(BaseEnvCfg):
    """Configuration for the prototyping joystick environment."""

    scene: SproutWalkSceneCfg = SproutWalkSceneCfg(num_envs=4096, env_spacing=2.5)

    observations: WalkObservationsCfg = WalkObservationsCfg()

    actions: BaseActionsCfg = BaseActionsCfg()

    commands: WalkCommandsCfg = WalkCommandsCfg()

    rewards: SproutWalkRewardsCfg = SproutWalkRewardsCfg()

    terminations: SproutBaseWalkTerminationsCfg = SproutBaseWalkTerminationsCfg()

    events: WalkEventCfg = WalkEventCfg()

    curriculum: WalkCurriculumCfg = WalkCurriculumCfg()

    def _overrides_for_play(self) -> None:
        self.scene.num_envs = 1
        self.scene.env_spacing = 2.5

        self.episode_length_s = 50000

        self.sim.disable_contact_processing = False

        # Fewer terrains to save memory
        self.scene.terrain.max_init_terrain_level = None
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False

        # Fix the actuator delay to one control step
        for name in self.scene.robot.actuators:
            self.scene.robot.actuators[name].max_delay = 1
            self.scene.robot.actuators[name].min_delay = 1

        self.observations.policy.enable_corruption = False
        disable_frozen_policy_noise(self)

        self.events.add_base_mass = None
        self.events.base_external_force_torque = None
        self.events.push_robot = None
        self.events.randomize_default_pos = None

        self.curriculum.command_magnitude = None


@configclass
class SproutWalkEnvPlayCfg(BaseWalkEnvCfg):
    """
    Environment for evaluating a vanilla walk policy on the Fauna 27dof robot
    with a few objects in the scene. The commands for this environment are set through
    the keyboard.
    """

    def _overrides_for_play(self):
        super()._overrides_for_play()

        if not HEADLESS:
            self.commands.base_velocity = ControllableWalkCommandCfg(  # type: ignore
                vx_scale=1.0,
                vy_scale=0.5,
                wz_scale=1.0,
                ranges=ControllableWalkCommandCfg.Ranges(vx=(-1.25, 1.25), vy=(-0.75, 0.75), wz=(-1, 1)),
                debug_vis=True,
            )
        self.terminations.joint_pos_limit = None
        self.terminations.base_contact = None
        self.events.base_com = None
        self.events.misalign_joints = None

    def __post_init__(self):
        super().__post_init__()

        self._overrides_for_play()

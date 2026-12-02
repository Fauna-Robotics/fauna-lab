# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import isaaclab_tasks.core.velocity.mdp as mdp  # type: ignore
from isaaclab.managers import CurriculumTermCfg as CurrTerm  # type: ignore
from isaaclab.utils import configclass  # type: ignore

from fauna_lab.envs.mdp.curricula import compliant_actions, update_command_magnitude


@configclass
class WalkCurriculumCfg:
    """Curriculum terms for the MDP."""

    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)
    command_magnitude = CurrTerm(func=update_command_magnitude, params={"final_step": 10000})


@configclass
class SproutCompliantWalkCurriculumCfg(WalkCurriculumCfg):
    """Curriculum for compliant walk: compliant action ramp + prevent leaning back."""

    compliant_action_curriculum = CurrTerm(
        func=compliant_actions,
        params={
            "final_step": 1000000,
            "starting_multiplier": 0.0,
            "ending_multiplier": 1.0,
        },
    )
    prevent_leaning_back_curriculum = CurrTerm(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "prevent_leaning_back",
            "num_steps": 1000000,
            "weight": -0.5,
        },
    )

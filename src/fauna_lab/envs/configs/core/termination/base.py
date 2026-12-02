# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import isaaclab_tasks.core.velocity.mdp as mdp  # type: ignore
from isaaclab.managers import TerminationTermCfg as DoneTerm  # type: ignore
from isaaclab.utils import configclass  # type: ignore

from fauna_lab.envs.mdp.terminations import robot_state_diverged


@configclass
class BaseTerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    robot_state_diverged = DoneTerm(func=robot_state_diverged)

    def check_keys(self) -> list[str]:
        return []

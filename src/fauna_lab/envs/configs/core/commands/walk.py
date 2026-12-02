# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import math

from isaaclab.utils import configclass  # type: ignore

from fauna_lab.envs.commands.uniform.walk import UniformWalkCommandCfg


@configclass
class WalkCommandsCfg:
    """Command specifications for the MDP."""

    base_velocity = UniformWalkCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.02,
        rel_heading_envs=0.5,
        rel_turning_envs=0.02,
        rel_lateral_envs=0.02,
        rel_forward_backward_envs=0.04,
        speed_scaling_factor=1.0,
        heading_command=True,
        heading_control_stiffness=0.75,
        debug_vis=True,
        ranges=UniformWalkCommandCfg.Ranges(
            lin_vel_x=(-0.75, 1.25),
            lin_vel_y=(-0.75, 0.75),
            ang_vel_z=(-1.25, 1.25),
            heading=(-math.pi, math.pi),
        ),
    )

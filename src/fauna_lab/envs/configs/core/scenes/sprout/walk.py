# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Walk and compliant-walk scene configurations."""

import copy

from isaaclab.sensors import (  # type: ignore
    ContactSensorCfg,
)
from isaaclab.utils import configclass  # type: ignore

from fauna_lab.envs.configs.terrains.terrains import get_terrain_generator

from ..base import (
    BASE_TERRAIN_CFG,
    SproutBaseSceneCfg,
)
from ._common import (
    _SPROUT_COMPLIANT_WALK_ROBOT_CFG,
    _SPROUT_WALK_ROBOT_CFG,
)


@configclass
class SproutWalkSceneCfg(SproutBaseSceneCfg):
    """Configuration for the terrain scene with a legged robot."""

    robot = copy.deepcopy(_SPROUT_WALK_ROBOT_CFG)

    terrain = copy.deepcopy(
        BASE_TERRAIN_CFG.replace(
            terrain_generator=get_terrain_generator(terrain_type="uneven"),
            max_init_terrain_level=5,
        )
    )


@configclass
class SproutCompliantWalkSceneCfg(SproutWalkSceneCfg):
    """Walk scene with compliant upper-body stiffness/damping and compliant init joint positions."""

    robot = copy.deepcopy(_SPROUT_COMPLIANT_WALK_ROBOT_CFG)

    arm_torso_contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link",
        history_length=1,
        force_threshold=0.0001,
        filter_prim_paths_expr=[
            "{ENV_REGEX_NS}/Robot/left_gripper_lower_link",
            "{ENV_REGEX_NS}/Robot/right_gripper_lower_link",
            "{ENV_REGEX_NS}/Robot/left_humerus_lower_link",
            "{ENV_REGEX_NS}/Robot/right_humerus_lower_link",
        ],
    )

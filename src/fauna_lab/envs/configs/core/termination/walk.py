# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import isaaclab_tasks.core.velocity.mdp as mdp  # type: ignore
from isaaclab.managers import SceneEntityCfg  # type: ignore
from isaaclab.managers import TerminationTermCfg as DoneTerm  # type: ignore
from isaaclab.utils import configclass  # type: ignore

from fauna_lab.envs.configs.core.termination.base import BaseTerminationsCfg
from fauna_lab.envs.mdp.terminations import joint_pos_out_of_limit


@configclass
class WalkTerminationsCfg(BaseTerminationsCfg):
    """Termination terms for the MDP."""

    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="(.*pelvis.*|.*femur.*|.*hip.*)"),
            "threshold": 1.0,
        },
    )
    joint_pos_limit = DoneTerm(func=joint_pos_out_of_limit)
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.75})


@configclass
class SproutBaseWalkTerminationsCfg(WalkTerminationsCfg):
    """Walk terminations for the Sprout robot base walk config.

    Removes bad_orientation and narrows joint_pos_limit to exclude gripper joints.
    """

    bad_orientation = None
    joint_pos_limit = DoneTerm(
        func=joint_pos_out_of_limit,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names="(.*hip.*|.*shoulder.*|.*waist.*|.*neck.*|.*elbow.*|.*wrist.*|.*ankle.*)",
            )
        },
    )


@configclass
class SproutCompliantWalkTerminationsCfg(SproutBaseWalkTerminationsCfg):
    """Walk terminations for compliant walk envs: disables joint_pos_limit."""

    joint_pos_limit = None

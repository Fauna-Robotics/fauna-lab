# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from isaaclab.managers import EventTermCfg as EventTerm  # type: ignore
from isaaclab.managers import SceneEntityCfg  # type: ignore
from isaaclab.utils import configclass  # type: ignore

from fauna_lab.envs.configs.core.events.base import BaseEventCfg
from fauna_lab.envs.mdp.events.randomization import randomize_rigid_body_com


@configclass
class WalkEventCfg(BaseEventCfg):
    """Event Configuration for walking tasks."""

    def __post_init__(self):
        self.push_robot.interval_range_s = (10.0, 15.0)


@configclass
class SproutCompliantWalkEventCfg(WalkEventCfg):
    """Walk events plus torso COM randomization for compliant walk envs."""

    base_com = EventTerm(
        func=randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "com_range": {
                "x": (-0.005, 0.005),
                "y": (-0.005, 0.005),
                "z": (-0.0025, 0.0025),
            },
            "recompute_inertia": True,
        },
    )

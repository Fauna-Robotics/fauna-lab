# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from isaaclab.utils import configclass  # type: ignore

from fauna_lab.envs.configs.core.observations.joystick_walk import WalkCriticCfg, WalkPolicyCfg


@configclass
class WalkObservationsCfg:
    policy: WalkPolicyCfg = WalkPolicyCfg()
    critic: WalkCriticCfg = WalkCriticCfg()

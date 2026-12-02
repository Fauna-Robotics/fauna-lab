# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Callable

from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.utils import configclass

from . import tof_patterns


@configclass
class VL53L5CXToFArrayPatternCfg(patterns.PatternBaseCfg):
    """Time of flight pattern configuration."""

    func: Callable = tof_patterns.VL53L5CX_tof_array_pattern
    offsets: dict[str, RayCasterCfg.OffsetCfg] = {
        "front_left": RayCasterCfg.OffsetCfg(
            pos=(0.05008, 0.06151, 0.05461), rot=(-0.71614, 0.54952, -0.26196, 0.34139)
        ),
        "front_right": RayCasterCfg.OffsetCfg(
            pos=(0.05008, -0.06151, 0.05461), rot=(-0.54952, 0.71614, -0.34139, 0.26196)
        ),
        "back_left": RayCasterCfg.OffsetCfg(
            pos=(-0.0543, 0.06155, 0.05442), rot=(-0.71614, -0.54952, 0.26196, 0.34139)
        ),
        "back_right": RayCasterCfg.OffsetCfg(
            pos=(-0.0543, -0.06155, 0.05442), rot=(-0.54952, -0.71614, 0.34139, 0.26196)
        ),
    }

    # for training with symmetry
    height: int = 16
    width: int = 16

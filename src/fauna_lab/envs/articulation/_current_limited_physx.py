# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""PhysX implementation of :class:`~fauna_lab.envs.articulation.current_limited.CurrentLimitedArticulation`."""

from __future__ import annotations

from isaaclab_physx.assets.articulation import Articulation as PhysxArticulation

from fauna_lab.envs.articulation.current_limited import CurrentLimitedArticulation


class PhysxCurrentLimitedArticulation(CurrentLimitedArticulation, PhysxArticulation):
    """Current-limited DC-motor articulation simulated by PhysX."""

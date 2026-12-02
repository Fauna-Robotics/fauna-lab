# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Newton implementation of :class:`~fauna_lab.envs.articulation.current_limited.CurrentLimitedArticulation`."""

from __future__ import annotations

from isaaclab_newton.assets.articulation import Articulation as NewtonArticulation

from fauna_lab.envs.articulation.current_limited import CurrentLimitedArticulation


class NewtonCurrentLimitedArticulation(CurrentLimitedArticulation, NewtonArticulation):
    """Current-limited DC-motor articulation simulated by Newton."""

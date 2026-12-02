# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Training-time schedules: pure arithmetic on the learning-iteration counter.

Dependency-free (no torch, no isaaclab) so it imports on a bare host.
"""

from __future__ import annotations


def linear_ramp(
    iteration: int,
    start_iteration: int,
    num_iterations: int,
    start_value: float,
    end_value: float,
) -> float:
    """Interpolate ``start_value`` -> ``end_value`` across the window, clamped at both ends.

    ``num_iterations <= 0`` steps straight to ``end_value``.
    """
    if num_iterations <= 0:
        return end_value
    fraction = min(max((iteration - start_iteration) / num_iterations, 0.0), 1.0)
    return start_value + (end_value - start_value) * fraction

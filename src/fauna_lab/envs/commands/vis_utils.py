# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Portions adapted from Isaac Lab (https://github.com/isaac-sim/IsaacLab):
# UniformVelocityCommand._resolve_xy_velocity_to_arrow.
# Copyright (c) 2022-2025, The Isaac Lab Project Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import isaaclab.utils.math as math_utils
import torch


def resolve_xy_velocity_to_arrow(
    xy_velocity: torch.Tensor,
    base_quat_w: torch.Tensor,
    default_scale: tuple[float, float, float],
    device: torch.device,
    scale_factor: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert XY velocity to arrow scale and rotation for visualization."""
    arrow_scale = torch.tensor(default_scale, device=device).repeat(xy_velocity.shape[0], 1)
    arrow_scale[:, 0] *= torch.linalg.norm(xy_velocity, dim=1) * scale_factor

    heading_angle = torch.atan2(xy_velocity[:, 1], xy_velocity[:, 0])
    zeros = torch.zeros_like(heading_angle)
    arrow_quat = math_utils.quat_from_euler_xyz(zeros, zeros, heading_angle)
    arrow_quat = math_utils.quat_mul(base_quat_w, arrow_quat)

    return arrow_scale, arrow_quat

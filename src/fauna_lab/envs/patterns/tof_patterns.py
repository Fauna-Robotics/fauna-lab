# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.utils import math as math_utils

if TYPE_CHECKING:
    from . import tof_patterns_cfg


# fmt: off
_VL53L5CX_ZONE_ELEVATION_DEG = [
    59.00, 64.00, 67.50, 70.00, 70.00, 67.50, 64.00, 59.00,
    64.00, 70.00, 72.90, 74.90, 74.90, 72.90, 70.00, 64.00,
    67.50, 72.90, 77.40, 80.50, 80.50, 77.40, 72.90, 67.50,
    70.00, 74.90, 80.50, 85.75, 85.75, 80.50, 74.90, 70.00,
    70.00, 74.90, 80.50, 85.75, 85.75, 80.50, 74.90, 70.00,
    67.50, 72.90, 77.40, 80.50, 80.50, 77.40, 72.90, 67.50,
    64.00, 70.00, 72.90, 74.90, 74.90, 72.90, 70.00, 64.00,
    59.00, 64.00, 67.50, 70.00, 70.00, 67.50, 64.00, 59.00,
] # ELEVATION_DEG = 90 - POLAR_DEG


_VL53L5CX_ZONE_AZIMUTH_DEG = [
    135.00, 125.40, 113.20,  98.13,  81.87,  66.80,  54.60,  45.00,
    144.60, 135.00, 120.96, 101.31,  78.69,  59.04,  45.00,  35.40,
    156.80, 149.04, 135.00, 108.45,  71.55,  45.00,  30.96,  23.20,
    171.87, 168.69, 161.55, 135.00,  45.00,  18.45,  11.31,   8.13,
    188.13, 191.31, 198.45, 225.00, 315.00, 341.55, 348.69, 351.87,
    203.20, 210.96, 225.00, 251.55, 288.45, 315.00, 329.04, 336.80,
    215.40, 225.00, 239.04, 258.69, 281.31, 300.96, 315.00, 324.60,
    225.00, 234.60, 246.80, 261.87, 278.13, 293.20, 305.40, 315.00,
]


def _VL53L5CX_tof_pattern(device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a ray pattern matching the VL53L5CX 8x8 zone geometry.

    Compared to the official ST VL53L5CX per-zone pitch and yaw angles (degrees), Pitch is the elevation from the XY
    plane, 90° = boresight (straight ahead), Yaw is the azimuthal angle in the XY plane.
    Source: https://community.st.com/t5/imaging-sensors/vl53l5cx-multi-zone-sensor-get-x-y-z-of-points-relative-to/td-p/172929

    """
    elevation_rad = torch.deg2rad(torch.tensor(_VL53L5CX_ZONE_ELEVATION_DEG, dtype=torch.float32, device=device))
    azimuth_rad = torch.deg2rad(torch.tensor(_VL53L5CX_ZONE_AZIMUTH_DEG, dtype=torch.float32, device=device))

    sin_elevation = torch.sin(elevation_rad)
    cos_elevation = torch.cos(elevation_rad)
    sin_azimuth = torch.sin(azimuth_rad)
    cos_azimuth = torch.cos(azimuth_rad)

    # Un-normalised ray direction per zone.
    z = torch.ones_like(sin_elevation)  # d = 1
    r = z / sin_elevation
    x = r * cos_azimuth * cos_elevation
    y = r * sin_azimuth * cos_elevation

    ray_directions = torch.stack([x, y, z], dim=-1)
    ray_directions = ray_directions / torch.norm(ray_directions, dim=-1, keepdim=True)
    ray_starts = torch.zeros_like(ray_directions)

    return ray_starts, ray_directions


def VL53L5CX_tof_array_pattern(
    cfg: tof_patterns_cfg.VL53L5CXToFArrayPatternCfg, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    ray_starts_b, ray_directions_b = _VL53L5CX_tof_pattern(device)

    ray_starts = []
    ray_directions = []

    for offset in cfg.offsets.values():
        ray_starts.append(
            math_utils.transform_points(
                ray_starts_b,
                torch.tensor(offset.pos, device=device),
                torch.tensor(offset.rot, device=device),
            ).reshape(8, 8, 3)
        )
        ray_directions.append(
            math_utils.transform_points(
                ray_directions_b,
                torch.zeros(3, device=device),
                torch.tensor(offset.rot, device=device),
            ).reshape(8, 8, 3)
        )

    front_ray_starts = torch.flip(torch.concat([ray_starts[0], ray_starts[1]], dim=1), dims=[0])
    front_ray_directions = torch.flip(torch.concat([ray_directions[0], ray_directions[1]], dim=1), dims=[0])
    back_ray_starts = torch.concat([ray_starts[2], ray_starts[3]], dim=1)
    back_ray_directions = torch.concat([ray_directions[2], ray_directions[3]], dim=1)

    ray_starts = torch.concat([front_ray_starts, back_ray_starts], dim=0).reshape(-1, 3)
    ray_directions = torch.concat([front_ray_directions, back_ray_directions], dim=0).reshape(-1, 3)

    return ray_starts, ray_directions

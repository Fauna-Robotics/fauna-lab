# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch  # type: ignore
from isaaclab.managers import SceneEntityCfg


def raycast_foot_clearance(
    env,
    sensor_cfg_1: SceneEntityCfg,
    sensor_cfg_2: SceneEntityCfg,
    asset_cfg_1: SceneEntityCfg,
    asset_cfg_2: SceneEntityCfg,
    target_height: float,
    std: float,
    tanh_mult: float,
) -> torch.Tensor:
    """Reward the swinging feet for clearing a specified height off the ground."""

    def get_feet_height_vel(env, sensor_cfg, asset_cfg, tanh_mult):
        sensor = env.scene.sensors[sensor_cfg.name]
        asset = env.scene[asset_cfg.name]
        foot_z_height_above_floor = sensor.data.pos_w[:, 2].unsqueeze(1) - sensor.data.ray_hits_w[..., 2]
        foot_velocity_tanh = torch.tanh(
            tanh_mult * torch.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=2)
        )
        return foot_z_height_above_floor, foot_velocity_tanh

    foot_1_z_height_above_floor, foot_1_velocity_tanh = get_feet_height_vel(env, sensor_cfg_1, asset_cfg_1, tanh_mult)
    foot_2_z_height_above_floor, foot_2_velocity_tanh = get_feet_height_vel(env, sensor_cfg_2, asset_cfg_2, tanh_mult)

    feet_z_height_above_floor = torch.concatenate([foot_1_z_height_above_floor, foot_2_z_height_above_floor], dim=-1)
    feet_velocity_tanh = torch.concatenate([foot_1_velocity_tanh, foot_2_velocity_tanh], dim=-1)

    # A missed ray returns inf (foot above scan range); fill with target_height so it
    # reads as zero error instead of poisoning the batch (inf * 0 = NaN under the mask).
    feet_z_height_above_floor = torch.where(
        torch.isfinite(feet_z_height_above_floor),
        feet_z_height_above_floor,
        torch.full_like(feet_z_height_above_floor, target_height),
    )

    foot_z_target_error = torch.square(feet_z_height_above_floor - target_height)
    reward = foot_z_target_error * feet_velocity_tanh

    return torch.exp(-torch.sum(reward, dim=1) / std)

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
import torch  # type: ignore
from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.buffers.circular_buffer import CircularBuffer

from .common import (
    ROBOT,
    compute_velocity_constellations,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def track_lin_vel_xy_exp(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = ROBOT,
    buffer_len: int = 1,
    yaw_only: bool = False,
) -> torch.Tensor:
    """Reward tracking of linear velocity commands (xy axes) using exp kernel."""
    asset: RigidObject = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)[:, :2]

    if isinstance(asset_cfg.body_ids, slice):  # Use root linear velocity
        lin_vel_w = asset.data.root_lin_vel_w.torch
        quat_ref = asset.data.root_quat_w.torch
        if yaw_only:
            quat_ref = math_utils.yaw_quat(quat_ref)
        lin_vel_ref = math_utils.quat_apply_inverse(quat_ref, lin_vel_w)[:, :2]
    else:  # Use specified body velocities
        lin_vel_w = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :]
        quat_ref = asset.data.body_quat_w[:, asset_cfg.body_ids, :]
        if yaw_only:
            quat_ref = math_utils.yaw_quat(quat_ref)
        lin_vel_ref = math_utils.quat_apply_inverse(quat_ref, lin_vel_w)[:, :, :2]
        command = command.unsqueeze(1).repeat(1, lin_vel_ref.shape[1], 1)

    if not hasattr(env, "track_lin_vel_xy_exp_buffer"):
        env.track_lin_vel_xy_exp_buffer = CircularBuffer(buffer_len, env.num_envs, env.device)
    env.track_lin_vel_xy_exp_buffer.append(lin_vel_ref)
    buffer_vel_ref = env.track_lin_vel_xy_exp_buffer.buffer.mean(dim=1)

    # Compute the squared error over the relevant dimensions.
    sum_dim = (1, 2) if len(lin_vel_ref.shape) > 2 else 1
    lin_vel_error = torch.sum(
        torch.square(command - buffer_vel_ref),
        dim=sum_dim,
    )

    # Compute reward using an exponential kernel.
    reward = torch.exp(-lin_vel_error / (std**2))
    return reward


def track_ang_vel_z_exp(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = ROBOT,
    buffer_len: int = 1,
    yaw_only: bool = False,
) -> torch.Tensor:
    """Reward tracking of angular velocity commands (yaw) using exp kernel."""
    asset: RigidObject = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)[:, 2]

    if isinstance(asset_cfg.body_ids, slice):  # Use root angular velocity
        ang_vel_ref = asset.data.root_ang_vel_b[:, 2]
        if yaw_only:
            ang_vel_ref = asset.data.root_ang_vel_w[:, 2]
    else:  # Use specified body angular velocities
        ang_vel_w = asset.data.body_ang_vel_w[:, asset_cfg.body_ids, :]
        quat_ref = asset.data.body_quat_w[:, asset_cfg.body_ids, :]
        if yaw_only:
            quat_ref = math_utils.yaw_quat(quat_ref)
        ang_vel_ref = math_utils.quat_apply_inverse(quat_ref, ang_vel_w)[:, :, 2]
        command = command.unsqueeze(1).repeat(1, ang_vel_ref.shape[1])

    if not hasattr(env, "track_ang_vel_z_buffer"):
        env.track_ang_vel_z_buffer = CircularBuffer(buffer_len, env.num_envs, env.device)
    env.track_ang_vel_z_buffer.append(ang_vel_ref)
    buffer_ang_vel_ref = env.track_ang_vel_z_buffer.buffer.mean(dim=1)

    ang_vel_error = torch.square(command - buffer_ang_vel_ref)
    if len(ang_vel_error.shape) > 1:
        ang_vel_error = torch.sum(ang_vel_error, dim=1)

    # Compute reward using exponential kernel
    return torch.exp(-ang_vel_error / std**2)


def all_limbs_in_air(env, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize all feet in the air at once."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    return torch.all(~contacts, dim=1)


def track_vel_constellation(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = ROBOT,
    yaw_asset_cfg: SceneEntityCfg | None = None,
    n_points: int = 9,
    radius: float = 0.5,
    kgm_command_name: str | None = None,
    yaw_rate_scale: float = 1.0,
    forward_axis_b: tuple[float, float, float] | None = None,
) -> torch.Tensor:
    """Reward tracking of linear velocity commands (xy axes) using exp kernel.

    Scored in a gravity-aligned, yaw-only frame, so the commanded twist is always ground-plane
    motion regardless of how the tracked body is pitched. ``forward_axis_b`` names the body axis
    whose ground projection defines that frame's heading; leave it ``None`` for an upright posture
    and set it for any other -- see
    :func:`fauna_lab.envs.mdp.rewards.common.ground_plane_heading`.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)

    if not isinstance(asset_cfg.body_ids, slice):
        if len(asset_cfg.body_ids) > 1:
            command = command.unsqueeze(1).repeat(1, 1, 1)
        else:
            command = command.unsqueeze(1).repeat(1, len(asset_cfg.body_ids), 1)

    command = command.squeeze(1)
    heading = None
    if kgm_command_name is not None:
        heading = env.command_manager.get_term(kgm_command_name).path_heading
    current_constellation, target_constellation = compute_velocity_constellations(
        asset,
        asset_cfg,
        command,
        yaw_asset_cfg=yaw_asset_cfg,
        n_points=n_points,
        radius=radius,
        path_heading=heading,
        yaw_rate_scale=yaw_rate_scale,
        forward_axis_b=forward_axis_b,
    )
    if not hasattr(env, "prev_vel_target_constellation"):
        env.prev_vel_target_constellation = target_constellation.clone()

    lin_vel_error = torch.sum(torch.square(current_constellation - env.prev_vel_target_constellation), dim=-1).mean(
        dim=-1
    )
    env.prev_vel_target_constellation = target_constellation.clone()
    reward = torch.exp(-lin_vel_error / ((std) ** 2))
    return reward

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math

import isaaclab.utils.math as math_utils
import torch  # type: ignore
from isaaclab.managers import SceneEntityCfg

from fauna_lab.envs.mdp.constellation_targets import _get_commanded_target_pose  # noqa: F401


def ground_plane_heading(quat_w: torch.Tensor, forward_axis_b: tuple[float, float, float]) -> torch.Tensor:
    """Azimuth of body axis ``forward_axis_b`` projected onto the world horizontal plane.

    The alternative, :func:`isaaclab.utils.math.yaw_quat`, keeps only the ``(w, z)`` components of
    the frame's quaternion. That recovers the heading exactly for a frame built as
    ``Rz(yaw) @ R_rollpitch``, so it is right for an upright robot -- but the heading it returns is
    the azimuth of the frame's own **x** axis, which is only the direction the robot faces while
    that axis lies near the horizontal plane. In a prone posture it does not: with body +x pointing
    nearly straight down, its short horizontal projection makes the azimuth amplify trunk wobble.
    Naming the axis that *does* lie near the ground plane gives a well-conditioned heading instead.

    Returns the yaw per env, circularly averaged if ``quat_w`` carries several bodies.
    """
    axis = torch.tensor(forward_axis_b, device=quat_w.device, dtype=quat_w.dtype).expand(quat_w.shape[:-1] + (3,))
    forward_w = math_utils.quat_apply(quat_w, axis)
    yaw = torch.atan2(forward_w[..., 1], forward_w[..., 0])
    if yaw.dim() > 1:
        yaw = torch.atan2(torch.sin(yaw).mean(dim=1), torch.cos(yaw).mean(dim=1))
    return yaw


def _heading_ref_quat(quat_w: torch.Tensor, forward_axis_b: tuple[float, float, float] | None) -> torch.Tensor:
    """Yaw-only reference quaternion for a body frame, via ``yaw_quat`` or a named forward axis."""
    if forward_axis_b is None:
        return math_utils.yaw_quat(quat_w)
    yaw = ground_plane_heading(quat_w, forward_axis_b)
    zeros = torch.zeros_like(yaw)
    return math_utils.quat_from_euler_xyz(zeros, zeros, yaw)


def compute_velocity_constellations(
    asset,
    asset_cfg,
    command: torch.Tensor,
    yaw_asset_cfg=None,
    n_points: float = 8,
    radius: float = 0.5,
    dt: float = 0.02,
    path_heading: torch.Tensor | None = None,
    yaw_rate_scale: float = 1.0,
    forward_axis_b: tuple[float, float, float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Helper function to compute the constellation of points relative to the root corresponding to a given
    velocity command.

    The ring is built with ``z = 0`` offsets in a yaw-only reference frame, so both the ring and
    the displacement the command asks for lie in the world horizontal plane -- a commanded
    ``(vx, vy)`` is always ground-plane translation and ``wz`` is always rotation about world +z,
    however the tracked body is pitched or rolled. ``forward_axis_b`` selects which body axis
    defines that frame's heading; see :func:`ground_plane_heading` for when the
    ``yaw_quat`` default stops being the axis the robot faces along.
    """

    if path_heading is not None:
        zeros = torch.zeros_like(path_heading)
        quat_ref = math_utils.quat_from_euler_xyz(zeros, zeros, path_heading)
    elif yaw_asset_cfg is not None:
        quat_w = asset.data.body_quat_w[:, yaw_asset_cfg.body_ids, :].squeeze(1)
        quat_ref = _heading_ref_quat(quat_w, forward_axis_b)
    else:
        quat_w = asset.data.body_quat_w[:, asset_cfg.body_ids, :].squeeze(1)
        quat_ref = _heading_ref_quat(quat_w, forward_axis_b)

    if path_heading is None and forward_axis_b is None and len(asset_cfg.body_ids) > 1 and yaw_asset_cfg is None:
        yaw_quat = math_utils.yaw_quat(quat_w)
        # Lab v3 yaw_quat is xyzw: z=index 2, w=index 3. Yaw = 2 * atan2(z, w).
        yaw = 2.0 * torch.atan2(yaw_quat[..., 2], yaw_quat[..., 3])
        yaw_avg = torch.atan2(
            torch.sin(yaw).mean(dim=1),
            torch.cos(yaw).mean(dim=1),
        )
        zeros = torch.zeros_like(yaw_avg)
        quat_ref = math_utils.quat_from_euler_xyz(zeros, zeros, yaw_avg)

    pos_w = asset.data.body_pos_w[:, asset_cfg.body_ids, :]
    if len(asset_cfg.body_ids) > 1:
        pos_w = pos_w.mean(dim=1).unsqueeze(1)

    # A constellation is a set of equidistant points in a circle around the asset (world frame).
    angles = torch.linspace(0, 2 * math.pi, n_points, device=command.device)[:-1]  # (1, n_points-1)
    offset_x = radius * torch.cos(angles)
    offset_y = radius * torch.sin(angles)
    offset_z = torch.zeros_like(offset_x)

    offsets_b = torch.stack([offset_x, offset_y, offset_z], dim=-1)
    offsets_w = math_utils.quat_apply(
        quat_ref[:, None, :].expand(-1, n_points - 1, -1), offsets_b.unsqueeze(0).repeat(quat_ref.shape[0], 1, 1)
    )
    current_constellation_pos_w = pos_w + offsets_w

    # Compute the target offsets in the base frame by adding the commands in the base frame
    lin_vel_x = command[:, 0:1].expand(-1, int(n_points - 1))
    lin_vel_y = command[:, 1:2].expand(-1, int(n_points - 1))
    ang_vel_z = yaw_rate_scale * command[:, 2:3].expand(-1, int(n_points - 1))
    target_offsets_b = offsets_b.clone()
    target_offsets_b = target_offsets_b.unsqueeze(0).repeat(quat_ref.shape[0], 1, 1)
    target_offsets_b[..., 0] += dt * (lin_vel_x - ang_vel_z * offsets_b[..., 1])
    target_offsets_b[..., 1] += dt * (lin_vel_y + ang_vel_z * offsets_b[..., 0])
    target_offsets_w = math_utils.quat_apply(quat_ref[:, None, :].expand(-1, n_points - 1, -1), target_offsets_b)
    target_constellation_pos_w = pos_w + target_offsets_w
    return current_constellation_pos_w, target_constellation_pos_w


ROBOT = SceneEntityCfg("robot")

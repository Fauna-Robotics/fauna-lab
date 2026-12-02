# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Portions adapted from Isaac Lab (https://github.com/isaac-sim/IsaacLab):
# the velocity-command debug visualization.
# Copyright (c) 2022-2025, The Isaac Lab Project Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Sequence

import torch
from isaaclab.envs import ManagerBasedEnv
from isaaclab.envs.mdp.commands import UniformVelocityCommand
from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.markers import VisualizationMarkers
from isaaclab.utils import configclass

from fauna_lab.envs.commands.markers import CONSTELLATION_MARKER_CFG
from fauna_lab.envs.commands.vis_utils import resolve_xy_velocity_to_arrow
from fauna_lab.envs.mdp.rewards.common import compute_velocity_constellations


class UniformWalkCommand(UniformVelocityCommand):
    """
    WalkCommand extends the UniformVelocityCommand to include
    additional functionality for handling turning and lateral environments.

    Attributes:
        is_turning_env (torch.Tensor): A tensor indicating which envs are turning.
        is_lateral_env (torch.Tensor): A tensor indicating which envs are lateral.
    """

    def __init__(self, cfg: UniformWalkCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.is_turning_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.is_lateral_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.is_forward_backward_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        if cfg.exclusive_axis_envs:
            axis_total = cfg.rel_turning_envs + cfg.rel_lateral_envs + cfg.rel_forward_backward_envs
            # Tolerance: shares meant to fill [0, 1) can overshoot in floating point (0.33 + 0.56 + 0.11).
            if axis_total > 1.0 + 1e-6:
                raise ValueError(f"exclusive_axis_envs needs rel_*_envs to sum to <= 1, got {axis_total}")

    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)
        r = torch.empty(len(env_ids), device=self.device)
        if self.cfg.exclusive_axis_envs:
            # One draw split into disjoint bands, so an env gets at most one axis flag.
            r.uniform_(0.0, 1.0)
            turning_hi = self.cfg.rel_turning_envs
            lateral_hi = turning_hi + self.cfg.rel_lateral_envs
            forward_backward_hi = lateral_hi + self.cfg.rel_forward_backward_envs
            self.is_turning_env[env_ids] = r < turning_hi
            self.is_lateral_env[env_ids] = (r >= turning_hi) & (r < lateral_hi)
            self.is_forward_backward_env[env_ids] = (r >= lateral_hi) & (r < forward_backward_hi)
            return
        self.is_turning_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_turning_envs
        self.is_lateral_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_lateral_envs
        self.is_forward_backward_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_forward_backward_envs

    def _update_command(self):
        super()._update_command()
        # Set the linear velocity of the high turning environments to 0.0 and scale
        # the turning speed
        turning_env_ids = self.is_turning_env.nonzero(as_tuple=False).flatten()
        self.vel_command_b[turning_env_ids, :2] = 0.0
        self.vel_command_b[turning_env_ids, 2] *= self.cfg.speed_scaling_factor
        self.vel_command_b[turning_env_ids, 2] = torch.clamp(
            self.vel_command_b[turning_env_ids, 2],
            min=self.cfg.ranges.ang_vel_z[0],
            max=self.cfg.ranges.ang_vel_z[1],
        )

        # Set the angular velocity and x velocity of the lateral environments to 0.0
        lateral_env_ids = self.is_lateral_env.nonzero(as_tuple=False).flatten()
        self.vel_command_b[lateral_env_ids, 0] = 0.0
        self.vel_command_b[lateral_env_ids, 2] = 0.0
        self.vel_command_b[lateral_env_ids, 1] *= self.cfg.speed_scaling_factor
        self.vel_command_b[lateral_env_ids, 1] = torch.clamp(
            self.vel_command_b[lateral_env_ids, 1],
            min=self.cfg.ranges.lin_vel_y[0],
            max=self.cfg.ranges.lin_vel_y[1],
        )

        # Set the angular velocity and y velocity of the forward/backward environments
        # to 0.0
        forward_backward_env_ids = self.is_forward_backward_env.nonzero(as_tuple=False).flatten()
        self.vel_command_b[forward_backward_env_ids, 1] = 0.0
        self.vel_command_b[forward_backward_env_ids, 2] = 0.0
        self.vel_command_b[forward_backward_env_ids, 0] *= self.cfg.speed_scaling_factor
        self.vel_command_b[forward_backward_env_ids, 0] = torch.clamp(
            self.vel_command_b[forward_backward_env_ids, 0],
            min=self.cfg.ranges.lin_vel_x[0],
            max=self.cfg.ranges.lin_vel_x[1],
        )

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            use_constellation = self._using_constellation_reward()
            self._use_constellation_debug = use_constellation
            if use_constellation:
                self._ensure_constellation_visualizers()
                self.goal_constellation_visualizer.set_visibility(True)
                self.current_constellation_visualizer.set_visibility(True)
                if hasattr(self, "goal_vel_visualizer"):
                    self.goal_vel_visualizer.set_visibility(False)
                    self.current_vel_visualizer.set_visibility(False)
            else:
                self._ensure_arrow_visualizers()
                self.goal_vel_visualizer.set_visibility(True)
                self.current_vel_visualizer.set_visibility(True)
                if hasattr(self, "goal_constellation_visualizer"):
                    self.goal_constellation_visualizer.set_visibility(False)
                    self.current_constellation_visualizer.set_visibility(False)
        else:
            if hasattr(self, "goal_constellation_visualizer"):
                self.goal_constellation_visualizer.set_visibility(False)
                self.current_constellation_visualizer.set_visibility(False)
            if hasattr(self, "goal_vel_visualizer"):
                self.goal_vel_visualizer.set_visibility(False)
                self.current_vel_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return

        use_constellation = getattr(self, "_use_constellation_debug", False) and self._using_constellation_reward()
        if use_constellation:
            params = self._get_constellation_params()
            if params is None:
                return
            current_constellation, target_constellation = compute_velocity_constellations(
                self._env.scene["robot"],
                params["asset_cfg"],
                self.command,
                yaw_asset_cfg=params.get("yaw_asset_cfg"),
                n_points=params["n_points"],
                radius=params["radius"],
            )

            self.goal_constellation_visualizer.visualize(target_constellation.reshape(-1, 3))
            self.current_constellation_visualizer.visualize(current_constellation.reshape(-1, 3))
        else:
            self._ensure_arrow_visualizers()
            base_pos_w = self.robot.data.root_pos_w.clone()
            base_pos_w[:, 2] += 0.5
            vel_des_arrow_scale, vel_des_arrow_quat = self._resolve_xy_velocity_to_arrow(self.command[:, :2])
            vel_arrow_scale, vel_arrow_quat = self._resolve_xy_velocity_to_arrow(self.robot.data.root_lin_vel_b[:, :2])
            self.goal_vel_visualizer.visualize(base_pos_w, vel_des_arrow_quat, vel_des_arrow_scale)
            self.current_vel_visualizer.visualize(base_pos_w, vel_arrow_quat, vel_arrow_scale)

    def _ensure_constellation_visualizers(self):
        if hasattr(self, "goal_constellation_visualizer"):
            return
        goal_cfg = CONSTELLATION_MARKER_CFG.copy()
        goal_cfg.prim_path = "/Visuals/Command/velocity_goal"
        self.goal_constellation_visualizer = VisualizationMarkers(goal_cfg)

        current_cfg = CONSTELLATION_MARKER_CFG.copy()
        current_cfg.prim_path = "/Visuals/Command/velocity_current"
        current_cfg.markers["point"].visual_material.diffuse_color = (0.0, 0.0, 1.0)
        self.current_constellation_visualizer = VisualizationMarkers(current_cfg)

    def _ensure_arrow_visualizers(self):
        if hasattr(self, "goal_vel_visualizer"):
            return
        self.goal_vel_visualizer = VisualizationMarkers(self.cfg.goal_vel_visualizer_cfg)
        self.current_vel_visualizer = VisualizationMarkers(self.cfg.current_vel_visualizer_cfg)

    def _resolve_xy_velocity_to_arrow(self, xy_velocity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        default_scale = self.goal_vel_visualizer.cfg.markers["arrow"].scale  # type: ignore
        return resolve_xy_velocity_to_arrow(
            xy_velocity,
            self.robot.data.root_quat_w.torch,
            default_scale,
            self.device,
            scale_factor=3.0,
        )

    def _using_constellation_reward(self) -> bool:
        rm = getattr(self._env.cfg, "rewards", None)
        return bool(rm and getattr(rm, "constellation", None) is not None)

    def _get_constellation_params(self):
        rm = getattr(self._env, "reward_manager", None)
        if not rm or "constellation" not in getattr(rm, "_term_names", []):
            return None
        return rm._term_cfgs[rm._term_names.index("constellation")].params


@configclass
class UniformWalkCommandCfg(UniformVelocityCommandCfg):
    """Configuration for the walk command generator.

    The walk commands include a subset of environments that only turn
    or move laterally.
    """

    class_type: type = UniformWalkCommand
    rel_turning_envs: float = 0.0
    """The probability of environments that only turn. Defaults to 0.0."""

    rel_lateral_envs: float = 0.0
    """The probability of environments that only move laterally. Defaults to 0.0."""

    rel_forward_backward_envs: float = 0.0
    """
    The probability of environments that only move forward or backward.
    Defaults to 0.0.
    """

    exclusive_axis_envs: bool = False
    """Draw the turning / lateral / forward-backward flags as disjoint shares of one draw instead of
    independently. Independent flags can overlap, and an env with two flags gets a zero command
    (each flag zeroes the axes the other keeps). Requires the three ``rel_*_envs`` to sum to <= 1.
    Defaults to False."""

    speed_scaling_factor: float = 3.0
    """Factor by which to scale high speed movements."""

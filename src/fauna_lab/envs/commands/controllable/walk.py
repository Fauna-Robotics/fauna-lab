# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Portions adapted from Isaac Lab (https://github.com/isaac-sim/IsaacLab):
# the velocity-command debug visualization.
# Copyright (c) 2022-2025, The Isaac Lab Project Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Sub-module with controllable command generators task."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING

import carb
import omni.appwindow
import torch
from isaaclab.assets import Articulation
from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.markers import (
    VisualizationMarkers,
)
from isaaclab.markers.config import (
    BLUE_ARROW_X_MARKER_CFG,
    GREEN_ARROW_X_MARKER_CFG,
)
from isaaclab.utils import configclass

from fauna_lab.envs.commands.keyboard import subscribe_keyboard_events
from fauna_lab.envs.commands.markers import CONSTELLATION_MARKER_CFG
from fauna_lab.envs.commands.vis_utils import resolve_xy_velocity_to_arrow
from fauna_lab.envs.headless import HEADLESS
from fauna_lab.envs.mdp.rewards.common import compute_velocity_constellations


class ControllableWalkCommand(CommandTerm):
    """Keyboard-controllable commands"""

    def __init__(self, cfg: ControllableWalkCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.asset_name]
        self.current_command = torch.zeros((self.num_envs, 3), device=self.device)

        self._input_keyboard_mapping = {
            # Forward
            "NUMPAD_8": [1, 0.0, 0.0],
            "UP": [1.0, 0.0, 0.0],
            "W": [1.0, 0.0, 0.0],
            # Back
            "NUMPAD_2": [-1.0, 0.0, 0.0],
            "DOWN": [-1.0, 0.0, 0.0],
            "S": [-1.0, 0.0, 0.0],
            # Right
            "NUMPAD_6": [0.0, -1.0, 0.0],
            "RIGHT": [0.0, -1.0, 0.0],
            "D": [0.0, -1.0, 0.0],
            # Left
            "NUMPAD_4": [0.0, 1.0, 0.0],
            "LEFT": [0.0, 1.0, 0.0],
            "A": [0.0, 1.0, 0.0],
            # Yaw - positive
            "NUMPAD_7": [0.0, 0.0, 1.0],
            "Q": [0.0, 0.0, 1.0],
            # Yaw - negative
            "NUMPAD_9": [0.0, 0.0, -1.0],
            "E": [0.0, 0.0, -1.0],
        }
        self._input = carb.input.acquire_input_interface()
        self._appwindow = omni.appwindow.get_default_app_window()
        # In headless runs (HEADLESS, the single source of truth) — or if the default
        # app window is otherwise absent (e.g. Xvfb) — there is no keyboard to bind.
        # Interactive keyboard driving is irrelevant to automated / lock-step runs (the
        # policy or an upstream controller supplies the command), so degrade gracefully
        # instead of crashing env construction.
        if HEADLESS or self._appwindow is None:
            self._keyboard = None
            self._sub_keyboard = None
        else:
            self._keyboard = self._appwindow.get_keyboard()
            self._sub_keyboard = subscribe_keyboard_events(self._input, self._keyboard, self._sub_keyboard_event)

        # Mutable velocity scales (adjusted at runtime with +/- keys)
        self._vx_scale = cfg.vx_scale
        self._vy_scale = cfg.vy_scale
        self._wz_scale = cfg.wz_scale
        self._scale_step = 0.1

        if not hasattr(self._env, "physics_paused"):
            self._env.physics_paused = False

        # WASD/QE collide with the Newton viewport's camera nav, so robot drive
        # is gated behind a T-key toggle (off by default).
        self._robot_drive_enabled = False

    @property
    def command(self) -> torch.Tensor:
        """The command tensor. Shape is (num_envs, command_dim)."""
        return self.current_command

    def _update_metrics(self):
        pass

    def _resample_command(self, env_ids: Sequence[int]):
        pass

    def _update_command(self):
        pass

    def _sub_keyboard_event(self, event):
        """Handle keyboard events to update the current command."""
        if not hasattr(event.input, "name"):
            return

        # 'P' toggles physics pause
        if event.input.name == "P" and event.type == carb.input.KeyboardEventType.KEY_PRESS:
            self._env.physics_paused = not self._env.physics_paused
            status = "PAUSED" if self._env.physics_paused else "RESUMED"
            print(f"Physics simulation {status}")
            return

        # Handle robot drive toggle with 'T' key. When disabled, WASD/QE pass
        # through to the viewport's camera nav; when enabled, they drive the
        # robot velocity command.
        if event.input.name == "T" and event.type == carb.input.KeyboardEventType.KEY_PRESS:
            self._robot_drive_enabled = not self._robot_drive_enabled
            mode = "ROBOT DRIVE" if self._robot_drive_enabled else "CAMERA"
            print(f"WASD/QE mode: {mode}")
            if not self._robot_drive_enabled:
                self.current_command.zero_()
            return

        # Handle velocity scale adjustment with +/- keys
        if event.type == carb.input.KeyboardEventType.KEY_PRESS and event.input.name in (
            "NUMPAD_ADD",
            "EQUAL",
        ):
            self._vx_scale += self._scale_step
            self._vy_scale += self._scale_step
            self._wz_scale += self._scale_step
            print(f"Velocity scale: vx={self._vx_scale:.2f} vy={self._vy_scale:.2f} wz={self._wz_scale:.2f}")
            return

        if event.type == carb.input.KeyboardEventType.KEY_PRESS and event.input.name in (
            "NUMPAD_SUBTRACT",
            "MINUS",
        ):
            self._vx_scale = max(0.0, self._vx_scale - self._scale_step)
            self._vy_scale = max(0.0, self._vy_scale - self._scale_step)
            self._wz_scale = max(0.0, self._wz_scale - self._scale_step)
            print(f"Velocity scale: vx={self._vx_scale:.2f} vy={self._vy_scale:.2f} wz={self._wz_scale:.2f}")
            return

        if event.input.name not in self._input_keyboard_mapping:
            if event.input.name == "R":
                self._env.reset()
            return

        # WASD/QE conflict with the viewport camera; route them through only
        # when robot drive is toggled on. Arrow keys and numpad always drive
        # the robot.
        if event.input.name in ("W", "A", "S", "D", "Q", "E") and not self._robot_drive_enabled:
            return

        cmd = torch.tensor(self._input_keyboard_mapping[event.input.name], device=self.device)
        cmd *= torch.tensor(
            [self._vx_scale, self._vy_scale, self._wz_scale],
            device=self.device,
        )
        cmd = cmd.unsqueeze(0).repeat(self.num_envs, 1)

        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            self.current_command += cmd
        elif event.type == carb.input.KeyboardEventType.KEY_RELEASE:
            self.current_command -= cmd

    def handle_newton_key(self, symbol, pkey) -> bool:
        """Dispatch a Newton-viewer key press to the velocity command.

        The Newton renderer only emits press events (no release), so this
        replaces the carb additive/subtractive model with set-semantics: each
        WASD/QE press overwrites that axis's command, Space zeros it.

        Returns True if the symbol was consumed.
        """
        if symbol == pkey.T:
            self._robot_drive_enabled = not self._robot_drive_enabled
            mode = "ROBOT DRIVE" if self._robot_drive_enabled else "CAMERA"
            print(f"WASD/QE mode: {mode}")
            if not self._robot_drive_enabled:
                self.current_command.zero_()
            return True

        if symbol in (pkey.EQUAL, pkey.PLUS, pkey.NUM_ADD):
            self._vx_scale += self._scale_step
            self._vy_scale += self._scale_step
            self._wz_scale += self._scale_step
            print(f"Velocity scale: vx={self._vx_scale:.2f} vy={self._vy_scale:.2f} wz={self._wz_scale:.2f}")
            return True

        if symbol in (pkey.MINUS, pkey.NUM_SUBTRACT):
            self._vx_scale = max(0.0, self._vx_scale - self._scale_step)
            self._vy_scale = max(0.0, self._vy_scale - self._scale_step)
            self._wz_scale = max(0.0, self._wz_scale - self._scale_step)
            print(f"Velocity scale: vx={self._vx_scale:.2f} vy={self._vy_scale:.2f} wz={self._wz_scale:.2f}")
            return True

        if not self._robot_drive_enabled:
            return False

        if symbol == pkey.SPACE:
            self.current_command.zero_()
            return True

        axis_map = {
            pkey.W: (0, +self._vx_scale),
            pkey.S: (0, -self._vx_scale),
            pkey.A: (1, +self._vy_scale),
            pkey.D: (1, -self._vy_scale),
            pkey.Q: (2, +self._wz_scale),
            pkey.E: (2, -self._wz_scale),
        }
        if symbol in axis_map:
            axis, value = axis_map[symbol]
            self.current_command[:, axis] = value
            return True

        return False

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
        # Guard against accessing data when the robot is de-initialized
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
        goal_cfg = GREEN_ARROW_X_MARKER_CFG.copy()
        goal_cfg.prim_path = "/Visuals/Command/velocity_goal"
        goal_cfg.markers["arrow"].scale = (0.5, 0.5, 0.5)
        self.goal_vel_visualizer = VisualizationMarkers(goal_cfg)

        current_cfg = BLUE_ARROW_X_MARKER_CFG.copy()
        current_cfg.prim_path = "/Visuals/Command/velocity_current"
        current_cfg.markers["arrow"].scale = (0.5, 0.5, 0.5)
        self.current_vel_visualizer = VisualizationMarkers(current_cfg)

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
class ControllableWalkCommandCfg(CommandTermCfg):
    """Configuration for the uniform velocity command generator."""

    class_type: type = ControllableWalkCommand

    asset_name: str = "robot"
    """Name of the asset in the environment for which the commands are generated."""

    @configclass
    class Ranges:
        vx: tuple = MISSING
        vy: tuple = MISSING
        wz: tuple = MISSING

    ranges: Ranges = MISSING

    vx_scale: float = 0.8
    """Magnitude of x-velocity command"""

    vy_scale: float = 0.8
    """Magnitude of y-velocity command"""

    wz_scale: float = 1.5
    """Magnitude of y-velocity command"""

    resampling_time_range: tuple[float, float] = (1.0, 1.0)
    """Placeholder to remain compatible with CommandTermCfg. Unused."""

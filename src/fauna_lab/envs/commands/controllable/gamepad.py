# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Portions adapted from Isaac Lab (https://github.com/isaac-sim/IsaacLab):
# the Se3Gamepad device and the velocity-command debug visualization.
# Copyright (c) 2022-2025, The Isaac Lab Project Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Sub-module with controllable gamepad command generators."""

# omni.appwindow is importable only after enable_omni_appwindow(), so the imports after that call follow code.
# ruff: noqa: E402

from __future__ import annotations

import os
import struct
import threading
import weakref
from collections.abc import Sequence
from math import copysign, pi

import carb
import numpy as np
import torch

from fauna_lab.envs._isaacsim_compat import enable_omni_appwindow

enable_omni_appwindow()
import omni.appwindow  # noqa: E402  # Contains handle to keyboard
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
from isaaclab.utils import math as math_utils
from scipy.spatial.transform import Rotation

from fauna_lab.envs.commands.vis_utils import resolve_xy_velocity_to_arrow


class _GamepadWalkCommandBase(CommandTerm):
    """Base class for gamepad-controllable walk commands.

    Handles all gamepad input processing (left stick for velocity,
    right stick for yaw or roll/pitch via R1 modifier, R2 trigger for
    root height) and ToF-based velocity filtering.

    Subclasses define the output command dimension and ordering by
    setting ``_COMMAND_DIM`` and overriding ``_compose_output``.
    """

    _COMMAND_DIM: int  # Set by each concrete subclass

    def __init__(self, cfg: ControllableGamepadWalkCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.asset_name]
        self.current_command = torch.zeros((self.num_envs, self._COMMAND_DIM), device=self.device)

        # Prevent the gamepad from also driving the simulator camera
        carb_settings_iface = carb.settings.get_settings()
        carb_settings_iface.set_bool("/persistent/app/omniverse/gamepadCameraControl", False)

        self.pos_sensitivity = cfg.pos_sensitivity
        self.rot_sensitivity = cfg.rot_sensitivity
        self.dead_zone = cfg.dead_zone
        self.vx_scale = cfg.vx_scale
        self.vy_scale = cfg.vy_scale
        self.wz_scale = cfg.wz_scale
        self.roll_scale = cfg.roll_scale
        self.pitch_scale = cfg.pitch_scale
        self.root_height_scale = cfg.root_height_scale
        self.default_root_height = cfg.default_root_height

        self._input_backend = getattr(cfg, "input_backend", "carb")

        if self._input_backend == "js0":
            # Read /dev/input/js* directly (mode-agnostic). Used for controllers
            # GLFW/carb won't expose because they lack an SDL gamepad mapping
            # (e.g. an 8BitDo controller in D-input mode). A background thread
            # fills self._js_axes/_js_buttons; _update_command consumes them.
            self._init_js0_reader(cfg)
        else:
            self._input = carb.input.acquire_input_interface()
            self._appwindow = omni.appwindow.get_default_app_window()
            self._gamepad = self._appwindow.get_gamepad(0)

            _obj = weakref.proxy(self)
            self._sub_gamepad = self._input.subscribe_to_gamepad_events(
                self._gamepad,
                lambda event, *args, obj=_obj: obj._sub_gamepad_event(event, *args),
            )

        self._create_key_bindings()

        self._close_gripper = False

        # The gamepad emits two values per axis (e.g. left_stick_down and left_stick_up
        # separately), so both directions are buffered and the max is used.
        # Layout: (positive, negative) x (x, y, z, roll, pitch, yaw)
        self._delta_pose_raw = np.zeros([2, 6])

        self._r1_held = False
        self._r2_value = 0.0

        self._additional_callbacks = dict()

        # Slow/stop boxes are expressed in the robot's torso frame
        self.slow_low_box_center = torch.tensor([[cfg.slow_low_box_center]], device=self.device)
        self.slow_low_box_half_size = torch.tensor([[cfg.slow_low_box_half_size]], device=self.device)

        self.stop_low_box_center = torch.tensor([[cfg.stop_low_box_center]], device=self.device)
        self.stop_low_box_half_size = torch.tensor([[cfg.stop_low_box_half_size]], device=self.device)
        self.stop_rotate_low_box_half_size = torch.tensor([[cfg.stop_rotate_low_box_half_size]], device=self.device)

        self.slow_high_box_center = torch.tensor([[cfg.slow_high_box_center]], device=self.device)
        self.slow_high_box_half_size = torch.tensor([[cfg.slow_high_box_half_size]], device=self.device)

        self.stop_high_box_center = torch.tensor([[cfg.stop_high_box_center]], device=self.device)
        self.stop_high_box_half_size = torch.tensor([[cfg.stop_high_box_half_size]], device=self.device)
        self.stop_rotate_high_box_half_size = torch.tensor([[cfg.stop_rotate_high_box_half_size]], device=self.device)

        self.torso_idx = self.robot.find_bodies(".*torso.*")[0][0]

        # Auto-disable ToF filtering if the required scene entities are missing
        if self.cfg.enable_tof_filtering:
            scene_keys = set(env.scene.keys())
            if "front_left_tof" not in scene_keys or "front_right_tof" not in scene_keys:
                carb.log_warn(
                    "ControllableGamepadWalkCommand: 'front_left_tof' and/or 'front_right_tof' not found in scene. "
                    "Disabling ToF filtering. To silence this warning, set enable_tof_filtering=False in the config."
                )
                self.cfg.enable_tof_filtering = False

        self.positive_rotate_quat_torso = math_utils.quat_from_euler_xyz(
            torch.zeros(1, device=self.device),
            torch.zeros(1, device=self.device),
            self.cfg.rotate_stop_zone * torch.ones(1, device=self.device),
        )
        self.negative_rotate_quat_torso = math_utils.quat_from_euler_xyz(
            torch.zeros(1, device=self.device),
            torch.zeros(1, device=self.device),
            -self.cfg.rotate_stop_zone * torch.ones(1, device=self.device),
        )

    def _compose_output(self, vx: float, vy: float, wz: float, roll: float, pitch: float, root_height: float):
        """Compose ``self.current_command`` from the computed gamepad values.

        Subclasses override this to select the appropriate dimensions and ordering.
        """
        raise NotImplementedError

    @property
    def command(self) -> torch.Tensor:
        """The command tensor. Shape is (num_envs, _COMMAND_DIM)."""
        if not self.cfg.enable_tof_filtering:
            return self.current_command

        front_left_tof_ray_hits_w = self._env.scene["front_left_tof"].data.ray_hits_w.torch
        front_right_tof_ray_hits_w = self._env.scene["front_right_tof"].data.ray_hits_w.torch

        # torso frame in world: T_world_torso
        torso_pos_w = self.robot.data.body_pos_w[:, self.torso_idx, :]
        torso_quat_w = self.robot.data.body_quat_w[:, self.torso_idx, :]

        # compute the transform from world to torso frame: T_torso_world
        w_pos_torso, w_quat_torso = math_utils.subtract_frame_transforms(torso_pos_w, torso_quat_w)

        # tof pointcloud in torso frame: p_torso = T_torso_world @ p_world
        front_left_tof_ray_hits_torso = math_utils.transform_points(
            front_left_tof_ray_hits_w, w_pos_torso, w_quat_torso
        )
        front_right_tof_ray_hits_torso = math_utils.transform_points(
            front_right_tof_ray_hits_w, w_pos_torso, w_quat_torso
        )
        front_tof_ray_hits_torso = torch.concatenate(
            [front_left_tof_ray_hits_torso, front_right_tof_ray_hits_torso], dim=1
        )

        # also compute the pointcloud with additional rotation to check for rotation stop condition
        front_tof_ray_hits_positive_rotate = math_utils.transform_points(
            front_tof_ray_hits_torso, torch.zeros_like(w_pos_torso), self.positive_rotate_quat_torso
        )
        front_tof_ray_hits_negative_rotate = math_utils.transform_points(
            front_tof_ray_hits_torso, torch.zeros_like(w_pos_torso), self.negative_rotate_quat_torso
        )

        # check if any point in the pointcloud falls inside the stop box
        inside_front_stop_box = self._any_point_in_low_or_high_box(
            front_tof_ray_hits_torso,
            self.stop_low_box_center,
            self.stop_low_box_half_size,
            self.stop_high_box_center,
            self.stop_high_box_half_size,
        )

        if inside_front_stop_box:
            self.current_command[0, 0] = min(self.current_command[0, 0], 0.0)
        else:
            # check if any point in the pointcloud falls inside the slow box. If so, scale down the command
            inside_front_slow_box = self._any_point_in_low_or_high_box(
                front_tof_ray_hits_torso,
                self.slow_low_box_center,
                self.slow_low_box_half_size,
                self.slow_high_box_center,
                self.slow_high_box_half_size,
            )
            if inside_front_slow_box:
                self.current_command[0, 0] = min(self.current_command[0, 0], self.cfg.slow_max_vx)
                self.current_command[0, 2] = min(
                    max(self.current_command[0, 2], self.cfg.slow_min_wz), self.cfg.slow_max_wz
                )

        # check if any point with additional rotation falls inside the stop box; scale down rotation
        inside_front_positive_rotate_stop_box = self._any_point_in_low_or_high_box(
            front_tof_ray_hits_positive_rotate,
            self.stop_low_box_center,
            self.stop_rotate_low_box_half_size,
            self.stop_high_box_center,
            self.stop_rotate_high_box_half_size,
        )
        if inside_front_positive_rotate_stop_box:
            self.current_command[0, 2] = max(self.current_command[0, 2], 0.0)

        inside_front_negative_rotate_stop_box = self._any_point_in_low_or_high_box(
            front_tof_ray_hits_negative_rotate,
            self.stop_low_box_center,
            self.stop_rotate_low_box_half_size,
            self.stop_high_box_center,
            self.stop_rotate_high_box_half_size,
        )
        if inside_front_negative_rotate_stop_box:
            self.current_command[0, 2] = min(self.current_command[0, 2], 0.0)

        return self.current_command

    def _any_point_in_box(self, points: torch.Tensor, box_center: torch.Tensor, box_half_size: torch.Tensor) -> bool:
        """Whether any point is inside an axis-aligned box.

        points: (num_envs, num_points, 3); box_center/box_half_size: (3,).
        """
        return torch.any(torch.all(torch.abs(points - box_center) <= box_half_size, dim=-1), dim=-1).item()

    def _any_point_in_low_or_high_box(
        self,
        points: torch.Tensor,
        low_box_center: torch.Tensor,
        low_box_half_size: torch.Tensor,
        high_box_center: torch.Tensor,
        high_box_half_size: torch.Tensor,
    ) -> bool:
        """Whether any point is inside either box; checks low box first, short-circuiting."""
        if self._any_point_in_box(points, low_box_center, low_box_half_size):
            return True
        return self._any_point_in_box(points, high_box_center, high_box_half_size)

    def _update_metrics(self):
        pass

    def _resample_command(self, env_ids: Sequence[int]):
        pass

    def _update_command(self):
        # carb delivers input via async event callbacks; the js0 backend polls
        # the latest stick/button state once per step here (on the main thread).
        if getattr(self, "_input_backend", "carb") == "js0":
            self._apply_js0_state()
            self._recompute_and_compose()

    def _sub_gamepad_event(self, event):
        """Handle a gamepad input event.

        Reference:
            https://docs.omniverse.nvidia.com/dev-guide/latest/programmer_ref/input-devices/gamepad.html
        """
        cur_val = event.value
        if abs(cur_val) < self.dead_zone:
            cur_val = 0

        # -- R1 (right shoulder) modifier: switches right stick to roll/pitch
        if event.input == carb.input.GamepadInput.RIGHT_SHOULDER:
            was_held = self._r1_held
            self._r1_held = cur_val > 0.5
            if was_held != self._r1_held:
                # Clear all right-stick-controlled axes on modifier state change
                self._delta_pose_raw[:, 2] = 0  # z
                self._delta_pose_raw[:, 3] = 0  # roll
                self._delta_pose_raw[:, 4] = 0  # pitch
                self._delta_pose_raw[:, 5] = 0  # yaw

        # -- R2 (right trigger) for root height
        if event.input == carb.input.GamepadInput.RIGHT_TRIGGER:
            self._r2_value = cur_val

        if event.input == carb.input.GamepadInput.X and cur_val > 0.5:
            self._close_gripper = not self._close_gripper

        # -- left stick (always locomotion)
        if event.input in self._INPUT_STICK_VALUE_MAPPING:
            direction, axis, value = self._INPUT_STICK_VALUE_MAPPING[event.input]
            self._delta_pose_raw[direction, axis] = value * cur_val

        # -- right stick (R1 held: roll/pitch, otherwise: yaw/z)
        if event.input in self._RIGHT_STICK_INPUTS:
            mapping = self._RIGHT_STICK_R1_MAPPING if self._r1_held else self._RIGHT_STICK_DEFAULT_MAPPING
            direction, axis, value = mapping[event.input]
            self._delta_pose_raw[direction, axis] = value * cur_val

        # -- dpad (4 arrow buttons on the console)
        if event.input in self._INPUT_DPAD_VALUE_MAPPING:
            direction, axis, value = self._INPUT_DPAD_VALUE_MAPPING[event.input]

            if cur_val > 0.5:
                self._delta_pose_raw[direction, axis] = value
                self._delta_pose_raw[1 - direction, axis] = 0
            else:
                self._delta_pose_raw[:, axis] = 0

        if event.input in self._additional_callbacks:
            self._additional_callbacks[event.input]()

        self._recompute_and_compose()

    def _recompute_and_compose(self):
        """Resolve the buffered stick/button state into the output command.

        Shared by the carb event handler and the js0 polling path.
        """
        delta_pos = self._resolve_command_buffer(self._delta_pose_raw[:, :3])
        delta_rot = self._resolve_command_buffer(self._delta_pose_raw[:, 3:])
        rot_vec = Rotation.from_euler("XYZ", delta_rot).as_rotvec()

        vx = self.vx_scale * delta_pos[0]
        vy = -self.vy_scale * delta_pos[1]
        w = -copysign(1, vx) * self.wz_scale * rot_vec[-1]

        # Roll and pitch from resolved rotation axes (active when R1 held)
        roll = self.roll_scale * delta_rot[0]
        pitch = self.pitch_scale * delta_rot[1]

        # Root height from R2 trigger (no press = default, full press = lowered)
        root_height = self.default_root_height - self.root_height_scale * self._r2_value

        self._compose_output(vx, vy, w, roll, pitch, root_height)

    # -- js0 (Linux joystick) backend ---------------------------------------

    @staticmethod
    def _find_js_device() -> str | None:
        for i in range(8):
            path = f"/dev/input/js{i}"
            if os.path.exists(path):
                return path
        return None

    def _init_js0_reader(self, cfg) -> None:
        """Start the background thread that reads the Linux joystick device."""
        self._js_lock = threading.Lock()
        self._js_axes: dict[int, float] = {}
        self._js_buttons: dict[int, int] = {}
        self._js_x_prev = False
        self._js_running = True
        device = cfg.js_device or self._find_js_device()
        if device is None:
            carb.log_error(
                "ControllableGamepadWalkCommand(js0): no /dev/input/js* device found; "
                "the gamepad will not drive the robot."
            )
            self._js_thread = None
            return
        carb.log_info(f"ControllableGamepadWalkCommand(js0): reading {device}")
        print(f"[gamepad-js0] reading joystick device {device}", flush=True)
        self._js_thread = threading.Thread(target=self._js_read_loop, args=(device,), daemon=True)
        self._js_thread.start()

    def _js_read_loop(self, device: str) -> None:
        """Background thread: decode ``struct js_event`` into axis/button state."""
        fmt = "IhBB"  # __u32 time, __s16 value, __u8 type, __u8 number
        size = struct.calcsize(fmt)
        js_event_button = 0x01
        js_event_axis = 0x02
        js_event_init = 0x80
        try:
            with open(device, "rb", buffering=0) as f:
                while self._js_running:
                    data = f.read(size)
                    if not data or len(data) < size:
                        break
                    _t, value, evt_type, number = struct.unpack(fmt, data)
                    base = evt_type & ~js_event_init
                    with self._js_lock:
                        if base == js_event_axis:
                            self._js_axes[number] = max(-1.0, min(1.0, value / 32767.0))
                        elif base == js_event_button:
                            self._js_buttons[number] = value
        except OSError as e:
            carb.log_warn(f"ControllableGamepadWalkCommand(js0): device read error: {e}")
        finally:
            # Controller disconnected or asleep: zero inputs so the robot stops
            # rather than latching the last command.
            with self._js_lock:
                self._js_axes = {}
                self._js_buttons = {}

    def _apply_js0_state(self) -> None:
        """Map the latest js0 axis/button state into ``self._delta_pose_raw``.

        Mirrors the carb ``_create_key_bindings`` layout so the downstream
        velocity math in ``_recompute_and_compose`` is identical for both
        backends.
        """
        with self._js_lock:
            axes = dict(self._js_axes)
            buttons = dict(self._js_buttons)

        def ax(idx: int) -> float:
            v = axes.get(idx, 0.0)
            return 0.0 if abs(v) < self.dead_zone else v

        cfg = self.cfg

        # -- optional buttons --
        if cfg.js_r1_button is not None:
            held = buttons.get(cfg.js_r1_button, 0) > 0
            if held != self._r1_held:
                # Clear right-stick-controlled axes on modifier state change.
                self._delta_pose_raw[:, 2] = 0  # z
                self._delta_pose_raw[:, 3] = 0  # roll
                self._delta_pose_raw[:, 4] = 0  # pitch
                self._delta_pose_raw[:, 5] = 0  # yaw
            self._r1_held = held
        if cfg.js_x_button is not None:
            pressed = buttons.get(cfg.js_x_button, 0) > 0
            if pressed and not self._js_x_prev:
                self._close_gripper = not self._close_gripper
            self._js_x_prev = pressed
        if cfg.js_r2_axis is not None:
            # Trigger axes typically rest negative and swing positive when pressed.
            self._r2_value = max(0.0, ax(cfg.js_r2_axis))

        # -- left stick: locomotion (x forward, y lateral) --
        lx = ax(cfg.js_left_x_axis)
        ly = ax(cfg.js_left_y_axis)
        ps = self.pos_sensitivity
        self._delta_pose_raw[0, 0] = ps * max(-ly, 0.0)  # forward (stick up = negative)
        self._delta_pose_raw[1, 0] = ps * max(ly, 0.0)  # backward
        self._delta_pose_raw[0, 1] = ps * max(lx, 0.0)  # right
        self._delta_pose_raw[1, 1] = ps * max(-lx, 0.0)  # left

        # -- right stick: yaw/z (default) or roll/pitch (R1 held) --
        rx = ax(cfg.js_right_x_axis)
        ry = ax(cfg.js_right_y_axis)
        if self._r1_held:
            self._delta_pose_raw[1, 4] = max(-ry, 0.0)  # pitch -
            self._delta_pose_raw[0, 4] = max(ry, 0.0)  # pitch +
            self._delta_pose_raw[1, 3] = max(rx, 0.0)  # roll -
            self._delta_pose_raw[0, 3] = max(-rx, 0.0)  # roll +
            self._delta_pose_raw[:, 2] = 0
            self._delta_pose_raw[:, 5] = 0
        else:
            rs = self.rot_sensitivity
            self._delta_pose_raw[0, 2] = ps * max(-ry, 0.0)  # z up
            self._delta_pose_raw[1, 2] = ps * max(ry, 0.0)  # z down
            self._delta_pose_raw[0, 5] = rs * max(rx, 0.0)  # yaw right
            self._delta_pose_raw[1, 5] = rs * max(-rx, 0.0)  # yaw left
            self._delta_pose_raw[:, 3] = 0
            self._delta_pose_raw[:, 4] = 0

    def _create_key_bindings(self):
        """Creates default key binding."""
        # map gamepad input to the element in self._delta_pose_raw
        #   the first index is the direction (0: positive, 1: negative)
        #   the second index is the axis (0: x, 1: y, 2: z, 3: roll, 4: pitch, 5: yaw)
        #   the third index is the sensitivity of the command

        # Left stick: always locomotion (vx, vy)
        self._INPUT_STICK_VALUE_MAPPING = {
            carb.input.GamepadInput.LEFT_STICK_UP: (0, 0, self.pos_sensitivity),
            carb.input.GamepadInput.LEFT_STICK_DOWN: (1, 0, self.pos_sensitivity),
            carb.input.GamepadInput.LEFT_STICK_RIGHT: (0, 1, self.pos_sensitivity),
            carb.input.GamepadInput.LEFT_STICK_LEFT: (1, 1, self.pos_sensitivity),
        }

        # Right stick inputs (handled dynamically based on R1 state)
        self._RIGHT_STICK_INPUTS = {
            carb.input.GamepadInput.RIGHT_STICK_UP,
            carb.input.GamepadInput.RIGHT_STICK_DOWN,
            carb.input.GamepadInput.RIGHT_STICK_RIGHT,
            carb.input.GamepadInput.RIGHT_STICK_LEFT,
        }

        # Right stick default: z (up/down) and yaw (left/right)
        self._RIGHT_STICK_DEFAULT_MAPPING = {
            carb.input.GamepadInput.RIGHT_STICK_UP: (0, 2, self.pos_sensitivity),
            carb.input.GamepadInput.RIGHT_STICK_DOWN: (1, 2, self.pos_sensitivity),
            carb.input.GamepadInput.RIGHT_STICK_RIGHT: (0, 5, self.rot_sensitivity),
            carb.input.GamepadInput.RIGHT_STICK_LEFT: (1, 5, self.rot_sensitivity),
        }

        # Right stick with R1 held: pitch (up/down) and roll (left/right)
        # Sensitivity is 1.0 here because scaling is applied via roll_scale/pitch_scale
        self._RIGHT_STICK_R1_MAPPING = {
            carb.input.GamepadInput.RIGHT_STICK_UP: (1, 4, 1.0),  # pitch -
            carb.input.GamepadInput.RIGHT_STICK_DOWN: (0, 4, 1.0),  # pitch +
            carb.input.GamepadInput.RIGHT_STICK_RIGHT: (1, 3, 1.0),  # roll -
            carb.input.GamepadInput.RIGHT_STICK_LEFT: (0, 3, 1.0),  # roll +
        }

        self._INPUT_DPAD_VALUE_MAPPING = {
            carb.input.GamepadInput.DPAD_UP: (1, 4, self.rot_sensitivity * 0.8),
            carb.input.GamepadInput.DPAD_DOWN: (0, 4, self.rot_sensitivity * 0.8),
            carb.input.GamepadInput.DPAD_RIGHT: (1, 3, self.rot_sensitivity * 0.8),
            carb.input.GamepadInput.DPAD_LEFT: (0, 3, self.rot_sensitivity * 0.8),
        }

    def _resolve_command_buffer(self, raw_command: np.ndarray) -> np.ndarray:
        """Resolves the command buffer.

        Args:
            raw_command: The raw command from the gamepad. Shape is (2, 3)
                This is a 2D array since gamepad dpad/stick returns two values
                corresponding to the positive and negative direction. The first
                index is the direction (0: positive, 1: negative) and the second
                index is value (absolute) of the command.

        Returns:
            Resolved command. Shape is (3,)
        """
        # compare the positive and negative value decide the sign of the value
        #   if the positive value is larger, the sign is positive (i.e. False, 0)
        #   if the negative value is larger, the sign is positive (i.e. True, 1)
        delta_command_sign = raw_command[1, :] > raw_command[0, :]

        delta_command = raw_command.max(axis=0)

        # apply the sign
        #  if the sign is positive, the value is already positive.
        #  if the sign is negative, the value is negative after applying the sign.
        delta_command[delta_command_sign] *= -1

        return delta_command

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "base_vel_goal_visualizer"):
                marker_cfg = GREEN_ARROW_X_MARKER_CFG.copy()  # type: ignore
                marker_cfg.prim_path = "/Visuals/Command/velocity_goal"
                marker_cfg.markers["arrow"].scale = (0.5, 0.5, 0.5)
                self.base_vel_goal_visualizer = VisualizationMarkers(marker_cfg)
                marker_cfg = BLUE_ARROW_X_MARKER_CFG.copy()  # type: ignore
                marker_cfg.prim_path = "/Visuals/Command/velocity_current"
                marker_cfg.markers["arrow"].scale = (0.5, 0.5, 0.5)
                self.base_vel_visualizer = VisualizationMarkers(marker_cfg)
            self.base_vel_goal_visualizer.set_visibility(True)
            self.base_vel_visualizer.set_visibility(True)
        else:
            if hasattr(self, "base_vel_goal_visualizer"):
                self.base_vel_goal_visualizer.set_visibility(False)
                self.base_vel_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        # Guard against accessing data when the robot is de-initialized (e.g. shutdown)
        if not self.robot.is_initialized:
            return
        base_pos_w = self.robot.data.root_pos_w.clone()
        base_pos_w[:, 2] += 0.5
        vel_des_arrow_scale, vel_des_arrow_quat = self._resolve_xy_velocity_to_arrow(self.command[:, :2])
        vel_arrow_scale, vel_arrow_quat = self._resolve_xy_velocity_to_arrow(self.robot.data.root_lin_vel_b[:, :2])
        self.base_vel_goal_visualizer.visualize(base_pos_w, vel_des_arrow_quat, vel_des_arrow_scale)
        self.base_vel_visualizer.visualize(base_pos_w, vel_arrow_quat, vel_arrow_scale)

    def _resolve_xy_velocity_to_arrow(self, xy_velocity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Converts the XY base velocity command to arrow direction rotation."""
        default_scale = self.base_vel_goal_visualizer.cfg.markers["arrow"].scale  # type: ignore
        return resolve_xy_velocity_to_arrow(
            xy_velocity,
            self.robot.data.root_quat_w.torch,
            default_scale,
            self.device,
            scale_factor=3.0,
        )


class ControllableGamepadWalkCommand(_GamepadWalkCommandBase):
    """3D gamepad walk command: ``[vx, vy, wz]``.

    Use with ``base_velocity`` for the compliant walk policy.
    """

    _COMMAND_DIM = 3

    def _compose_output(self, vx, vy, wz, roll, pitch, root_height):
        self.current_command = torch.tensor([[vx, vy, wz]], dtype=torch.float32)


@configclass
class ControllableGamepadWalkCommandCfg(CommandTermCfg):
    """Configuration for the 3D gamepad walk command ``[vx, vy, wz]``."""

    class_type: type = ControllableGamepadWalkCommand

    asset_name: str = "robot"
    """Name of the asset in the environment for which the commands are generated."""

    vx_scale: float = 0.8
    """Magnitude of x-velocity command"""

    vy_scale: float = 0.8
    """Magnitude of y-velocity command"""

    wz_scale: float = 1.5
    """Magnitude of yaw velocity command"""

    roll_scale: float = 0.1
    """Magnitude of roll command (rad) at full R1+right stick deflection."""

    pitch_scale: float = 0.1
    """Magnitude of pitch command (rad) at full R1+right stick deflection."""

    root_height_scale: float = 0.4
    """Height reduction (m) at full R2 press. Root height = default - scale * R2."""

    default_root_height: float = 0.6
    """Root height (m) when R2 is not pressed."""

    pos_sensitivity: float = 1.0
    """Sensitivity for positional (translation) stick inputs."""

    rot_sensitivity: float = 1.6
    """Sensitivity for rotational stick inputs."""

    dead_zone: float = 0.01
    """Minimum stick deflection to register as input."""

    # -- Input backend selection --

    input_backend: str = "carb"
    """Gamepad input source. ``"carb"`` (default) reads through Omniverse/GLFW,
    which only exposes controllers that have a built-in SDL gamepad mapping.
    ``"js0"`` reads ``/dev/input/js*`` directly (mode-agnostic) -- use it for
    controllers GLFW refuses to map, e.g. an 8BitDo pad in D-input mode."""

    js_device: str | None = None
    """Joystick device path for the ``"js0"`` backend; auto-detected (first of
    ``/dev/input/js0..7``) when ``None``."""

    # Defaults are the verified 8BitDo Ultimate 2C (2.4G dongle) layout, which
    # the kernel exposes as the standard xpad axis map:
    #   0 left-X, 1 left-Y, 2 left-trigger, 3 right-X, 4 right-Y, 5 right-trigger.

    js_left_x_axis: int = 0
    """js axis index for left-stick X (lateral)."""

    js_left_y_axis: int = 1
    """js axis index for left-stick Y (forward; stick-up reads negative)."""

    js_right_x_axis: int = 3
    """js axis index for right-stick X (yaw)."""

    js_right_y_axis: int = 4
    """js axis index for right-stick Y (z, or pitch when R1 held)."""

    js_r1_button: int | None = None
    """Optional js button index for the R1 modifier (right stick -> roll/pitch).
    ``None`` disables it."""

    js_x_button: int | None = None
    """Optional js button index toggling the gripper. ``None`` disables it."""

    js_r2_axis: int | None = 5
    """js axis index for the R2 trigger (root height); rests negative, swings
    positive when pressed. Only affects the height-capable command; ignored by
    the 3D ``[vx, vy, wz]`` command. Set ``None`` to disable."""

    enable_tof_filtering: bool = True
    """Enable ToF-based velocity filtering to slow/stop when obstacles are detected."""

    resampling_time_range: tuple[float, float] = (1.0, 1.0)
    """Placeholder to remain compatible with CommandTermCfg. Unused."""

    # -- ToF filtering parameters --

    slow_max_vx: float = 0.4
    """Maximum forward velocity (m/s) when an obstacle is in the slow zone."""

    slow_min_wz: float = -1.0
    """Minimum yaw rate (rad/s) when an obstacle is in the slow zone."""

    slow_max_wz: float = 1.0
    """Maximum yaw rate (rad/s) when an obstacle is in the slow zone."""

    rotate_stop_zone: float = pi / 12
    """Yaw angle (rad) used to project the pointcloud for rotation stop checks."""

    # -- Slow/stop box geometry in the robot's torso frame (x, y, z) --
    # "Low" boxes cover the leg region, "high" boxes cover the upper body region.
    # "Slow" boxes trigger velocity clamping, "stop" boxes halt forward motion entirely.
    # "Rotate" variants use narrower half-sizes for rotation-specific stop checks.

    slow_low_box_center: tuple[float, float, float] = (0.6, 0.0, -0.34)
    """Center of the low slow box (leg region)."""

    slow_low_box_half_size: tuple[float, float, float] = (0.5, 0.175, 0.15)
    """Half-extents of the low slow box."""

    stop_low_box_center: tuple[float, float, float] = (0.0, 0.0, -0.34)
    """Center of the low stop box (leg region)."""

    stop_low_box_half_size: tuple[float, float, float] = (0.18, 0.175, 0.15)
    """Half-extents of the low stop box."""

    stop_rotate_low_box_half_size: tuple[float, float, float] = (0.1, 0.175, 0.15)
    """Half-extents of the low stop box used for rotation stop checks."""

    slow_high_box_center: tuple[float, float, float] = (0.6, 0.0, 0.135)
    """Center of the high slow box (upper body region)."""

    slow_high_box_half_size: tuple[float, float, float] = (0.5, 0.25, 0.35)
    """Half-extents of the high slow box."""

    stop_high_box_center: tuple[float, float, float] = (0.0, 0.0, 0.135)
    """Center of the high stop box (upper body region)."""

    stop_high_box_half_size: tuple[float, float, float] = (0.18, 0.25, 0.35)
    """Half-extents of the high stop box."""

    stop_rotate_high_box_half_size: tuple[float, float, float] = (0.1, 0.25, 0.35)
    """Half-extents of the high stop box used for rotation stop checks."""

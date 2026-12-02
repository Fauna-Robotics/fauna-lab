# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


# Further curriculum state for checkpoints. Code that has some registers an object here with
# ``capture(base_env, state)``, which adds entries to the ``state`` dict, and
# ``apply(base_env, state)``, which restores them; both run after the entries above.
CURRICULUM_STATE_EXTENSIONS: list = []


def _get_base_env(env: Any) -> Any:
    """Return the underlying env if wrapped."""
    return getattr(env, "unwrapped", env)


def _to_device(value: torch.Tensor | None, device: str, dtype: torch.dtype | None = None) -> torch.Tensor | None:
    if value is None:
        return None
    tensor = torch.as_tensor(value, device=device)
    if dtype is not None:
        tensor = tensor.to(dtype=dtype)
    return tensor


def capture_curriculum_state(env: ManagerBasedEnv | Any) -> dict[str, Any]:
    """
    Capture curriculum-relevant state from an env or wrapper.

    The returned dict is designed to be serializable in checkpoints and contains enough
    information to restore curriculum progression after a restart.
    """
    base_env = _get_base_env(env)
    state: dict[str, Any] = {}

    if hasattr(base_env, "common_step_counter"):
        state["common_step_counter"] = int(base_env.common_step_counter)
    if hasattr(base_env, "_sim_step_counter"):
        state["sim_step_counter"] = int(base_env._sim_step_counter)

    terrain = getattr(getattr(base_env, "scene", None), "terrain", None)
    if terrain is not None and hasattr(terrain, "terrain_levels"):
        state["terrain"] = {
            "terrain_levels": copy.deepcopy(torch.as_tensor(terrain.terrain_levels).cpu()),
            "terrain_types": copy.deepcopy(torch.as_tensor(terrain.terrain_types).cpu()),
            "env_origins": copy.deepcopy(torch.as_tensor(terrain.env_origins).cpu()),
        }

    command_manager = getattr(base_env, "command_manager", None)
    if command_manager is not None and hasattr(command_manager, "cfg"):
        base_velocity = getattr(command_manager.cfg, "base_velocity", None)
        if base_velocity is not None and hasattr(base_velocity, "ranges"):
            ranges = base_velocity.ranges
            if hasattr(ranges, "lin_vel_x"):
                state["command_ranges"] = {
                    "lin_vel_x": list(ranges.lin_vel_x),
                    "lin_vel_y": list(ranges.lin_vel_y),
                    "ang_vel_z": list(ranges.ang_vel_z),
                }

    action_manager = getattr(base_env, "action_manager", None)
    if action_manager is not None and hasattr(action_manager, "_terms"):
        joint_pos_term = action_manager._terms.get("joint_pos")
        if joint_pos_term is not None and hasattr(joint_pos_term, "cfg"):
            noise_groups = getattr(joint_pos_term.cfg, "noise_groups", None)
            if noise_groups is not None:
                state["joint_pos_noise_proportions"] = [float(group.proportion_envs) for group in noise_groups]

    for extension in CURRICULUM_STATE_EXTENSIONS:
        extension.capture(base_env, state)
    return state


def apply_curriculum_state(env: ManagerBasedEnv | Any, state: dict[str, Any] | None) -> None:
    """
    Restore curriculum-relevant state onto an env or wrapper.

    Missing fields are ignored so older checkpoints continue to load.
    """
    if not state:
        return

    base_env = _get_base_env(env)
    device = getattr(base_env, "device", "cpu")

    if "common_step_counter" in state and hasattr(base_env, "common_step_counter"):
        base_env.common_step_counter = int(state["common_step_counter"])
    if "sim_step_counter" in state and hasattr(base_env, "_sim_step_counter"):
        base_env._sim_step_counter = int(state["sim_step_counter"])
    elif "common_step_counter" in state and hasattr(base_env, "_sim_step_counter") and hasattr(base_env, "cfg"):
        # Keep sim counter consistent with env steps when only common steps are saved.
        base_env._sim_step_counter = int(state["common_step_counter"]) * int(getattr(base_env.cfg, "decimation", 1))

    # Run curriculum manager once with updated counters to refresh derived terms.
    curriculum_manager = getattr(base_env, "curriculum_manager", None)
    if curriculum_manager is not None and hasattr(curriculum_manager, "compute"):
        curriculum_manager.compute(env_ids=slice(None))

    terrain_state = state.get("terrain")
    terrain = getattr(getattr(base_env, "scene", None), "terrain", None)
    if terrain_state and terrain is not None:
        num_envs = getattr(base_env, "num_envs", None)
        saved_origins = terrain_state.get("env_origins")
        saved_levels = terrain_state.get("terrain_levels")
        saved_num_envs = saved_origins.shape[0] if saved_origins is not None else None

        # Only restore per-env terrain state when num_envs matches the checkpoint.
        # When num_envs differs, the terrain has been regenerated with correct origins
        # for the new count, so we keep those and skip curriculum level restoration.
        if num_envs is not None and saved_num_envs is not None and saved_num_envs != num_envs:
            print(
                f"[curriculum_state] Skipping terrain state restoration: checkpoint has"
                f" {saved_num_envs} envs but current env has {num_envs}."
            )
        else:
            terrain_levels_attr = getattr(terrain, "terrain_levels", None)
            terrain_types_attr = getattr(terrain, "terrain_types", None)
            terrain.terrain_levels = _to_device(
                saved_levels,
                device,
                terrain_levels_attr.dtype if terrain_levels_attr is not None else None,
            )
            terrain.terrain_types = _to_device(
                terrain_state.get("terrain_types"),
                device,
                terrain_types_attr.dtype if terrain_types_attr is not None else None,
            )
            env_origins = _to_device(saved_origins, device, torch.float32)
            if env_origins is not None:
                terrain.env_origins = env_origins

    command_ranges = state.get("command_ranges")
    command_manager = getattr(base_env, "command_manager", None)
    if command_ranges and command_manager is not None and hasattr(command_manager, "cfg"):
        base_velocity = getattr(command_manager.cfg, "base_velocity", None)
        if base_velocity is not None and hasattr(base_velocity, "ranges"):
            for key in ("lin_vel_x", "lin_vel_y", "ang_vel_z"):
                if key in command_ranges and hasattr(base_velocity.ranges, key):
                    setattr(base_velocity.ranges, key, list(command_ranges[key]))

    joint_pos_noise = state.get("joint_pos_noise_proportions")
    action_manager = getattr(base_env, "action_manager", None)
    if joint_pos_noise and action_manager is not None and hasattr(action_manager, "_terms"):
        joint_pos_term = action_manager._terms.get("joint_pos")
        if joint_pos_term is not None and hasattr(joint_pos_term, "cfg"):
            noise_groups = getattr(joint_pos_term.cfg, "noise_groups", None)
            if noise_groups is not None:
                for group, proportion in zip(noise_groups, joint_pos_noise, strict=False):
                    group.proportion_envs = float(proportion)
                if hasattr(joint_pos_term, "initialize_noise_models"):
                    joint_pos_term.initialize_noise_models(base_env)

    for extension in CURRICULUM_STATE_EXTENSIONS:
        extension.apply(base_env, state)

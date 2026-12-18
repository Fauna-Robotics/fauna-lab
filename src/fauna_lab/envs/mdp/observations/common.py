# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Common observation utilities, constants, and factory functions."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import isaaclab.utils.math as math_utils
import torch
from isaaclab.managers import SceneEntityCfg

# Capture-safe drop-in for isaaclab.utils.DelayBuffer: its CircularBuffer.append does a
# per-step host sync (`if torch.any(is_first_push)`) and a `torch.roll` realloc, both of
# which break CUDA-graph capture of the observation managers. Numerically identical; see
# fauna_lab.envs.utils.capture_safe_delay_buffer.
from fauna_lab.envs.utils.capture_safe_delay_buffer import CaptureSafeDelayBuffer as DelayBuffer

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


# Isaac Lab 3's ImuData carries no orientation (accelerometer + gyro only). The scene's "imu" is
# attached to the robot's torso, so imu_orientation reads the host body's world quaternion from
# the robot articulation.
ROBOT_TORSO_BODY_NAME = "torso_link"


IMU = SceneEntityCfg("imu")


ROBOT = SceneEntityCfg("robot")


def imu_orientation(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return the IMU sensor frame's world orientation quaternion (XYZW).

    Composes the IMU's configured offset rotation onto the host body's world
    quaternion so the result matches v2 PhysX's ``imu.data.quat_w`` (which was
    site-frame, offset-applied). This must agree with ``imu.data.ang_vel_b``
    which is already expressed in the IMU site frame -- otherwise downstream
    ``projected_gravity`` and ``base_ang_vel`` observations live in different
    frames and policies trained on the v2 stack mis-interpret the world.
    """
    robot = env.scene["robot"]
    body_idx = robot.body_names.index(ROBOT_TORSO_BODY_NAME)
    quat = robot.data.body_link_quat_w[:, body_idx]
    if hasattr(quat, "torch"):
        quat = quat.torch

    imu = env.scene[asset_cfg.name]
    offset_quat = _device_constant(tuple(imu.cfg.offset.rot), quat.device, quat.dtype)  # XYZW, host body frame
    return math_utils.quat_mul(quat, offset_quat.expand_as(quat))


@functools.lru_cache(maxsize=64)
def _device_constant(values: tuple[float, ...], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """``values`` as a tensor on ``device``, built once per distinct value.

    Observation terms run every step, and a ``torch.tensor`` built from host values each call is a
    host-to-device copy that also cannot be captured in a CUDA graph. Keying on the values keeps
    the result live: a changed IMU offset gets its own tensor. Callers must not modify it in place.
    """
    return torch.tensor(values, device=device, dtype=dtype)


def imu_projected_gravity(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = IMU):
    """Direction of gravity projected into the IMU frame."""
    quat_imu = imu_orientation(env, asset_cfg=asset_cfg)

    gravity_dir = _device_constant((0.0, 0.0, -1.0), torch.device(env.device), torch.float)
    expanded_gravity_dir = gravity_dir.expand(quat_imu.shape[0], -1)

    proj_gravity_imu = math_utils.quat_apply_inverse(quat_imu, expanded_gravity_dir)

    return proj_gravity_imu


def default_pose(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = ROBOT):
    asset = env.scene[asset_cfg.name]
    return asset.data.default_joint_pos


def _delayed_obs_step_cache_name(buffer_name: str) -> str:
    return f"_{buffer_name}_step_cache"


def clear_delayed_obs_step_cache(env: ManagerBasedEnv, buffer_name: str) -> None:
    """Drop the per-step output cached for ``buffer_name``, so its next read recomputes.

    Called whenever the buffer itself is reset mid-step, since the cached output predates the reset.
    """
    setattr(env, _delayed_obs_step_cache_name(buffer_name), None)


def disable_frozen_policy_noise(env_cfg) -> None:
    """Turn off the policy-group noise of every frozen policy in ``env_cfg``."""
    policies = getattr(env_cfg, "policies", None)
    if policies is None:
        return
    for policy_cfg in policies.values() if isinstance(policies, dict) else vars(policies).values():
        if policy_cfg is not None:
            policy_cfg.observations.policy.enable_corruption = False


def create_delayed_obs_function(obs_function: Callable, buffer_name: str) -> Callable:
    """Wrap ``obs_function`` so its output is delayed by a random per-env time lag.

    Each env's lag is drawn from ``[min_num_time_lags, max_num_time_lags]`` when the buffer is built, and
    redrawn from that range by ``reset_delayed_obs_buffers``. It is applied via a :class:`DelayBuffer`
    stored on ``env`` under ``buffer_name``.

    The buffer advances once per env step, however many observation managers read the term:
    the first read of a step pushes and every later read that step gets the same delayed value.
    A ``DelayBuffer`` counts its lag in ``compute()`` calls, and each frozen policy runs its own
    observation manager, so pushing on every read would hand all but the first reader the
    current, undelayed value. Step 0 (env construction and the first reset) is not cached.

    Example:
        >>> delayed_imu_quat = create_delayed_obs_function(imu_quat, "quat_delay")
        >>> delayed_obs = delayed_imu_quat(
        ...     env,
        ...     asset_cfg=ROBOT,
        ...     min_num_time_lags=1,
        ...     max_num_time_lags=5,
        ...     kwargs={"head_asset_cfg": SceneEntityCfg("robot", body_names=".*head.*")},
        ... )
    """

    def delayed_obs_function(
        env, asset_cfg=ROBOT, min_num_time_lags=0, max_num_time_lags=0, kwargs: dict[str, Any] | None = None
    ):
        if not hasattr(env, buffer_name):
            setattr(
                env,
                buffer_name,
                DelayBuffer(
                    max_num_time_lags,
                    env.scene.num_envs,
                    device=env.device,
                    lag_range=(min_num_time_lags, max_num_time_lags),
                ),
            )
            all_indices = torch.arange(env.scene.num_envs, device=env.device)
            time_lags = torch.randint(
                low=min_num_time_lags,
                high=max_num_time_lags + 1,
                size=all_indices.size(),
                device=env.device,
                dtype=torch.int,
            )
            getattr(env, buffer_name).set_time_lag(time_lags)

        # Like create_step_cached_obs_function, but clones per reader, skips step 0 and is cleared on buffer reset.
        step = getattr(env, "common_step_counter", None)
        cache_name = _delayed_obs_step_cache_name(buffer_name)
        if step:
            cached = getattr(env, cache_name, None)
            if cached is not None and cached[0] == step:
                return cached[1].clone()

        if kwargs is None:
            kwargs = {}
        obs_kwargs = kwargs.copy()

        sig = inspect.signature(obs_function)
        if "asset_cfg" in sig.parameters and "asset_cfg" not in obs_kwargs:
            obs_kwargs["asset_cfg"] = asset_cfg

        for arg_name, arg_value in obs_kwargs.items():
            if isinstance(arg_value, SceneEntityCfg):
                try:
                    arg_value.resolve(env.scene)
                except ValueError:
                    # Already resolved, continue
                    pass
                except Exception as e:
                    raise ValueError(f"Failed to resolve SceneEntityCfg for '{arg_name}': {e}")  # noqa

        obs = obs_function(env, **obs_kwargs)
        delayed = getattr(env, buffer_name).compute(obs)
        if step:
            setattr(env, cache_name, (int(step), delayed))
        return delayed.clone()

    delayed_obs_function.delay_buffer_name = buffer_name
    return delayed_obs_function

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reset-related event helpers."""

import torch
from isaaclab.envs import ManagerBasedEnv  # type: ignore

from fauna_lab.envs.mdp.observations.common import clear_delayed_obs_step_cache


def reset_delayed_obs_buffers(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    delay_buffers: list[str],
):
    """Reset the delayed observation buffers."""
    for buffer_name in delay_buffers:
        buffer = getattr(env, buffer_name, None)
        if buffer is None:
            # Delay buffers are lazily created the first time their observation
            # function runs. Skip names that haven't been materialized yet (e.g.
            # on the very first reset, before any obs has been computed).
            continue
        # A buffer without ``lag_range`` (Isaac Lab's ``DelayBuffer``) redraws within its min and max lag.
        lag_range = getattr(buffer, "lag_range", None)
        low, high = lag_range if lag_range is not None else (buffer.min_time_lag, buffer.max_time_lag)
        time_lags = buffer.time_lags
        time_lags[env_ids] = torch.randint(
            low=low,
            high=high + 1,
            size=env_ids.size(),
            device=env.device,
            dtype=torch.int,
        )
        # ``time_lags`` is the buffer's own lag tensor, so the draw above already applied the new
        # lags; ``set_time_lag`` would only re-derive the min/max bounds through two GPU syncs.
        buffer.reset(env_ids)
        clear_delayed_obs_step_cache(env, buffer_name)

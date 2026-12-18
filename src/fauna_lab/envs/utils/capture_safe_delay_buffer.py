# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Portions adapted from Isaac Lab (https://github.com/isaac-sim/IsaacLab):
# DelayBuffer.
# Copyright (c) 2022-2025, The Isaac Lab Project Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""CUDA-graph-capture-safe delay buffer for delayed observations.

Isaac Lab's :class:`isaaclab.utils.buffers.CircularBuffer` cannot be inside a CUDA
graph capture: its ``append`` does ``if torch.any(is_first_push): ...`` (a host sync
every step) and ``self._buffer = torch.roll(...)`` (reallocates a fresh tensor each
step — a captured graph replays fixed pointers, so a realloc silently reads stale
memory). fauna's delayed-obs terms (``mdp/observations/common.py:create_delayed_obs_function``)
call this every step, so it must be capture-safe before obs/reward can be captured.

:class:`CaptureSafeDelayBuffer` is an API-compatible drop-in
(``set_time_lag`` / ``reset`` / ``compute``) with a **static** ring buffer:

* fixed ``[max_len, batch, *shape]`` storage, allocated once on first ``compute``;
* a device-tensor head pointer advanced with ``%`` (no host branch);
* writes via ``index_copy_`` into a fixed slot (no ``torch.roll`` realloc, and no
  host sync from advanced-indexing ``__setitem__``);
* LIFO delayed read via gather on precomputed indices (no host sync).

Semantics match ``DelayBuffer``: lag ``L`` returns the entry from ``L`` steps ago,
clamped to the number of pushes since reset (so early steps return the latest).
On reset, ``_num_pushes`` is zeroed and the buffer's ring slots are seeded with the
first post-reset sample — done branchlessly so it stays capture-safe.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch


class CaptureSafeDelayBuffer:
    """Static-storage, host-sync-free replacement for ``DelayBuffer``."""

    def __init__(self, history_length: int, batch_size: int, device: str, lag_range: tuple[int, int] | None = None):
        self._history_length = max(0, history_length)
        self._max_len = self._history_length + 1
        self._batch_size = batch_size
        self._device = device
        self._buffer: torch.Tensor | None = None  # [max_len, batch, *shape], allocated on first compute
        self._head = torch.zeros(batch_size, dtype=torch.long, device=device)  # per-env newest slot
        self._num_pushes = torch.zeros(batch_size, dtype=torch.long, device=device)
        self._time_lags = torch.zeros(batch_size, dtype=torch.int, device=device)
        self._batch_ids = torch.arange(batch_size, device=device)
        self._min_time_lag = 0
        self._max_time_lag = 0
        self._lag_range = lag_range

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def device(self) -> str:
        return self._device

    @property
    def history_length(self) -> int:
        return self._history_length

    @property
    def time_lags(self) -> torch.Tensor:
        return self._time_lags

    @property
    def min_time_lag(self) -> int:
        return self._min_time_lag

    @property
    def max_time_lag(self) -> int:
        return self._max_time_lag

    @property
    def lag_range(self) -> tuple[int, int]:
        """The ``(min, max)`` lag a reset redraws from: the configured range, else ``(min_time_lag, max_time_lag)``."""
        if self._lag_range is None:
            return self._min_time_lag, self._max_time_lag
        return self._lag_range

    def set_time_lag(self, time_lag: int | torch.Tensor, batch_ids: Sequence[int] | None = None) -> None:
        """Set per-env delay. Mirrors ``DelayBuffer.set_time_lag`` (called on init/reset, not the hot path)."""
        if batch_ids is None:
            batch_ids = slice(None)
        if isinstance(time_lag, int):
            self._time_lags[batch_ids] = time_lag
        elif isinstance(time_lag, torch.Tensor):
            self._time_lags[batch_ids] = time_lag.to(self._device, dtype=torch.int)
        else:
            raise TypeError(f"time_lag must be int or torch.Tensor, got {type(time_lag)}")
        # These .item()s run only when time lags are (re)assigned — not per step.
        self._min_time_lag = int(torch.min(self._time_lags).item())
        self._max_time_lag = int(torch.max(self._time_lags).item())
        if self._min_time_lag < 0:
            raise ValueError(f"The minimum time lag cannot be negative. Received: {self._min_time_lag}")
        if self._max_time_lag > self._history_length:
            raise ValueError(
                f"The maximum time lag cannot be larger than the history length. Received: {self._max_time_lag}"
            )

    def reset(self, batch_ids: Sequence[int] | None = None) -> None:
        """Reset push counts (and head) for the given envs. Runs eager, outside any capture."""
        if batch_ids is None:
            self._num_pushes.zero_()
            self._head.zero_()
        else:
            self._num_pushes[batch_ids] = 0
            self._head[batch_ids] = 0

    def compute(self, data: torch.Tensor) -> torch.Tensor:
        """Append ``data`` and return the delayed sample. Capture-safe (no host sync, no realloc)."""
        if self._buffer is None:
            # One-time allocation (fine outside capture / during warmup): seed every ring
            # slot with the first sample so early reads return the latest, matching DelayBuffer.
            self._buffer = data.unsqueeze(0).expand(self._max_len, *data.shape).clone()

        # Advance head, write newest sample into its slot per env (branchless, static shape).
        # head_new = (head + 1) % max_len, then buffer[head_new, env] = data[env].
        # In place, here and below: a captured graph reads and writes these tensors by address.
        self._head.add_(1).remainder_(self._max_len)
        # Flatten (slot, env) -> linear index for a single index_copy_ on the [max_len*batch, *shape] view.
        flat = self._buffer.reshape(self._max_len * self._batch_size, *data.shape[1:])
        lin = self._head * self._batch_size + self._batch_ids
        flat.index_copy_(0, lin, data)

        # Seed newly-reset envs (num_pushes == 0) so their whole window holds this sample —
        # done branchlessly via where() to avoid a host `if torch.any(...)`. Cheap vs the alt.
        first = (self._num_pushes == 0).view(self._batch_size, *([1] * (data.dim() - 1)))
        # broadcast-fill every slot for first-push envs; keep existing data otherwise
        torch.where(first.unsqueeze(0), data.unsqueeze(0), self._buffer, out=self._buffer)

        self._num_pushes += 1

        # Delayed read: slot = (head - lag) % max_len, clamped so lag never exceeds pushes.
        valid_lag = torch.clamp(torch.minimum(self._time_lags.long(), self._num_pushes - 1), min=0)
        slot = (self._head - valid_lag) % self._max_len
        return self._buffer[slot, self._batch_ids].clone()

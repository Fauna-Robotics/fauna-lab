# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Portions adapted from Isaac Lab (https://github.com/isaac-sim/IsaacLab):
# CircularBuffer and DelayBuffer.
# Copyright (c) 2022-2025, The Isaac Lab Project Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Host-synchronization-free replacements for Isaac Lab's ``CircularBuffer`` / ``DelayBuffer`` hot paths.

Upstream ``CircularBuffer`` reads its constant ``max_length`` through ``.item()`` and guards the first-push
fill and the empty-buffer check with ``torch.any``, and ``DelayBuffer.set_time_lag`` reads the min and max
lag through ``.item()``. Each of those blocks the host until the GPU drains. Delayed actuators push three
delay buffers per actuator group per physics substep and observation history pushes one buffer per term
per step, so a rollout iteration stalls tens of thousands of times, and on a slow-clock host the stalls
dominate collection.

The replacements produce the same values:

* ``max_length`` returns the ``max_len`` the buffer was built with, cached as a Python int.
* ``append`` writes the first-push fill through a mask, which selects exactly the envs the upstream
  ``torch.any`` branch would have indexed. On CPU it skips that fill once every batch index has been
  pushed, when the mask selects nothing.
* ``__getitem__`` drops the per-env empty check. Every caller appends before it reads, so the check
  cannot fire; a never-appended buffer still raises.
* ``set_time_lag`` stores the lags and checks they lie in ``[0, history_length]`` on the device, so an
  out-of-range tensor lag fails at once on CPU and at a later kernel launch on CUDA. Upstream reads the
  min and max of a tensor lag on the host to validate it.
"""

from __future__ import annotations

import torch
from isaaclab.utils.buffers.circular_buffer import CircularBuffer
from isaaclab.utils.buffers.delay_buffer import DelayBuffer

_upstream_circular_init = CircularBuffer.__init__
UPSTREAM = {
    "append": CircularBuffer.append,
    "getitem": CircularBuffer.__getitem__,
    "max_length": CircularBuffer.max_length,
    "set_time_lag": DelayBuffer.set_time_lag,
}
"""The unpatched methods, kept so tests can check the replacements against them."""


def _circular_init(self, max_len: int, batch_size: int, device: str):
    _upstream_circular_init(self, max_len, batch_size, device)
    self._max_len_host = int(max_len)


def _max_length(self) -> int:
    if not hasattr(self, "_max_len_host"):
        self._max_len_host = int(self._max_len[0].item())
    return self._max_len_host


def _append(self, data: torch.Tensor):
    if data.shape[0] != self.batch_size:
        raise ValueError(f"The input data has '{data.shape[0]}' batch size while expecting '{self.batch_size}'")
    data = data.to(self._device)
    if self._buffer is None:
        self._pointer = -1
        self._buffer = torch.empty((self.max_length, *data.shape), dtype=data.dtype, device=self._device)
    self._pointer = (self._pointer + 1) % self.max_length
    self._buffer[self._pointer] = data
    # On CPU the all-pushed check is a cheap host read, and once every batch index has history the
    # first-push fill below rewrites the ring with itself. On CUDA the check would wait on the GPU.
    if self._buffer.device.type != "cpu" or not bool((self._num_pushes > 0).all()):
        first_push = (self._num_pushes == 0).view(1, -1, *([1] * (data.dim() - 1)))
        self._buffer.copy_(torch.where(first_push, data.unsqueeze(0), self._buffer))
    self._num_pushes += 1


def _getitem(self, key: torch.Tensor) -> torch.Tensor:
    if len(key) != self.batch_size:
        raise ValueError(f"The argument 'key' has length {key.shape[0]}, while expecting {self.batch_size}")
    if self._buffer is None:
        raise RuntimeError("Attempting to retrieve data on an empty circular buffer. Please append data first.")
    valid_keys = torch.minimum(key, self._num_pushes - 1)
    index_in_buffer = torch.remainder(self._pointer - valid_keys, self.max_length)
    return self._buffer[index_in_buffer, self._ALL_INDICES]


def _set_time_lag(self, time_lag: int | torch.Tensor, batch_ids=None):
    if batch_ids is None:
        batch_ids = slice(None)
    if isinstance(time_lag, int):
        if not 0 <= time_lag <= self._history_length:
            raise ValueError(f"The time lag must lie in [0, {self._history_length}]. Received: {time_lag}")
        self._time_lags[batch_ids] = time_lag
    elif isinstance(time_lag, torch.Tensor):
        if time_lag.dtype not in [torch.int, torch.long]:
            raise TypeError(f"Invalid dtype for time_lag: {time_lag.dtype}. Expected torch.int or torch.long.")
        time_lag = time_lag.to(device=self.device)
        in_range = ((time_lag >= 0) & (time_lag <= self._history_length)).all()
        torch._assert_async(in_range, f"A time lag lies outside [0, {self._history_length}].")
        self._time_lags[batch_ids] = time_lag.to(dtype=self._time_lags.dtype)
    else:
        raise TypeError(f"Invalid type for time_lag: {type(time_lag)}. Expected int or integer tensor.")


# Isaac Lab 3's CircularBuffer is already synchronization-free and stores its slots oldest-to-newest
# rather than as a pointer ring, so only Isaac Lab 2's needs (or matches) the replacements above.
PATCHES_CIRCULAR_BUFFER = not hasattr(CircularBuffer, "_allocate_buffer")

if PATCHES_CIRCULAR_BUFFER:
    CircularBuffer.__init__ = _circular_init
    CircularBuffer.max_length = property(_max_length)
    CircularBuffer.append = _append
    CircularBuffer.__getitem__ = _getitem
DelayBuffer.set_time_lag = _set_time_lag

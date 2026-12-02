# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Environment selectors as index tensors.

Isaac Lab 3 resets select environments with either a ``slice`` (``env.reset()`` and ``env.reset_to()``
pass ``slice(None)`` for every env) or a device index tensor. fauna's reset events, commands, action
terms and curricula take index tensors, as they read ``len(env_ids)``, iterate them or index host lists
with them. :func:`as_env_ids` turns any selector into an int32 index tensor, the form a reset inside
``step()`` already passes, so a full reset selects every env in order and draws the same random numbers
as an index reset of all envs.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch


def as_env_ids(env_ids: torch.Tensor | slice | Sequence[int] | None, num_envs: int, device) -> torch.Tensor:
    """``env_ids`` as a one-dimensional index tensor on ``device``.

    ``None`` and slices select from ``arange(num_envs)`` as int32. Tensors are returned as they are, and
    other sequences become an int64 tensor.
    """
    if isinstance(env_ids, torch.Tensor):
        return env_ids
    if env_ids is None:
        env_ids = slice(None)
    if isinstance(env_ids, slice):
        return torch.arange(num_envs, dtype=torch.int32, device=device)[env_ids]
    return torch.as_tensor(env_ids, dtype=torch.long, device=device)

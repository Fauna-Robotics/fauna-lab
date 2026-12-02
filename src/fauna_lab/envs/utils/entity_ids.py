# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolved ``SceneEntityCfg`` selections as host lists.

Isaac Lab 3 managers finalize ``body_ids`` / ``joint_ids`` into a device ``torch.long`` tensor or a
``slice`` before a term runs (class terms still see lists in ``__init__``). Code that builds sets or
dicts keyed by id, or indexes host lists with them, needs plain ints.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch


def id_list(ids: torch.Tensor | slice | Sequence[int], count: int) -> list[int]:
    """``ids`` as a list of ints, with a slice selecting from ``range(count)``."""
    if isinstance(ids, slice):
        return list(range(count))[ids]
    if isinstance(ids, torch.Tensor):
        return ids.tolist()
    return [int(i) for i in ids]


def single_id(ids: torch.Tensor | slice | Sequence[int]):
    """The one id of a single-entity selection, as an index that drops the selected dimension.

    A slice is returned as it is.
    """
    if isinstance(ids, slice):
        return ids
    return ids[0]

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Device copies of host constants, made once per value."""

from __future__ import annotations

from collections.abc import Sequence

import torch

_CONSTANTS: dict = {}


def _key(values):
    """``values`` with each number's type (and a float's sign of zero), so equal-comparing 1, 1.0 and True differ."""
    if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
        return tuple(_key(v) for v in values)
    return type(values), repr(values) if isinstance(values, float) else values


def device_constant(values, device: torch.device | str, dtype: torch.dtype | None = None) -> torch.Tensor:
    """``torch.tensor(values, device=device, dtype=dtype)``, built on the first call for each value and kept.

    A ``torch.tensor`` of host values on a CUDA device is a blocking copy, and a CUDA graph cannot capture one, so
    terms that run every step take their constants from here. Meant for constants of a config: every distinct value
    stays cached for the life of the process, since a captured CUDA graph keeps reading it. Callers must not modify
    the result in place.
    """
    key = (_key(values), str(device), dtype)
    out = _CONSTANTS.get(key)
    if out is None:
        out = _CONSTANTS[key] = torch.tensor(values, device=device, dtype=dtype)
    return out

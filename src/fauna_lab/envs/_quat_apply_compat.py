# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Isaac Lab 3 compatibility shim: ``quat_apply`` / ``quat_apply_inverse`` pair rows of equal-count inputs.

Isaac Lab's ``quat_apply(quat, vec)`` broadcasts the leading dimensions of its inputs. Fauna's call
sites were written for the flattening contract, where both inputs are reshaped to ``(M, 4)`` /
``(M, 3)`` and the result takes ``vec``'s shape: a single body's quaternion ``(N, 1, 4)`` applied to a
per-env vector ``(N, 3)`` gives ``(N, 3)``. Broadcast, the same call gives ``(N, N, 3)``, which either
fails later (a reward term of shape ``(N, 3)``) or pairs every env with every other env.

This shim keeps the flattening contract where the two inputs hold the same number of rotations but
their leading shapes differ, and otherwise calls Lab's function. It rebinds the functions on
``isaaclab.utils.math`` and on every loaded module that imported them by name.
"""

from __future__ import annotations

import functools
import math
import sys

_NAMES = ("quat_apply", "quat_apply_inverse")


_installed = False


def _pair_rows(fn):
    if getattr(fn, "_fauna_pair_rows", False):
        return fn

    @functools.wraps(fn)
    def wrapper(quat, vec):
        lead_q, lead_v = quat.shape[:-1], vec.shape[:-1]
        if lead_q != lead_v and math.prod(lead_q) == math.prod(lead_v):
            return fn(quat.reshape(-1, 4), vec.reshape(-1, 3)).view(vec.shape)
        return fn(quat, vec)

    wrapper._fauna_pair_rows = True
    return wrapper


def install_quat_apply_pair_rows() -> None:
    """Rebind ``quat_apply`` and ``quat_apply_inverse`` as described in the module docstring. Idempotent."""
    global _installed
    if _installed:
        return
    import isaaclab.utils.math as math_utils  # noqa: PLC0415

    for name in _NAMES:
        original = getattr(math_utils, name)
        wrapped = _pair_rows(original)
        for module in list(sys.modules.values()):
            # ``vars``, not ``getattr``: lazy Lab modules raise from ``__getattr__`` on unknown names.
            if module is not None and vars(module).get(name) is original:
                setattr(module, name, wrapped)
    _installed = True

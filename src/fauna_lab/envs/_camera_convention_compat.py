# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Isaac Lab 3 compatibility shim: camera orientation conventions convert in full fp32.

``isaaclab.utils.math.convert_camera_frame_orientation_convention`` rotates a camera
quaternion between conventions with a ``torch.matmul`` against a constant 3x3, then turns
the matrix back into a quaternion with ``quat_from_matrix``. Isaac Lab 3's
``quat_from_matrix`` returns NaN when the quaternion's norm is off by more than 2e-5, and
with TF32 enabled (as training enables it) the
matmul's rounding exceeds that. Every ray-caster camera offset converted under TF32 is
then NaN, and the camera's rays all read max range. Isaac Lab 2.3.2's ``quat_from_matrix``
has no such check.

This shim runs the conversion with TF32 off, for the ray-caster camera's own offset
buffers and for fauna's extrinsics randomization alike.
"""

from __future__ import annotations

import contextlib
import functools
import sys

_installed = False


@contextlib.contextmanager
def full_fp32_matmul():
    """Disable TF32 for torch matmuls and convolutions inside the block, restoring it on exit.

    The backend flags are process-global, so this is safe for a single-threaded caller only.
    Torch >= 2.9 exposes per-backend ``fp32_precision``; older torch has only ``allow_tf32``.
    """
    import torch  # noqa: PLC0415

    matmul, conv = torch.backends.cuda.matmul, torch.backends.cudnn
    if hasattr(matmul, "fp32_precision"):
        conv = torch.backends.cudnn.conv
        saved = matmul.fp32_precision, conv.fp32_precision
        matmul.fp32_precision = conv.fp32_precision = "ieee"
        try:
            yield
        finally:
            matmul.fp32_precision, conv.fp32_precision = saved
    else:
        saved = matmul.allow_tf32, conv.allow_tf32
        matmul.allow_tf32 = conv.allow_tf32 = False
        try:
            yield
        finally:
            matmul.allow_tf32, conv.allow_tf32 = saved


def _full_fp32(fn):
    if getattr(fn, "_fauna_full_fp32", False):
        return fn

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with full_fp32_matmul():
            return fn(*args, **kwargs)

    wrapper._fauna_full_fp32 = True
    return wrapper


def install_camera_convention_full_fp32() -> None:
    """Rebind ``convert_camera_frame_orientation_convention`` to a full-fp32 wrapper.

    Rebinds it on ``isaaclab.utils.math`` and on every loaded ``isaaclab`` module that
    imported the function by name. Idempotent.
    """
    global _installed
    if _installed:
        return
    import isaaclab.utils.math as math_utils  # noqa: PLC0415

    original = math_utils.convert_camera_frame_orientation_convention
    wrapped = _full_fp32(original)
    for name, module in list(sys.modules.items()):
        if module is None or not (name == "isaaclab" or name.startswith(("isaaclab.", "isaaclab_"))):
            continue
        # ``vars``, not ``getattr``: lazy Lab modules raise from ``__getattr__`` on unknown names.
        if vars(module).get("convert_camera_frame_orientation_convention") is original:
            module.convert_camera_frame_orientation_convention = wrapped
    _installed = True

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Isaac Lab 3 compatibility shim: asset ``data.default_*`` properties snapshot at initialization.

In Isaac Lab 2.3.2, ``default_mass``, ``default_inertia`` and the default joint armature,
friction and position limits were copied from the simulation when the asset initialized,
before any startup event ran. Isaac Lab 3 instead copies each one lazily, on first access.
When the first access comes after a startup randomization (``add_base_mass`` scaling the torso
mass and inertia, then ``randomize_rigid_body_com`` reading ``default_mass`` to recompute the
inertia), the "defaults" hold the randomized values.

This shim touches those properties at the end of each asset's ``_initialize_impl``, which
restores the 2.3.2 snapshot time. ``FAUNA_LAB3_LAZY_ASSET_DEFAULTS=1`` keeps the lazy Lab 3
behaviour instead.
"""

from __future__ import annotations

import os

ENV_VAR = "FAUNA_LAB3_LAZY_ASSET_DEFAULTS"


_BODY_DEFAULTS = ("default_mass", "default_inertia")


_JOINT_DEFAULTS = (
    "default_joint_armature",
    "default_joint_friction_coeff",
    "default_joint_viscous_friction_coeff",
    "default_joint_pos_limits",
)


_installed = False


def enabled() -> bool:
    return os.environ.get(ENV_VAR, "").strip().lower() not in ("1", "true", "yes")


def _snapshot(asset) -> None:
    data = asset._data
    for name in _BODY_DEFAULTS + _JOINT_DEFAULTS:
        if hasattr(data, "_" + name):
            getattr(data, name)


def _patch(asset_cls) -> None:
    original = asset_cls._initialize_impl
    if getattr(original, "_fauna_default_snapshot", False):
        return

    def _initialize_impl(self, *args, **kwargs):
        original(self, *args, **kwargs)
        _snapshot(self)

    _initialize_impl._fauna_default_snapshot = True
    asset_cls._initialize_impl = _initialize_impl


def install_default_snapshot_at_init() -> None:
    """Patch each importable Lab 3 backend asset class unless ``FAUNA_LAB3_LAZY_ASSET_DEFAULTS`` is set.

    Idempotent, and a no-op for a backend that is not importable.
    """
    global _installed
    if _installed or not enabled():
        return
    for module in ("isaaclab_physx.assets", "isaaclab_newton.assets"):
        try:
            mod = __import__(module, fromlist=["Articulation"])
        except ImportError:
            continue
        for cls_name in ("Articulation", "RigidObject", "RigidObjectCollection"):
            cls = getattr(mod, cls_name, None)
            if cls is not None and hasattr(cls, "_initialize_impl"):
                _patch(cls)
    _installed = True

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Isaac Lab 3 compatibility shim: ``data.default_joint_stiffness/damping`` hold actuator gains.

In Isaac Lab 2.3.2, ``Articulation._process_actuators_cfg`` wrote every actuator's configured
gains into ``data.default_joint_stiffness/damping``, for explicit actuators too, whose PhysX
gains are zeroed. Isaac Lab 3 instead returns a lazy copy of ``data.joint_stiffness/damping``,
the simulation gains, so for explicit actuators (fauna's ``DelayedDCMotor``) the defaults
are zero. Code that scales or restores gains from the
defaults then drives those joints with zero gains.

This shim restores the 2.3.2 meaning: after the actuators are processed, the defaults are the
simulation gains with each actuator's configured gains written over its joints.
"""

from __future__ import annotations

_installed = False


def _gains_from_actuators(articulation, sim_gains, attr: str):
    import torch  # noqa: PLC0415

    gains = (sim_gains.torch if hasattr(sim_gains, "torch") else sim_gains).clone()
    for actuator in articulation.actuators.values():
        value = getattr(actuator, attr)
        value = value.torch if hasattr(value, "torch") else value
        gains[:, actuator.joint_indices] = torch.as_tensor(value, device=gains.device, dtype=gains.dtype)
    return gains.contiguous()


def _patch(articulation_cls) -> None:
    import warp as wp  # noqa: PLC0415

    original = articulation_cls._process_actuators_cfg
    if getattr(original, "_fauna_default_gains", False):
        return

    def _process_actuators_cfg(self, *args, **kwargs):
        original(self, *args, **kwargs)
        data = self._data
        stiffness = _gains_from_actuators(self, data.joint_stiffness, "stiffness")
        damping = _gains_from_actuators(self, data.joint_damping, "damping")
        # The torch tensors own the memory the Warp views alias.
        data._fauna_default_gain_tensors = (stiffness, damping)
        data._default_joint_stiffness = wp.from_torch(stiffness)
        data._default_joint_damping = wp.from_torch(damping)

    _process_actuators_cfg._fauna_default_gains = True
    articulation_cls._process_actuators_cfg = _process_actuators_cfg


def install_default_gains_from_actuators() -> None:
    """Patch each importable Lab 3 backend ``Articulation`` as described in the module docstring.

    Idempotent. A no-op for a backend that is not importable.
    """
    global _installed
    if _installed:
        return
    for module in ("isaaclab_physx.assets", "isaaclab_newton.assets"):
        try:
            mod = __import__(module, fromlist=["Articulation"])
        except ImportError:
            continue
        cls = getattr(mod, "Articulation", None)
        if cls is not None and hasattr(cls, "_process_actuators_cfg"):
            _patch(cls)
    _installed = True

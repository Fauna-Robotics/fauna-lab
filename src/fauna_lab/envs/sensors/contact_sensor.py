# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contact sensor that resolves to the running physics backend's implementation.

On PhysX this is the stock ``isaaclab_physx`` contact sensor. On Newton it is the
Newton sensor plus a per-step refresh guard:

Newton's ``SensorBase._update_outdated_buffers`` re-launches its update kernels on
*every* ``sensor.data`` access. Those launches are masked (no-ops on the GPU when
nothing is outdated), but each still costs a full CPU-side Warp launch + argument
packing. compliant-walk reads a contact sensor's ``.data`` ~10+ times per step
across termination (``illegal_contact``), reward, and observation terms, so the
sensor pays ~10x redundant CPU-side launches every step. A py-spy profile of a
local Newton run attributed ~25% of the entire (single-threaded) training loop to
``illegal_contact`` -> contact-sensor ``.data`` -> ``wp.launch``/``pack_args``.

The guard adds the early-out the stock PhysX sensor already has, expressed as a
pure-Python per-step flag so it introduces no GPU sync:

* ``update(dt)`` and ``reset()`` mark the sensor dirty (a new step's data is due).
* the first ``.data`` read of the step runs the real update and clears the flag.
* subsequent ``.data`` reads in the same step short-circuit -- the buffers already
  hold this step's data (Newton state does not change within a control step), so
  the result is bit-identical; only the redundant launches are skipped.

Lab v3's ``ContactSensor`` factory only accepts subclasses defined inside the
``isaaclab`` package, so :class:`FaunaContactSensor` does its own dispatch and the
Newton variant subclasses the concrete Newton implementation.
"""

from __future__ import annotations

import functools

from isaaclab.sensors.contact_sensor.contact_sensor_cfg import ContactSensorCfg
from isaaclab.utils import configclass

from fauna_lab.envs.physics_backend import resolve_backend_class


def _physx_contact_sensor() -> type:
    from isaaclab_physx.sensors.contact_sensor import ContactSensor  # noqa: PLC0415

    return ContactSensor


@functools.cache
def _newton_contact_sensor() -> type:
    from isaaclab_newton.sensors.contact_sensor.contact_sensor import (  # noqa: PLC0415
        ContactSensor as NewtonContactSensor,
    )

    class NewtonFaunaContactSensor(NewtonContactSensor):
        """Newton contact sensor that refreshes its buffers at most once per step."""

        def _initialize_impl(self) -> None:
            super()._initialize_impl()
            # Dirty on init so the first .data read after startup does a real update.
            self._needs_refresh = True

        def update(self, dt: float, force_recompute: bool = False) -> None:
            # The manager calls this once per control step -> new physics data is due.
            self._needs_refresh = True
            super().update(dt, force_recompute=force_recompute)

        def reset(self, env_ids=None, env_mask=None) -> None:
            super().reset(env_ids=env_ids, env_mask=env_mask)
            self._needs_refresh = True

        def _update_outdated_buffers(self, force_recompute: bool = False) -> None:
            # getattr guard keeps this safe if a .data read races ahead of the first
            # update()/reset() (defaults to doing the update).
            if not force_recompute and not getattr(self, "_needs_refresh", True):
                return
            self._needs_refresh = False
            super()._update_outdated_buffers(force_recompute)

    return NewtonFaunaContactSensor


class FaunaContactSensor:
    """Builds the contact sensor of the running backend (see module docstring)."""

    def __new__(cls, cfg: ContactSensorCfg):
        impl = resolve_backend_class(physx=_physx_contact_sensor, newton=_newton_contact_sensor)
        return impl(cfg)


@configclass
class FaunaContactSensorCfg(ContactSensorCfg):
    """``ContactSensorCfg`` that instantiates :class:`FaunaContactSensor`."""

    class_type: type = FaunaContactSensor

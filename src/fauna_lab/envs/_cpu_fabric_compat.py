# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Isaac Lab 3.0.0 PhysX compatibility shim: publish Fabric transforms on CPU PhysX for the Kit renderer.

``SimulationContext`` sets ``/physics/fabricUpdateTransformations`` to ``is_rendering``, which is False
for a headless Kit visualizer (inference and checkpoint videos). On GPU PhysX the on-demand Fabric
refresh before a capture still writes the body poses; on CPU it writes none, so the Kit renderer draws
every body at its spawn pose. The setting only takes effect on CPU when it is on before PhysX starts
simulating, so this turns it on at the start of PhysX warm-up (inside the first ``sim.reset()``).

Remove it when fauna-lab moves to an Isaac Lab whose ``_warmup_and_create_views`` turns the setting
on for CPU runs. Unlike that change, this applies only when a Kit visualizer is configured, because
continuous Fabric updates cost about 10% of the CPU step time and only the Kit renderer reads the
Fabric poses.
"""

from __future__ import annotations

FABRIC_UPDATE_SETTING = "/physics/fabricUpdateTransformations"

_installed = False


def needs_fabric_updates(sim, fabric, device: str) -> bool:
    """Whether CPU PhysX must publish Fabric transforms from startup for ``sim``'s visualizers."""
    return fabric is not None and "cuda" not in device and "kit" in sim.resolve_visualizer_types()


def install_cpu_fabric_updates_for_kit() -> None:
    """Wrap ``PhysxManager._warmup_and_create_views`` as described in the module docstring.

    Idempotent. A no-op when ``isaaclab_physx`` is not importable; raises when it is but the
    patched names have moved.
    """
    global _installed
    if _installed:
        return
    try:
        import isaaclab_physx  # noqa: F401, PLC0415
    except ImportError:
        return
    from isaaclab.physics import PhysicsManager  # noqa: PLC0415
    from isaaclab_physx.physics.physx_manager import PhysxManager  # noqa: PLC0415

    upstream = PhysxManager._warmup_and_create_views.__func__

    def _warmup_and_create_views(cls) -> None:
        sim = PhysicsManager._sim
        if cls._warmup_needed and needs_fabric_updates(sim, cls._fabric, PhysicsManager.get_device()):
            sim.set_setting(FABRIC_UPDATE_SETTING, True)
        upstream(cls)

    PhysxManager._warmup_and_create_views = classmethod(_warmup_and_create_views)
    _installed = True

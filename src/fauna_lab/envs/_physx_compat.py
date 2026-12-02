# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Isaac Lab 3 PhysX compatibility shim: env-ID replication for homogeneous scenes.

Lab 3's PhysX cloner (``isaaclab_physx/cloner/replicate.py``, ``_replicate_instances``) replicates
with ``useEnvIds=False`` and keeps environments apart with one USD collision group per env. The GPU
broadphase then still pairs bodies of co-located envs (every robot sharing a terrain spawn point) and
filters them late, roughly doubling ``sim.step`` on terrain locomotion tasks. Isaac Lab 2.3.2
replicated with env IDs, which drops cross-env pairs in the broadphase.

Turning ``useEnvIds`` on is not enough by itself. On the GPU pipeline PhysX loads physics twice
(``attach_stage`` and then ``force_load_physics_from_usd``), and upstream unregisters the replicator
at the end of the first load, so the second load parses the env prims from USD without env IDs. This
shim keeps the replicator registered so both loads replicate.

Env IDs are only enabled when a load replicates a single source, which is how Lab plans a homogeneous
scene (``/World/envs/env_0`` cloned to every other env, as in 2.3.2). Heterogeneous layouts keep
upstream's behaviour.

The shim swaps the replicator interface that ``replicate.py``'s end-of-attach callback
(``attach_end_fn``) fetches, so upstream still decides what to replicate and only the ``useEnvIds``
flag and the unregister call change.
"""

from __future__ import annotations

import sys

_installed = False


class _EnvIdReplicator:
    """The PhysX replicator interface, replicating with env IDs and staying registered.

    Handed to ``replicate.py``'s end-of-attach callback when its ``physx_queue`` holds one source.
    """

    def __init__(self, interface):
        self._interface = interface

    def __getattr__(self, name):
        return getattr(self._interface, name)

    def replicate(self, *args, **kwargs):
        self._interface.replicate(*args, **{**kwargs, "useEnvIds": True})

    def unregister_replicator(self, stage_id):
        pass


def install_physx_env_id_replication() -> None:
    """Route ``replicate.py``'s replicator calls through :class:`_EnvIdReplicator`.

    Idempotent. A no-op when ``isaaclab_physx`` is not importable.
    """
    global _installed
    if _installed:
        return

    try:
        from isaaclab_physx.cloner import replicate  # noqa: PLC0415
    except ImportError:
        return

    upstream = replicate.get_physx_replicator_interface

    def get_physx_replicator_interface():
        caller = sys._getframe(1)
        if caller.f_code.co_name != "attach_end_fn":
            return upstream()
        if "physx_queue" not in caller.f_locals:
            raise RuntimeError(
                "fauna_lab.envs._physx_compat: replicate.py's attach_end_fn has no physx_queue; "
                "the env-ID replication shim needs porting to this Isaac Lab."
            )
        return _EnvIdReplicator(upstream()) if len(caller.f_locals["physx_queue"]) == 1 else upstream()

    replicate.get_physx_replicator_interface = get_physx_replicator_interface
    _installed = True

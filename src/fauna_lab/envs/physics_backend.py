# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Physics-backend selection for fauna env cfgs.

Isaac Lab 3 runs the same env cfg on PhysX or Newton depending on the class of
``SimulationCfg.physics``. fauna picks that class once per process from the
``FAUNA_PHYSICS_BACKEND`` environment variable:

* ``physx`` (default): Isaac Sim's PhysX (``isaaclab_physx.physics.PhysxCfg``).
* ``newton``: Newton with the MuJoCo-Warp solver (``isaaclab_newton.physics.NewtonCfg``).

The variable is read the first time an env cfg module is imported, so it must be
set before launching ``scripts/train.py`` or ``scripts/run.py``. Env cfgs build
their ``sim.physics`` through :func:`backend_physics`, which takes the per-backend
tuning of that env family and returns the cfg for the selected backend.

Backend-specific runtime classes (articulations, contact sensors) dispatch on the
physics manager that the simulation actually runs, via :func:`active_physics_backend`,
so an env cfg whose ``sim.physics`` was set explicitly still gets matching classes.
"""

from __future__ import annotations

import functools
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal, TypeVar

if TYPE_CHECKING:
    from isaaclab.physics import PhysicsCfg
    from isaaclab_newton.physics import NewtonCfg


PhysicsBackend = Literal["physx", "newton"]


PHYSICS_BACKEND_ENV_VAR = "FAUNA_PHYSICS_BACKEND"


NEWTON_CONTACTS_ENV_VAR = "FAUNA_NEWTON_CONTACTS"
"""Newton contact generation: ``newton`` (Newton's collision pipeline, default) or ``mujoco``
(MuJoCo-Warp's own collision detection)."""


DEFAULT_PHYSICS_BACKEND: PhysicsBackend = "physx"


_BACKENDS: tuple[PhysicsBackend, ...] = ("physx", "newton")


T = TypeVar("T")

NEWTON_INSTALL_HOOKS: list[Callable[[], None]] = []
"""Extra idempotent Newton patches :func:`newton_physics` installs, registered by packages built on fauna_lab."""

NEWTON_CFG_MODIFIERS: list[Callable[[NewtonCfg], NewtonCfg | None]] = []
"""Steps :func:`newton_physics` runs in order on the cfg it builds, registered by packages built on fauna_lab.

A step edits the cfg in place and returns None, or returns the cfg to use in its place."""


@functools.cache
def newton_uses_mujoco_contacts() -> bool:
    """Whether Newton runs MuJoCo-Warp's collision detection (``FAUNA_NEWTON_CONTACTS=mujoco``)."""
    value = os.environ.get(NEWTON_CONTACTS_ENV_VAR, "").strip().lower() or "newton"
    if value not in ("newton", "mujoco"):
        raise ValueError(f"{NEWTON_CONTACTS_ENV_VAR}={value!r}; expected 'newton' or 'mujoco'.")
    return value == "mujoco"


@functools.cache
def physics_backend() -> PhysicsBackend:
    """Return the physics backend selected for this process (``FAUNA_PHYSICS_BACKEND``)."""
    value = os.environ.get(PHYSICS_BACKEND_ENV_VAR, "").strip().lower() or DEFAULT_PHYSICS_BACKEND
    if value not in _BACKENDS:
        raise ValueError(f"{PHYSICS_BACKEND_ENV_VAR}={value!r}; expected one of {_BACKENDS}.")
    return value  # type: ignore[return-value]


def physx_physics(**overrides: Any) -> PhysicsCfg:
    """PhysX physics cfg matching the Isaac Lab 2.3.2 ``PhysxCfg`` defaults fauna trained on.

    ``enable_external_forces_every_iteration`` defaults to True in Isaac Lab 3 and was
    False in 2.3.2; it is pinned to the 2.3.2 value. Every other field keeps the Lab 3
    default, which equals the 2.3.2 one. ``overrides`` carry an env family's buffer sizing.
    """
    from isaaclab_physx.physics import PhysxCfg  # noqa: PLC0415

    from fauna_lab.envs._camera_convention_compat import install_camera_convention_full_fp32
    from fauna_lab.envs._cpu_fabric_compat import install_cpu_fabric_updates_for_kit
    from fauna_lab.envs._default_gains_compat import install_default_gains_from_actuators
    from fauna_lab.envs._default_snapshot_compat import install_default_snapshot_at_init
    from fauna_lab.envs._physx_compat import install_physx_env_id_replication
    from fauna_lab.envs._quat_apply_compat import install_quat_apply_pair_rows

    install_camera_convention_full_fp32()
    install_quat_apply_pair_rows()
    install_physx_env_id_replication()
    install_cpu_fabric_updates_for_kit()
    install_default_gains_from_actuators()
    install_default_snapshot_at_init()
    return PhysxCfg(**{"enable_external_forces_every_iteration": False, **overrides})


def newton_physics(njmax: int = 200, nconmax: int = 100, use_cuda_graph: bool = True) -> PhysicsCfg:
    """Newton (MuJoCo-Warp) physics cfg.

    Tuning follows upstream Lab's ``RoughPhysicsCfg`` (H1/Anymal). The 1 cm shape
    margin is the most important Newton knob for non-Anymal-D robots on triangle-mesh
    terrain (per isaaclab_newton 0.5.22).

    ``njmax`` / ``nconmax`` size MuJoCo-Warp's per-env constraint / contact buffers;
    the defaults are an upright walking budget. ``use_cuda_graph`` captures the whole
    decimation loop (actuators, solver, sensors) into a Newton Warp CUDA graph. It only
    takes the full-loop path when every actuator is graph-safe; otherwise fauna's
    current-limited actuator model runs eagerly outside the graph.

    The cfg then passes through :data:`NEWTON_CFG_MODIFIERS`.
    """
    from isaaclab_newton.physics import (  # noqa: PLC0415
        MJWarpSolverCfg,
        NewtonCfg,
        NewtonCollisionPipelineCfg,
        NewtonShapeCfg,
    )

    from fauna_lab.envs._camera_convention_compat import install_camera_convention_full_fp32
    from fauna_lab.envs._default_gains_compat import install_default_gains_from_actuators
    from fauna_lab.envs._default_snapshot_compat import install_default_snapshot_at_init
    from fauna_lab.envs._newton_collider_compat import install_newton_xform_colliders
    from fauna_lab.envs._newton_compat import install_mujoco_mesh_shell_inertia, install_mujoco_plane_ground
    from fauna_lab.envs._quat_apply_compat import install_quat_apply_pair_rows

    install_camera_convention_full_fp32()
    install_quat_apply_pair_rows()
    install_mujoco_mesh_shell_inertia()
    install_newton_xform_colliders()
    for install in NEWTON_INSTALL_HOOKS:
        install()
    install_default_gains_from_actuators()
    install_default_snapshot_at_init()
    mujoco_contacts = newton_uses_mujoco_contacts()
    if mujoco_contacts:
        install_mujoco_plane_ground()
    physics = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            njmax=njmax,
            nconmax=nconmax,
            cone="pyramidal",
            impratio=1.0,
            integrator="implicitfast",
            use_mujoco_contacts=mujoco_contacts,
        ),
        # MuJoCo-Warp refuses a Newton collision pipeline next to its own contacts.
        collision_cfg=None if mujoco_contacts else NewtonCollisionPipelineCfg(max_triangle_pairs=2_500_000),
        num_substeps=1,
        debug_mode=False,
        use_cuda_graph=use_cuda_graph,
        default_shape_cfg=NewtonShapeCfg(margin=0.01),
    )
    for modify in NEWTON_CFG_MODIFIERS:
        modified = modify(physics)
        if modified is not None:
            physics = modified
    return physics


def backend_physics(
    *,
    physx: dict[str, Any] | None = None,
    newton: dict[str, Any] | None = None,
) -> PhysicsCfg:
    """Physics cfg for the selected backend.

    Args:
        physx: Keyword overrides for :func:`physx_physics` (GPU buffer sizing).
        newton: Keyword arguments for :func:`newton_physics` (constraint budgets).
    """
    if physics_backend() == "newton":
        return newton_physics(**(newton or {}))
    return physx_physics(**(physx or {}))


def is_newton_physics(physics: object) -> bool:
    """Whether a ``SimulationCfg.physics`` value configures Newton."""
    return hasattr(physics, "solver_cfg")


def active_physics_backend() -> PhysicsBackend:
    """Backend of the running simulation, falling back to :func:`physics_backend` before one exists.

    Mirrors ``isaaclab.utils.backend_utils.FactoryBase._get_backend``.
    """
    from isaaclab.sim import SimulationContext  # noqa: PLC0415

    sim = SimulationContext.instance()
    if sim is None:
        return physics_backend()
    name = sim.physics_manager.__name__.lower()
    if name.startswith("newton"):
        return "newton"
    if name.startswith("physx"):
        return "physx"
    raise ValueError(f"fauna_lab supports the PhysX and Newton backends; the simulation runs {name!r}.")


def resolve_backend_class(*, physx: Callable[[], type[T]], newton: Callable[[], type[T]]) -> type[T]:
    """Pick the implementation class for the running backend (imported lazily)."""
    return newton() if active_physics_backend() == "newton" else physx()

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Newton 1.5.2 compatibility shim: MuJoCo mesh compile for Newton-collided meshes.

``SolverMuJoCo`` converts the whole Newton model into an ``MjSpec`` and compiles it,
even with ``use_mujoco_contacts=False``. MuJoCo's compiler computes a volume-based
inertia for every mesh asset and rejects any whose volume is ~0 ("mesh volume is too
small ... Try setting inertia to shell"). Two of our mesh kinds hit that:

* flat generated terrain (flat-terrain envs and the 1x1 flat Play terrains): every face
  lies at z=0, but Isaac Lab's border keeps unreferenced vertices at z=-1, so Newton's
  vertex-based planar check misses it and the open surface has zero signed volume.
  Rough terrain is an open surface too; it only compiles because its bumps give a
  spurious non-zero signed volume;
* CoACD sliver hulls Newton produces when it decomposes ``convexDecomposition``
  colliders (the v37-4 partial-mesh robot USDs).

Newton already works around the exactly-planar case (``_make_nonplanar_mujoco_mesh``)
on the grounds that, when Newton supplies contacts, the MuJoCo mesh only has to compile
and keep a stable geom id. This shim covers the remaining degenerate cases the same
way: while ``SolverMuJoCo`` builds its spec with ``use_mujoco_contacts=False``, mesh
assets default to ``mjMESH_INERTIA_SHELL``. That is physically inert here:

* contacts come from Newton's collision pipeline, not from the MuJoCo mesh;
* every body with mass gets ``explicitinertial`` from Newton, and Newton overwrites
  ``body_mass`` / ``body_inertia`` / ``body_ipos`` on the MuJoCo-Warp model after
  compile, so mesh-derived inertia never reaches the dynamics;
* the inertial-frame recentering MuJoCo applies to each mesh (``mesh_pos`` /
  ``mesh_quat``) is undone by Newton when it syncs ``geom_pos`` / ``geom_quat``.

With ``use_mujoco_contacts=True`` Newton's behaviour is left unchanged.

Stands in for an upstream Newton fix: ``SolverMuJoCo._convert_to_mjc`` passing
``inertia=mjMESH_INERTIA_SHELL`` to ``spec.add_mesh`` when Newton owns contacts.
Remove once the pinned Newton does that (or otherwise compiles zero-volume meshes).
"""

from __future__ import annotations

import functools

_installed = False


def install_mujoco_mesh_shell_inertia() -> None:
    """Patch ``SolverMuJoCo._convert_to_mjc`` as described in the module docstring.

    Idempotent. A no-op when Newton / MuJoCo are not importable.
    """
    global _installed
    if _installed:
        return

    try:
        import mujoco  # noqa: PLC0415
        from newton.solvers import SolverMuJoCo  # noqa: PLC0415
    except ImportError:
        return

    original_convert = SolverMuJoCo._convert_to_mjc
    original_add_mesh = mujoco.MjSpec.add_mesh
    shell = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL

    def add_mesh_shell_default(spec, *args, **kwargs):
        kwargs.setdefault("inertia", shell)
        return original_add_mesh(spec, *args, **kwargs)

    @functools.wraps(original_convert)
    def convert_to_mjc(self, *args, **kwargs):
        if getattr(self, "_use_mujoco_contacts", True):
            return original_convert(self, *args, **kwargs)
        mujoco.MjSpec.add_mesh = add_mesh_shell_default
        try:
            return original_convert(self, *args, **kwargs)
        finally:
            mujoco.MjSpec.add_mesh = original_add_mesh

    SolverMuJoCo._convert_to_mjc = convert_to_mjc
    _installed = True


_plane_installed = False


def require_flat_mujoco_ground(terrain_cfg) -> None:
    """Raise unless ``terrain_cfg`` is flat ground that the MuJoCo-contact plane represents.

    Flat means a ``plane`` terrain, or a ``generator`` terrain whose every sub-terrain is a
    ``MeshPlaneTerrainCfg``. ``None`` (no terrain) passes.
    """
    if terrain_cfg is None:
        return
    from isaaclab.terrains import MeshPlaneTerrainCfg  # noqa: PLC0415

    kind = getattr(terrain_cfg, "terrain_type", None)
    if kind == "plane":
        return
    detail = f"terrain_type={kind!r}"
    if kind == "generator":
        generator = getattr(terrain_cfg, "terrain_generator", None)
        sub_terrains = getattr(generator, "sub_terrains", None) or {}
        uneven = sorted(name for name, sub in sub_terrains.items() if not isinstance(sub, MeshPlaneTerrainCfg))
        if sub_terrains and not uneven:
            return
        detail += f" with non-flat sub-terrains {uneven}" if uneven else " without sub-terrains"
    raise ValueError(
        "FAUNA_NEWTON_CONTACTS=mujoco collides the terrain as an infinite plane at z = 0, but this env's "
        f"terrain is not flat ({detail}): the robot would walk on the plane while its sensors read the "
        "terrain. Use flat terrain (environment.terrain_type: flat) or FAUNA_NEWTON_CONTACTS=newton."
    )


def install_mujoco_plane_ground() -> None:
    """Collide the flat terrain as a plane when MuJoCo-Warp generates the contacts.

    MuJoCo collides every mesh as its convex hull. The hull of Lab's flat generated terrain
    mesh is not its surface (the border keeps vertices at z=-1), so with MuJoCo contacts
    the robot is pushed off it. The terrain mesh keeps its USD prim, which the ray casters
    read, but loses its collision flag; an infinite plane at z=0 with the mesh's contact
    material and margin takes its place. Only valid for flat terrain: :func:`require_flat_mujoco_ground`
    refuses any other terrain at env construction.
    """
    global _plane_installed
    if _plane_installed:
        return
    import newton  # noqa: PLC0415
    from isaaclab_newton.physics import NewtonManager  # noqa: PLC0415

    original = NewtonManager._prepare_builder_for_finalize.__func__

    def prepare(cls, builder):
        ground = [
            i
            for i, label in enumerate(builder.shape_label)
            if builder.shape_body[i] == -1 and str(label).startswith("/World/ground")
        ]
        if ground:
            for i in ground:
                builder.shape_flags[i] &= ~int(newton.ShapeFlags.COLLIDE_SHAPES)
            plane = builder.add_ground_plane(label="/World/ground/collision_plane")
            for name in vars(builder):
                values = getattr(builder, name)
                if name.startswith("shape_material_") and isinstance(values, list) and len(values) > plane:
                    values[plane] = values[ground[0]]
            builder.shape_margin[plane] = builder.shape_margin[ground[0]]
        original(cls, builder)

    NewtonManager._prepare_builder_for_finalize = classmethod(prepare)
    _plane_installed = True

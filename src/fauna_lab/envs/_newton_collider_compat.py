# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Newton 1.6.1 compatibility shim: import colliders authored on non-geometry prims.

PhysX accepts ``PhysicsCollisionAPI`` (with ``PhysicsMeshCollisionAPI``) on an ``Xform`` and builds
the collider from the meshes under it, with the authored ``physics:approximation``. Two authorings
do this:

* a plain collider ``Xform``, as an URDF import writes: ``<link>/collisions/<name>/<node>`` carries
  the collision APIs and its child ``Mesh`` the geometry. The shipped robot USDs author every
  collider this way;
* a ``PhysxMeshMergeCollisionAPI`` collider, whose ``collection:collisionmeshes`` names the meshes
  PhysX merges into one.

Newton's USD importer builds shapes from ``UsdPhysics`` collision shapes, which are geometry prims
only. It skips both authorings ("CollisionAPI applied to an unknown UsdGeomGPrim type"), so it
imports the robot without its colliders and the robot falls through the ground.

:func:`install_newton_xform_colliders` wraps ``newton.ModelBuilder.add_usd``: before the import it
replaces every enabled collider on a non-geometry prim under ``root_path`` with one Mesh collider
that Newton reads (:func:`resolve_xform_colliders`). PhysX parses the original authoring.

Stands in for Newton's importer reading these colliders itself. Remove once the pinned Newton does.
"""

from __future__ import annotations

import functools
import logging

logger = logging.getLogger(__name__)

MESH_MERGE_API = "PhysxMeshMergeCollisionAPI"
MESH_MERGE_COLLECTION = "collisionmeshes"
MERGED_COLLIDER_NAME = "newton_merged_collider"

# Collider attributes and API schemas that move from the collider prim onto the merged mesh, so the
# margin / gap / approximation settings Newton's schema resolvers read are preserved.
_COLLIDER_ATTR_PREFIXES = ("physics:", "physxCollision:", "physxConvex", "physxMeshMerge", "newton:", "mjc:")
_COLLIDER_SKIP_ATTRS = ("physics:simulationOwner",)

_installed = False


def _api_schemas(prim) -> list[str]:
    """Applied API schema names, including ones whose schema plugin is not registered (PhysxSchema)."""
    names = list(prim.GetAppliedSchemas())
    list_op = prim.GetMetadata("apiSchemas")
    if list_op is not None:
        names += [name for name in list_op.ApplyOperations([]) if name not in names]
    return names


def _is_xform_collider(prim) -> bool:
    from pxr import UsdGeom, UsdPhysics  # noqa: PLC0415

    return prim.HasAPI(UsdPhysics.CollisionAPI) and not prim.IsA(UsdGeom.Gprim)


def _member_meshes(prim) -> list:
    """Meshes PhysX builds ``prim``'s collider from: its ``collisionmeshes`` collection, else every descendant mesh."""
    from pxr import Usd, UsdGeom, UsdPhysics  # noqa: PLC0415

    collection = Usd.CollectionAPI(prim, MESH_MERGE_COLLECTION)
    if MESH_MERGE_API in _api_schemas(prim) and collection.GetIncludesRel().HasAuthoredTargets():
        query = collection.ComputeMembershipQuery()
        candidates = Usd.CollectionAPI.ComputeIncludedObjects(query, prim.GetStage())
    else:
        candidates = Usd.PrimRange(prim, Usd.TraverseInstanceProxies())
    meshes = []
    for obj in candidates:
        member = obj.GetPrim() if hasattr(obj, "GetPrim") else obj
        if member == prim or not member.IsA(UsdGeom.Mesh) or member.HasAPI(UsdPhysics.CollisionAPI):
            continue
        meshes.append(member)
    return meshes


def _merge_into(prim, meshes, stage):
    """Author one Mesh under ``prim`` holding ``meshes`` in ``prim``'s frame."""
    import numpy as np  # noqa: PLC0415
    from pxr import Sdf, UsdGeom, Vt  # noqa: PLC0415

    xform_cache = UsdGeom.XformCache()
    to_local = xform_cache.GetLocalToWorldTransform(prim).GetInverse()
    points, counts, indices = [], [], []
    offset = 0
    for mesh_prim in meshes:
        mesh = UsdGeom.Mesh(mesh_prim)
        mesh_points = np.asarray(mesh.GetPointsAttr().Get() or [], dtype=np.float64).reshape(-1, 3)
        # Gf matrices act on row vectors: p' = [p, 1] @ M.
        mesh_to_local = np.asarray(xform_cache.GetLocalToWorldTransform(mesh_prim) * to_local)
        points.append(mesh_points @ mesh_to_local[:3, :3] + mesh_to_local[3, :3])
        counts.append(np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], dtype=np.int32))
        indices.append(np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], dtype=np.int32) + offset)
        offset += len(mesh_points)

    merged = UsdGeom.Mesh.Define(stage, prim.GetPath().AppendChild(MERGED_COLLIDER_NAME))
    merged.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.concatenate(points).astype(np.float32)))
    merged.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.concatenate(counts)))
    merged.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.concatenate(indices)))
    merged.CreatePurposeAttr(UsdGeom.Tokens.guide)
    merged_prim = merged.GetPrim()
    for schema in _api_schemas(prim):
        if "Collision" in schema and schema != MESH_MERGE_API:
            merged_prim.AddAppliedSchema(schema)
    for attr in prim.GetAuthoredAttributes():
        name = attr.GetName()
        if name.startswith(_COLLIDER_ATTR_PREFIXES) and name not in _COLLIDER_SKIP_ATTRS:
            merged_prim.CreateAttribute(name, attr.GetTypeName(), custom=attr.IsCustom()).Set(attr.Get())
    physics_material = prim.GetRelationship("material:binding:physics")
    if physics_material and physics_material.GetTargets():
        merged_prim.CreateRelationship("material:binding:physics").SetTargets(physics_material.GetTargets())
    prim.CreateAttribute("physics:collisionEnabled", Sdf.ValueTypeNames.Bool).Set(False)
    return merged_prim


def resolve_xform_colliders(stage, root_path: str = "/") -> list[str]:
    """Replace each enabled collider on a non-geometry prim under ``root_path`` with one Mesh collider.

    The merged mesh is ``<collider>/newton_merged_collider``: the member meshes in the collider
    prim's frame, with its collision API schemas and attributes, and ``guide`` purpose so it is not
    drawn. The original prim gets ``physics:collisionEnabled = false``, which also makes a second
    call a no-op. Colliders under an instance proxy cannot be edited and are left as authored.

    Returns:
        Paths of the merged colliders authored.
    """
    from pxr import Usd, UsdPhysics  # noqa: PLC0415

    root = stage.GetPrimAtPath(root_path)
    if not root:
        return []
    found = [
        prim
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies())
        if _is_xform_collider(prim) and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
    ]
    authored = []
    for prim in found:
        if prim.IsInstanceProxy():
            logger.warning("Collider %s is an instance proxy; Newton imports no shape for it.", prim.GetPath())
            continue
        meshes = _member_meshes(prim)
        if not meshes:
            continue
        authored.append(str(_merge_into(prim, meshes, stage).GetPath()))
    return authored


def install_newton_xform_colliders() -> None:
    """Wrap ``newton.ModelBuilder.add_usd`` to run :func:`resolve_xform_colliders` on a stage source.

    Idempotent. A no-op when Newton is not importable.
    """
    global _installed
    if _installed:
        return
    try:
        from newton import ModelBuilder  # noqa: PLC0415
        from pxr import Usd  # noqa: PLC0415
    except ImportError:
        return

    original_add_usd = ModelBuilder.add_usd

    @functools.wraps(original_add_usd)
    def add_usd(self, source, *args, **kwargs):
        if isinstance(source, Usd.Stage):
            resolve_xform_colliders(source, kwargs.get("root_path", "/"))
        return original_add_usd(self, source, *args, **kwargs)

    ModelBuilder.add_usd = add_usd
    _installed = True

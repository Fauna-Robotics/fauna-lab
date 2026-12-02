# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pxr import Gf, Usd, UsdGeom, UsdPhysics


def pose_from_matrix(m: Gf.Matrix4d) -> dict[str, Any]:
    """Decompose ``m`` into translation + xyzw orientation (Lab v3 convention)."""
    tf = Gf.Transform(m)
    t = tf.GetTranslation()
    q = tf.GetRotation().GetQuat()
    x, y, z = q.GetImaginary()
    w = q.GetReal()
    return {
        "translation": (float(t[0]), float(t[1]), float(t[2])),
        "orientation": (float(x), float(y), float(z), float(w)),
    }


def rigid_body_names_in_usd(usd_path: str) -> set[str]:
    """Base names of every prim carrying ``UsdPhysics.RigidBodyAPI`` in ``usd_path``."""
    stage = Usd.Stage.Open(usd_path)
    if stage is None:
        raise ValueError(f"Failed to open stage: {usd_path}")
    return {prim.GetName() for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI)}


def frame_pose_in_body(body: Usd.Prim, frame_names: Sequence[str]) -> dict[str, Any]:
    """Pose in ``body``'s frame of the prim named by the first of ``frame_names`` found.

    The prim is looked for in ``body``'s subtree, then in its parent's, so it may be a
    non-rigid Xform nested under the body or a link next to it. The subtree it is found in
    must hold exactly one prim of that name. The pose comes from the authored world
    transforms.

    Returns ``{"translation": (x, y, z), "orientation": (x, y, z, w)}``.
    """
    predicate = Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)
    for root in (body, body.GetParent()):
        found: dict[str, list[Usd.Prim]] = {name: [] for name in frame_names}
        for prim in Usd.PrimRange(root, predicate):
            if prim.GetName() in found:
                found[prim.GetName()].append(prim)
        for name in frame_names:
            matches = found[name]
            if not matches:
                continue
            if len(matches) > 1:
                paths = [str(p.GetPath()) for p in matches[:4]]
                raise ValueError(
                    f"Expected one prim named '{name}' under {root.GetPath()}, found {len(matches)}: {paths}."
                )
            cache = UsdGeom.XformCache(Usd.TimeCode.Default())
            # USD matrices are row-vector: frame_world = rel * body_world.
            rel = cache.GetLocalToWorldTransform(matches[0]) * cache.GetLocalToWorldTransform(body).GetInverse()
            return pose_from_matrix(rel)
    raise ValueError(f"No prim named any of {list(frame_names)} under {body.GetParent().GetPath()}.")

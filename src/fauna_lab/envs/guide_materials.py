# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Materials bound only to guide geometry, dropped from asset USDs as the scene spawns them.

Kit's rendering apps (cameras, a GUI) populate every env's prims into Fabric for the RTX renderer, materials
included, so a material bound only to geometry that never renders (``guide`` purpose: collision meshes) still
costs host memory once per env. The URDF importer gives each collision mesh its own OmniPBR: a Sprout's 88 add
~7 GB at 1024 envs.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Generator, Iterator
from typing import Any

from pxr import Pcp, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade


def _with_emptied_containers(stage: Usd.Stage, dropped: set[Sdf.Path]) -> set[Sdf.Path]:
    """``dropped``, each Scope or typeless prim left holding only dropped prims standing in for its children.

    Kit populates every active prim of every env, ~3 KB each, so an emptied ``Looks`` scope still costs memory.
    """
    result = set(dropped)
    ancestors = {ancestor for path in dropped for ancestor in path.GetParentPath().GetAncestorsRange()}
    ancestors.discard(Sdf.Path.absoluteRootPath)
    for path in sorted(ancestors, key=lambda path: -path.pathElementCount):
        prim = stage.GetPrimAtPath(path)
        if prim.GetTypeName() not in ("", "Scope") or prim.GetAppliedSchemas():
            continue
        children = {child.GetPath() for child in prim.GetAllChildren()}
        if children and children <= result:
            result = (result - children) | {path}
    return result


def strip_guide_materials(layer: Sdf.Layer) -> int:
    """Deactivate, in ``layer``, every material bound only to guide geometry, and block those bindings.

    The edit stays in memory, so every stage composing ``layer`` sees it: a scene that references it once per env
    pays for it once. Saving ``layer`` writes the edit to its file. Materials with ``UsdPhysics.MaterialAPI`` stay,
    as physics falls back to a geometry's all-purpose binding. A Scope left holding only such materials is
    deactivated in their place. Returns the number of materials deactivated.
    """
    stage = Usd.Stage.Open(layer)
    guide_bindings: dict[Sdf.Path, set[Sdf.Path]] = {}
    kept: set[Sdf.Path] = set()
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdGeom.Gprim):
            geometry = prim
        elif prim.IsA(UsdGeom.Subset):
            geometry = prim.GetParent()
        else:
            continue
        binding_api = UsdShade.MaterialBindingAPI(prim)
        # Each renderer resolves its own purpose (RTX full, Newton's shape colors all-purpose), so every purpose's
        # material stays. An instance proxy's binding cannot be blocked, so its materials stay too.
        if prim.IsInstanceProxy() or UsdGeom.Imageable(geometry).ComputePurpose() != UsdGeom.Tokens.guide:
            for purpose in (UsdShade.Tokens.full, UsdShade.Tokens.preview, UsdShade.Tokens.allPurpose):
                material, _ = binding_api.ComputeBoundMaterial(purpose)
                if material:
                    kept.add(material.GetPath())
            continue
        material, binding = binding_api.ComputeBoundMaterial()
        if material and not material.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
            guide_bindings.setdefault(material.GetPath(), set()).add(binding.GetPath())
    unused = guide_bindings.keys() - kept
    deactivated = _with_emptied_containers(stage, unused)
    with Sdf.ChangeBlock():
        for path in unused:
            for binding in guide_bindings[path]:
                owner = Sdf.CreatePrimInLayer(layer, binding.GetPrimPath())
                spec = owner.relationships.get(binding.name) or Sdf.RelationshipSpec(owner, binding.name, custom=False)
                spec.targetPathList.ClearEditsAndMakeExplicit()
        for path in deactivated:
            Sdf.CreatePrimInLayer(layer, path).active = False
    return len(unused)


def _referenced_layers(root: Usd.Prim) -> Iterator[Sdf.Layer]:
    """Root layers of the references and payloads that compose the prims under ``root``."""
    own = set(root.GetStage().GetLayerStack())
    prims = iter(Usd.PrimRange(root))
    for prim in prims:
        if not (prim.HasAuthoredReferences() or prim.HasAuthoredPayloads()):
            continue
        prims.PruneChildren()
        for node in prim.GetPrimIndex().rootNode.children:
            if node.arcType in (Pcp.ArcTypeReference, Pcp.ArcTypePayload) and node.layerStack.layers[0] not in own:
                yield node.layerStack.layers[0]


def _spawner_cfgs(cfg: Any) -> Iterator[Any]:
    """Each distinct ``spawn`` cfg with a ``func`` under the config tree ``cfg``."""
    seen: set[int] = set()
    stack = [cfg]
    while stack:
        obj = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, dict):
            stack.extend(obj.values())
        elif isinstance(obj, (list, tuple)):
            stack.extend(obj)
        elif hasattr(obj, "__dataclass_fields__") and not isinstance(obj, type):
            spawn = getattr(obj, "spawn", None)
            if callable(getattr(spawn, "func", None)) and id(spawn) not in seen:
                seen.add(id(spawn))
                yield spawn
            stack.extend(vars(obj).values())


@contextlib.contextmanager
def guide_materials_dropped_at_spawn(scene_cfg: Any) -> Generator[None]:
    """Make every spawner in ``scene_cfg`` run :func:`strip_guide_materials` on the USDs it references, right
    after it spawns: before the scene clones the asset, and before physics and the renderer read the stage."""
    stripped: set[str] = set()

    def stripping(func: Callable) -> Callable:
        def spawn(prim_path, cfg, *args, **kwargs):
            prim = func(prim_path, cfg, *args, **kwargs)
            if not prim:
                return prim
            # A multi-asset spawner authors each variant's prototype in its own env and returns the first.
            paths = [path for path in getattr(cfg, "spawn_paths", None) or () if path] or [prim.GetPath()]
            for root in map(prim.GetStage().GetPrimAtPath, paths):
                for layer in _referenced_layers(root):
                    if layer.identifier not in stripped:
                        stripped.add(layer.identifier)
                        try:
                            count = strip_guide_materials(layer)
                        except Exception as error:
                            raise RuntimeError(f"Could not drop guide materials from {layer.identifier}") from error
                        if count:
                            print(f"[INFO] {layer.identifier}: dropped {count} materials bound only to guide geometry")
            return prim

        return spawn

    originals = [(spawn_cfg, spawn_cfg.func) for spawn_cfg in _spawner_cfgs(scene_cfg)]
    for spawn_cfg, func in originals:
        spawn_cfg.func = stripping(func)
    try:
        yield
    finally:
        for spawn_cfg, func in originals:
            spawn_cfg.func = func

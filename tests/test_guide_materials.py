# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import pytest

pytest.importorskip("pxr")
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402

from fauna_lab.envs.guide_materials import guide_materials_dropped_at_spawn, strip_guide_materials  # noqa: E402

ENVS = [f"/World/envs/env_{i}" for i in range(3)]


def _asset() -> Sdf.Layer:
    """A robot link with a visual mesh and guide-purpose collision meshes bound to four kinds of material."""
    stage = Usd.Stage.CreateInMemory()
    robot = UsdGeom.Xform.Define(stage, "/robot")
    stage.SetDefaultPrim(robot.GetPrim())

    def material(path: str, physics: bool = False) -> UsdShade.Material:
        mat = UsdShade.Material.Define(stage, path)
        UsdShade.Shader.Define(stage, f"{path}/Shader")
        if physics:
            UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        return mat

    def mesh(path: str, mat: UsdShade.Material, guide: bool) -> None:
        geom = UsdGeom.Mesh.Define(stage, path)
        if guide:
            geom.CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(mat)

    visual = material("/robot/Looks/visual")
    mesh("/robot/link/visual", visual, guide=False)
    mesh("/robot/link/collisions/own", material("/robot/link/collisions/Looks/own"), guide=True)
    mesh("/robot/link/collisions/shared", visual, guide=True)
    mesh("/robot/link/collisions/physics", material("/robot/link/collisions/Looks/physics", physics=True), guide=True)
    # Guide geometry inheriting its binding from an ancestor.
    UsdShade.MaterialBindingAPI.Apply(stage.DefinePrim("/robot/link/inherited")).Bind(
        material("/robot/link/inherited/Looks/inherited")
    )
    UsdGeom.Mesh.Define(stage, "/robot/link/inherited/mesh").CreatePurposeAttr(UsdGeom.Tokens.guide)
    layer = Sdf.Layer.CreateAnonymous(".usda")
    layer.TransferContent(stage.GetRootLayer())
    return layer


def _scene(asset: Sdf.Layer) -> Usd.Stage:
    stage = Usd.Stage.CreateInMemory()
    for env in ENVS:
        stage.DefinePrim(f"{env}/Robot").GetReferences().AddReference(asset.identifier)
    return stage


def _bound(stage: Usd.Stage, path: str) -> str | None:
    material, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(path)).ComputeBoundMaterial()
    return str(material.GetPath()) if material else None


def test_strips_materials_bound_only_to_guide_geometry():
    asset = _asset()
    scene = _scene(asset)

    assert strip_guide_materials(asset) == 2

    for env in ENVS:
        robot = f"{env}/Robot"
        assert _bound(scene, f"{robot}/link/collisions/own") is None
        assert _bound(scene, f"{robot}/link/inherited/mesh") is None
        assert not scene.GetPrimAtPath(f"{robot}/link/collisions/Looks/own").IsActive()
        # The scope left holding only the dropped material goes with it; the one still holding the physics
        # material stays.
        assert not scene.GetPrimAtPath(f"{robot}/link/inherited/Looks").IsActive()
        assert scene.GetPrimAtPath(f"{robot}/link/collisions/Looks").IsActive()
        # A material a rendered mesh uses, and a physics material, stay bound and active.
        assert scene.GetPrimAtPath(f"{robot}/link/collisions/Looks/physics").IsActive()
        assert _bound(scene, f"{robot}/link/visual") == f"{robot}/Looks/visual"
        assert _bound(scene, f"{robot}/link/collisions/shared") == f"{robot}/Looks/visual"
        assert _bound(scene, f"{robot}/link/collisions/physics") == f"{robot}/link/collisions/Looks/physics"
    # Edited once, in the asset: the scene's own layer holds no per-env copy.
    assert not scene.GetRootLayer().GetPrimAtPath(f"{ENVS[0]}/Robot/link")


def test_keeps_materials_rendered_through_an_instance_or_either_purpose():
    stage = Usd.Stage.CreateInMemory()
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/robot").GetPrim())
    names = ("instanced", "full", "all")
    instanced, full, all_purpose = (UsdShade.Material.Define(stage, f"/robot/Looks/{name}") for name in names)
    # A flattened importer USD: the instance's prototype is a root-level over.
    UsdGeom.Mesh.Define(stage, "/prototype/mesh")
    stage.GetRootLayer().GetPrimAtPath("/prototype").specifier = Sdf.SpecifierOver
    visual = stage.DefinePrim("/robot/link/visual")
    visual.GetReferences().AddInternalReference("/prototype")
    visual.SetInstanceable(True)
    UsdShade.MaterialBindingAPI.Apply(visual).Bind(instanced)
    mesh = UsdShade.MaterialBindingAPI.Apply(UsdGeom.Mesh.Define(stage, "/robot/link/mesh").GetPrim())
    mesh.Bind(all_purpose)
    mesh.Bind(full, materialPurpose=UsdShade.Tokens.full)
    for material in (instanced, full, all_purpose):
        collision = UsdGeom.Mesh.Define(stage, f"/robot/link/collisions/{material.GetPrim().GetName()}")
        collision.CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdShade.MaterialBindingAPI.Apply(collision.GetPrim()).Bind(material)
    layer = Sdf.Layer.CreateAnonymous(".usda")
    layer.TransferContent(stage.GetRootLayer())

    assert strip_guide_materials(layer) == 0


@dataclass
class _SpawnCfg:
    func: Callable
    spawn_paths: list[str] | None = None


@dataclass
class _AssetCfg:
    spawn: _SpawnCfg


@dataclass
class _SceneCfg:
    robot: _AssetCfg
    others: dict = field(default_factory=dict)


def test_dropped_at_spawn_strips_each_spawned_asset_and_restores_the_spawner():
    asset = _asset()
    scene = Usd.Stage.CreateInMemory()

    def spawn(prim_path, _cfg, **_kwargs):
        prim = scene.DefinePrim(prim_path)
        prim.GetReferences().AddReference(asset.identifier)
        return prim

    cfg = _SceneCfg(robot=_AssetCfg(_SpawnCfg(spawn)), others={"same_spawner": [_AssetCfg(_SpawnCfg(spawn))]})
    other = cfg.others["same_spawner"][0].spawn
    with guide_materials_dropped_at_spawn(cfg):
        assert cfg.robot.spawn.func is not spawn
        assert other.func is not spawn
        cfg.robot.spawn.func(f"{ENVS[0]}/Robot", cfg.robot.spawn)
        other.func(f"{ENVS[1]}/Robot", other)
    assert cfg.robot.spawn.func is spawn
    assert other.func is spawn

    for env in ENVS[:2]:
        assert _bound(scene, f"{env}/Robot/link/collisions/own") is None
        assert _bound(scene, f"{env}/Robot/link/visual") == f"{env}/Robot/Looks/visual"


def test_dropped_at_spawn_strips_every_variant_of_a_multi_asset_spawner():
    # Isaac Lab authors each variant's prototype in the first env that uses it.
    variants = {f"{env}/Robot": _asset() for env in ENVS}
    scene = Usd.Stage.CreateInMemory()

    def spawn(_prim_path, cfg, **_kwargs):
        for path in cfg.spawn_paths:
            scene.DefinePrim(path).GetReferences().AddReference(variants[path].identifier)
        return scene.GetPrimAtPath(cfg.spawn_paths[0])

    cfg = _SceneCfg(robot=_AssetCfg(_SpawnCfg(spawn, spawn_paths=list(variants))))
    with guide_materials_dropped_at_spawn(cfg):
        cfg.robot.spawn.func("/World/envs/env_.*/Robot", cfg.robot.spawn)

    for path in variants:
        assert _bound(scene, f"{path}/link/collisions/own") is None

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Newton physics cfg: the registered cfg modifiers run on the cfg :func:`newton_physics` builds."""

from __future__ import annotations

import sys
import types

import pytest

from fauna_lab.envs import (
    _camera_convention_compat,
    _default_gains_compat,
    _default_snapshot_compat,
    _newton_collider_compat,
    _newton_compat,
    _quat_apply_compat,
    physics_backend,
)


class _Cfg(types.SimpleNamespace):
    pass


@pytest.fixture(autouse=True)
def _newton_without_isaaclab(monkeypatch):
    """Stand in for ``isaaclab_newton.physics`` and the simulator patches, which need Isaac Lab."""
    module = types.ModuleType("isaaclab_newton.physics")
    for name in ("MJWarpSolverCfg", "NewtonCfg", "NewtonCollisionPipelineCfg", "NewtonShapeCfg"):
        setattr(module, name, type(name, (_Cfg,), {}))
    monkeypatch.setitem(sys.modules, "isaaclab_newton", types.ModuleType("isaaclab_newton"))
    monkeypatch.setitem(sys.modules, "isaaclab_newton.physics", module)
    for compat, name in [
        (_camera_convention_compat, "install_camera_convention_full_fp32"),
        (_quat_apply_compat, "install_quat_apply_pair_rows"),
        (_newton_compat, "install_mujoco_mesh_shell_inertia"),
        (_newton_collider_compat, "install_newton_xform_colliders"),
        (_newton_compat, "install_mujoco_plane_ground"),
        (_default_gains_compat, "install_default_gains_from_actuators"),
        (_default_snapshot_compat, "install_default_snapshot_at_init"),
    ]:
        monkeypatch.setattr(compat, name, lambda: None)
    monkeypatch.setattr(physics_backend, "NEWTON_INSTALL_HOOKS", [])
    monkeypatch.setattr(physics_backend, "NEWTON_CFG_MODIFIERS", [])
    monkeypatch.delenv(physics_backend.NEWTON_CONTACTS_ENV_VAR, raising=False)
    physics_backend.newton_uses_mujoco_contacts.cache_clear()
    yield
    physics_backend.newton_uses_mujoco_contacts.cache_clear()


def test_no_modifiers_keep_the_built_cfg():
    cfg = physics_backend.newton_physics(njmax=1600, nconmax=800)
    assert (cfg.solver_cfg.njmax, cfg.solver_cfg.nconmax) == (1600, 800)
    assert cfg.default_shape_cfg.margin == 0.01


def test_modifiers_run_in_registration_order_on_the_built_cfg():
    seen = []

    def first(cfg):
        seen.append(("first", cfg.solver_cfg.njmax))
        cfg.solver_cfg.njmax *= 2

    def second(cfg):
        seen.append(("second", cfg.solver_cfg.njmax))
        cfg.num_substeps = 2

    physics_backend.NEWTON_CFG_MODIFIERS.extend([first, second])
    cfg = physics_backend.newton_physics(njmax=100)
    assert seen == [("first", 100), ("second", 200)]
    assert (cfg.solver_cfg.njmax, cfg.num_substeps) == (200, 2)


def test_a_returned_cfg_replaces_the_built_one():
    replacement = _Cfg(solver_cfg=_Cfg(njmax=7))
    received = []
    physics_backend.NEWTON_CFG_MODIFIERS.extend([lambda cfg: replacement, received.append])
    assert physics_backend.newton_physics() is replacement
    assert received == [replacement]


def test_backend_physics_applies_the_modifiers_on_newton(monkeypatch):
    monkeypatch.setenv(physics_backend.PHYSICS_BACKEND_ENV_VAR, "newton")
    physics_backend.physics_backend.cache_clear()
    try:
        physics_backend.NEWTON_CFG_MODIFIERS.append(lambda cfg: setattr(cfg, "debug_mode", True))
        assert physics_backend.backend_physics(newton={"njmax": 1}).debug_mode is True
    finally:
        physics_backend.physics_backend.cache_clear()

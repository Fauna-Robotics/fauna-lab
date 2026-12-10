# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU PhysX turns on Fabric transform updates before warm-up when a Kit visualizer records frames."""

from __future__ import annotations

import sys
import types

import pytest

from fauna_lab.envs import _cpu_fabric_compat as compat


class _Sim:
    def __init__(self, visualizer_types):
        self._types = visualizer_types
        self.settings = {compat.FABRIC_UPDATE_SETTING: False}

    def resolve_visualizer_types(self):
        return list(self._types)

    def set_setting(self, name, value):
        self.settings[name] = value


@pytest.fixture
def physx(monkeypatch):
    """Stand-ins for ``PhysicsManager`` and ``PhysxManager``; returns ``(PhysicsManager, PhysxManager)``."""

    class PhysicsManager:
        _sim = None
        _device = "cpu"

        @classmethod
        def get_device(cls):
            return cls._device

    class PhysxManager(PhysicsManager):
        _warmup_needed = True
        _fabric = object()
        setting_at_warmup = []

        @classmethod
        def _warmup_and_create_views(cls):
            cls.setting_at_warmup.append(PhysicsManager._sim.settings[compat.FABRIC_UPDATE_SETTING])
            cls._warmup_needed = False

    physics = types.ModuleType("isaaclab.physics")
    physics.PhysicsManager = PhysicsManager
    manager = types.ModuleType("isaaclab_physx.physics.physx_manager")
    manager.PhysxManager = PhysxManager
    for name in ("isaaclab", "isaaclab_physx", "isaaclab_physx.physics"):
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "isaaclab.physics", physics)
    monkeypatch.setitem(sys.modules, "isaaclab_physx.physics.physx_manager", manager)
    monkeypatch.setattr(compat, "_installed", False)
    compat.install_cpu_fabric_updates_for_kit()
    compat.install_cpu_fabric_updates_for_kit()
    return PhysicsManager, PhysxManager


@pytest.mark.parametrize(
    ("device", "visualizers", "fabric", "expected"),
    [
        ("cpu", ["kit"], True, True),
        ("cpu", ["newton", "kit"], True, True),
        ("cpu", [], True, False),
        ("cpu", ["newton"], True, False),
        ("cuda:0", ["kit"], True, False),
        ("cpu", ["kit"], False, False),
    ],
)
def test_setting_is_on_at_warmup_only_for_cpu_kit_with_fabric(physx, device, visualizers, fabric, expected):
    physics_manager, physx_manager = physx
    physics_manager._sim = _Sim(visualizers)
    physics_manager._device = device
    physx_manager._fabric = object() if fabric else None
    physx_manager._warmup_and_create_views()
    assert physx_manager.setting_at_warmup == [expected]


def test_later_calls_leave_the_setting_alone(physx):
    physics_manager, physx_manager = physx
    physics_manager._sim = _Sim(["kit"])
    physx_manager._warmup_and_create_views()
    physics_manager._sim.settings[compat.FABRIC_UPDATE_SETTING] = False
    physx_manager._warmup_and_create_views()
    assert physx_manager.setting_at_warmup == [True, False]


def test_install_is_a_no_op_without_isaaclab_physx(monkeypatch):
    monkeypatch.setitem(sys.modules, "isaaclab_physx", None)
    monkeypatch.setattr(compat, "_installed", False)
    compat.install_cpu_fabric_updates_for_kit()
    assert compat._installed is False


def test_install_raises_when_physx_manager_module_moved(monkeypatch):
    physics = types.ModuleType("isaaclab.physics")
    physics.PhysicsManager = object
    for name in ("isaaclab", "isaaclab_physx", "isaaclab_physx.physics"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "isaaclab.physics", physics)
    monkeypatch.setitem(sys.modules, "isaaclab_physx.physics.physx_manager", None)
    monkeypatch.setattr(compat, "_installed", False)
    with pytest.raises(ImportError):
        compat.install_cpu_fabric_updates_for_kit()


@pytest.mark.parametrize("missing", ["_warmup_needed", "_fabric"])
def test_warmup_raises_when_physx_manager_state_moved(physx, missing):
    physics_manager, physx_manager = physx
    physics_manager._sim = _Sim(["kit"])
    delattr(physx_manager, missing)
    with pytest.raises(AttributeError):
        physx_manager._warmup_and_create_views()

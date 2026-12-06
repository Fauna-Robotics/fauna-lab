# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""The inference builder's ``environment.env_cfg_overrides``: applied as in training, then the eval-mode edits again;
one only the play env cfg refuses is skipped, any other refusal fails."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

from fauna_lab.envs.config_overrides import ConfigOverrideError
from fauna_lab.envs.utils import utils as env_utils

launchers = pytest.importorskip("fauna_lab.envs.launchers.base", reason="needs isaaclab")


@dataclass
class _Term:
    weight: float = 0.0


@dataclass
class _PlayRewards:
    task: _Term = field(default_factory=_Term)


@dataclass
class _TrainingRewards(_PlayRewards):
    speed_limit: _Term = field(default_factory=_Term)


@dataclass
class _Camera:
    height: int = 90


@dataclass
class _PlayCfg:
    camera: _Camera = field(default_factory=_Camera)
    rewards: _PlayRewards = field(default_factory=_PlayRewards)


@dataclass
class _TrainingCfg(_PlayCfg):
    rewards: _TrainingRewards = field(default_factory=_TrainingRewards)


@pytest.fixture
def registry(monkeypatch):
    """The training task's env cfg, from a stand-in registry that records each lookup."""
    lookups = []

    def load(task, entry_point):
        lookups.append((task, entry_point))
        return _TrainingCfg()

    monkeypatch.setattr(launchers, "load_cfg_from_registry", load)
    return lookups


def test_an_override_the_play_cfg_takes_is_applied(registry):
    cfg = _PlayCfg()
    launchers._apply_env_cfg_overrides(cfg, {"camera.height": 126, "rewards.task.weight": 2.0}, "Train-v0")
    assert cfg.camera.height == 126 and cfg.rewards.task.weight == 2.0
    assert not registry


def test_one_only_the_play_cfg_refuses_is_skipped(registry, capsys):
    cfg = _PlayCfg()
    launchers._apply_env_cfg_overrides(cfg, {"rewards.speed_limit.weight": -6000.0, "camera.height": 126}, "Train-v0")
    assert cfg.camera.height == 126
    assert registry == [("Train-v0", "env_cfg_entry_point")]
    assert "skips environment.env_cfg_overrides 'rewards.speed_limit.weight'" in capsys.readouterr().out


@pytest.mark.parametrize("overrides", [{"camera.heigth": 126}, {"camera.height": 126.5}])
def test_one_the_training_cfg_refuses_too_fails(registry, overrides):
    with pytest.raises(ConfigOverrideError, match=next(iter(overrides))):
        launchers._apply_env_cfg_overrides(_PlayCfg(), overrides, "Train-v0")


def test_without_a_training_task_a_refused_override_fails(registry):
    with pytest.raises(ConfigOverrideError, match="rewards.speed_limit.weight"):
        launchers._apply_env_cfg_overrides(_PlayCfg(), {"rewards.speed_limit.weight": -6000.0}, None)
    assert not registry


def test_the_eval_mode_current_cap_wins_over_an_override(registry, monkeypatch):
    robot = SimpleNamespace(max_total_current=1.0e9)
    scene = SimpleNamespace(robot=robot, terrain=SimpleNamespace(terrain_generator=None))
    cfg = SimpleNamespace(scene=scene, events=SimpleNamespace(), rewards=_PlayRewards(), decimation=4)
    monkeypatch.setattr(launchers, "ensure_tasks_registered", lambda: None)
    monkeypatch.setattr(launchers, "parse_env_cfg", lambda task, **kwargs: cfg)
    monkeypatch.setattr(env_utils, "ENV_BUILD_MODIFIERS", [])
    monkeypatch.setattr(env_utils, "ENV_CFG_MODIFIERS", [])
    overrides = {"scene.robot.max_total_current": 2000.0, "rewards.task.weight": 2.0}
    inference = {"task": "Play-v0", "device": "cpu", "num_envs": 1, "disable_fabric": False, "terrain_generator": {}}
    exp_cfg = {
        "environment": {"robot": {}, "seed": 0, "env_cfg_overrides": overrides},
        "inference": {**inference, "logging_decimation": 4, "max_total_current": 4000.0},
        "training": {"task": "Train-v0"},
    }
    launchers.build_inference_env_and_agent_cfg(exp_cfg)
    assert robot.max_total_current == 4000.0 and cfg.rewards.task.weight == 2.0

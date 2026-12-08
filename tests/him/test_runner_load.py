# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""``FaunaOnPolicyRunner.load`` unpickles tensors and plain containers only, and hands the checkpoint to its load hooks
before restoring it."""

from __future__ import annotations

import contextlib
import pickle
from types import SimpleNamespace

import pytest
import torch

runner_module = pytest.importorskip("fauna_lab.rl.fauna_on_policy_runner", reason="needs rsl_rl and isaaclab")
FaunaOnPolicyRunner = runner_module.FaunaOnPolicyRunner


class _Payload:
    def __reduce__(self):
        return (print, ("unpickled code ran",))


def _runner():
    loaded = {}

    def load_state_dict(state):
        loaded["model"] = state

    actor_critic = SimpleNamespace(load_state_dict=load_state_dict)
    runner = SimpleNamespace(
        device="cpu",
        alg=SimpleNamespace(actor_critic=actor_critic),
        empirical_normalization=False,
        rollout_engine=None,
        CHECKPOINT_SAFE_GLOBALS=FaunaOnPolicyRunner.CHECKPOINT_SAFE_GLOBALS,
    )
    return runner, loaded


def test_a_checkpoint_with_arbitrary_objects_is_refused(tmp_path):
    path = tmp_path / "model.pt"
    torch.save({"model_state_dict": {}, "infos": {"x": _Payload()}}, path)
    runner, loaded = _runner()
    with pytest.raises(pickle.UnpicklingError):
        FaunaOnPolicyRunner.load(runner, path, load_optimizer=False)
    assert not loaded


def test_tensors_and_containers_load(tmp_path):
    path = tmp_path / "model.pt"
    state = {"w": torch.ones(2)}
    torch.save({"model_state_dict": state, "iter": 3, "infos": {"curriculum_state": {"n": 1}}}, path)
    runner, loaded = _runner()
    # The stand-in runner lacks what load uses after the model weights.
    with contextlib.suppress(AttributeError):
        FaunaOnPolicyRunner.load(runner, path, load_optimizer=False)
    assert torch.equal(loaded["model"]["w"], state["w"])


def test_the_load_hooks_edit_the_checkpoint_before_it_is_restored(tmp_path, monkeypatch):
    path = tmp_path / "model.pt"
    torch.save({"model_state_dict": {"w": torch.ones(2)}, "iter": 3}, path)
    runner, loaded = _runner()
    calls = []

    def hook(hook_runner, loaded_dict, hook_path):
        calls.append((hook_runner, hook_path))
        loaded_dict["model_state_dict"]["w"] *= 2

    monkeypatch.setattr(runner_module, "CHECKPOINT_LOAD_HOOKS", [hook])
    with contextlib.suppress(AttributeError):
        FaunaOnPolicyRunner.load(runner, path, load_optimizer=False)
    assert calls == [(runner, path)]
    assert torch.equal(loaded["model"]["w"], torch.full((2,), 2.0))

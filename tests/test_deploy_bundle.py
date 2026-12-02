# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""The bundle validator accepts what the exporter writes and names each way a bundle can break."""

from __future__ import annotations

import json
from pathlib import Path

import onnx
import pytest
from onnx import TensorProto, helper

from fauna_lab.deploy import (
    BUNDLE_SCHEMA_VERSION,
    CONTROL_DT_S,
    BundleValidationError,
    file_sha256,
    prune_unused_graph_inputs,
    validate_bundle,
)

INPUTS = ["base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "velocity_commands"]
CARRY = {"last_actions": [1, 2]}
OUTPUTS = ["actions", "motor_targets", "stiffness", "damping", "updated_last_actions"]


def _write_graph(path: Path, inputs: list[str], outputs: list[str]) -> None:
    graph_inputs = [helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, 2]) for n in inputs]
    graph_outputs = [helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, 2]) for n in outputs]
    nodes = [helper.make_node("Identity", [inputs[0]], [name]) for name in outputs]
    model = helper.make_model(helper.make_graph(nodes, "policy", graph_inputs, graph_outputs))
    onnx.save(model, str(path))


def _settings(**overrides) -> dict:
    settings = {
        "bundle_schema_version": BUNDLE_SCHEMA_VERSION,
        "control_dt": CONTROL_DT_S,
        "robot_generation": "sprout",
        "use_onnx": True,
        "use_tensorrt": False,
        "policy_inputs": INPUTS,
        "policy_outputs": OUTPUTS,
        "carry": CARRY,
        "policy_joint_names": ["left_hip_pitch_joint", "left_shoulder_pitch_joint"],
        "default_pose": [0.1, 0.1],
        "default_pose_kp": [30.0, 30.0],
        "default_pose_kd": [1.0, 2.0],
        "joint_pos_action_scale": 0.25,
        "vx_range": [-0.5, 0.5],
        "vy_range": [-0.5, 0.5],
        "wz_range": [-1.0, 1.0],
    }
    settings.update(overrides)
    return settings


@pytest.fixture
def bundle(tmp_path: Path):
    def make(settings: dict | None = None, graph_inputs=None, graph_outputs=None, metadata=None) -> Path:
        _write_graph(
            tmp_path / "policy.onnx",
            graph_inputs if graph_inputs is not None else INPUTS + list(CARRY),
            graph_outputs if graph_outputs is not None else OUTPUTS,
        )
        (tmp_path / "settings.json").write_text(json.dumps(settings if settings is not None else _settings()))
        meta = {"onnx_sha256": file_sha256(tmp_path / "policy.onnx")} if metadata is None else metadata
        (tmp_path / "metadata.json").write_text(json.dumps(meta))
        return tmp_path

    return make


def _problems(path: Path) -> str:
    with pytest.raises(BundleValidationError) as e:
        validate_bundle(path)
    return str(e.value)


def test_valid_bundle_passes(bundle):
    validate_bundle(bundle())


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"bundle_schema_version": 0}, "bundle_schema_version"),
        ({"control_dt": 0.01}, "control_dt"),
        ({"robot_generation": "unknown"}, "robot_generation"),
        ({"policy_inputs": [*INPUTS, "quat"]}, "not observations the runtime computes"),
        ({"policy_outputs": ["motor_targets", "stiffness"]}, "missing ['damping']"),
        ({"default_pose_kp": [30.0]}, "default_pose_kp has 1 entries"),
        ({"default_pose_kd": [2.0, -1.0]}, "negative gain"),
        ({"vx_range": [0.5, -0.5]}, "ordered low to high"),
        ({"use_onnx": False}, "ONNX policies only"),
    ],
)
def test_settings_problems_are_named(bundle, overrides, message):
    assert message in _problems(bundle(_settings(**overrides)))


def test_gains_are_not_capped(bundle):
    validate_bundle(bundle(_settings(default_pose_kp=[100.0, 100.0], default_pose_kd=[10.0, 10.0])))


def test_graph_input_not_fed_is_rejected(bundle):
    path = bundle(graph_inputs=[*INPUTS, *CARRY, "unlisted_input"])
    assert "'unlisted_input' is neither in policy_inputs nor a carry" in _problems(path)


def test_declared_output_missing_from_graph_is_rejected(bundle):
    path = bundle(graph_outputs=["actions", "motor_targets", "stiffness", "updated_last_actions"])
    assert "'damping', which is not an output" in _problems(path)


def test_carry_without_updated_output_is_rejected(bundle):
    path = bundle(
        _settings(policy_outputs=["actions", "motor_targets", "stiffness", "damping"]),
        graph_outputs=["actions", "motor_targets", "stiffness", "damping"],
    )
    assert "no 'updated_last_actions' output" in _problems(path)


def test_onnx_hash_mismatch_is_rejected(bundle):
    assert "does not match metadata.json onnx_sha256" in _problems(bundle(metadata={"onnx_sha256": "0" * 64}))


def test_missing_files_are_listed(tmp_path):
    message = _problems(tmp_path)
    for name in ("settings.json", "metadata.json", "policy.onnx"):
        assert f"{name} is missing" in message


def test_prune_drops_only_unread_inputs(tmp_path):
    path = tmp_path / "policy.onnx"
    _write_graph(path, [*INPUTS, "root_pos_w"], OUTPUTS)
    assert prune_unused_graph_inputs(path) == [name for name in [*INPUTS, "root_pos_w"] if name != INPUTS[0]]
    assert [i.name for i in onnx.load(str(path)).graph.input] == [INPUTS[0]]
    assert prune_unused_graph_inputs(path) == []

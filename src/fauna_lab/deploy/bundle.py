# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate an exported policy bundle against the deploy bundle contract.

A bundle is a directory holding ``policy.onnx`` (plus ``policy.onnx.data`` when the weights are
stored externally), ``settings.json`` and ``metadata.json``. See ``README.md`` next to this file for
the field reference. This module reports a bundle's problems on the training machine, before the
bundle reaches a robot.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

BUNDLE_SCHEMA_VERSION = 1

# The runtime's inference loop period. Training must step the policy at the same rate.
CONTROL_DT_S = 0.02

# Extended by registration, like ``envs.deploy_params.CURRENT_LIMIT_BOUNDS``.
ROBOT_GENERATIONS = {"sprout"}

# Observation names the runtime computes on the robot. A policy input outside this set cannot be
# fed, so the runtime refuses the bundle.
DEPLOY_RUNTIME_OBS = frozenset(
    {
        "base_ang_vel",
        "projected_gravity",
        "joint_pos",
        "joint_vel",
        "velocity_commands",
        "measured_total_current",
    }
)

REQUIRED_OUTPUTS = ("motor_targets", "stiffness", "damping")

SETTINGS_FILE_NAME = "settings.json"
METADATA_FILE_NAME = "metadata.json"
ONNX_FILE_NAME = "policy.onnx"
ONNX_DATA_FILE_NAME = "policy.onnx.data"

CARRY_OUTPUT_PREFIX = "updated_"


class BundleValidationError(ValueError):
    """Raised with every problem found, one per line."""

    def __init__(self, bundle_dir: Path, problems: list[str]) -> None:
        self.problems = problems
        super().__init__(f"{bundle_dir} is not a valid deploy bundle:\n" + "\n".join(f"  - {p}" for p in problems))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _check_range(settings: dict, key: str, problems: list[str], *, required: bool) -> None:
    if key not in settings:
        if required:
            problems.append(f"settings.json is missing '{key}'")
        return
    value = settings[key]
    if not (isinstance(value, list) and len(value) >= 2 and all(_is_number(v) for v in value)):
        problems.append(f"settings.json '{key}' must be a list of at least 2 finite numbers")
    elif value[0] > value[-1]:
        problems.append(f"settings.json '{key}' must be ordered low to high")


def _check_settings(settings: dict, problems: list[str]) -> None:
    version = settings.get("bundle_schema_version")
    if version != BUNDLE_SCHEMA_VERSION:
        problems.append(f"bundle_schema_version is {version!r}; this validator checks version {BUNDLE_SCHEMA_VERSION}")

    control_dt = settings.get("control_dt")
    if not _is_number(control_dt) or abs(control_dt - CONTROL_DT_S) > 1e-9:
        problems.append(f"control_dt is {control_dt!r}; the runtime steps policies every {CONTROL_DT_S} s")

    generation = settings.get("robot_generation")
    if generation not in ROBOT_GENERATIONS:
        problems.append(f"robot_generation is {generation!r}; expected one of {sorted(ROBOT_GENERATIONS)}")

    for key in ("vx_range", "vy_range", "wz_range"):
        _check_range(settings, key, problems, required=True)
    for key in ("root_height_range", "root_pitch_range", "root_roll_range", "compliance_range"):
        _check_range(settings, key, problems, required=False)

    names = settings.get("policy_joint_names")
    if not (isinstance(names, list) and names and all(isinstance(n, str) and n for n in names)):
        problems.append("policy_joint_names must be a non-empty list of joint names")
        names = []
    elif len(set(names)) != len(names):
        problems.append("policy_joint_names has duplicates")

    for key in ("default_pose", "default_pose_kp", "default_pose_kd"):
        values = settings.get(key)
        if not (isinstance(values, list) and all(_is_number(v) for v in values)):
            problems.append(f"{key} must be a list of finite numbers")
        elif names and len(values) != len(names):
            problems.append(f"{key} has {len(values)} entries for {len(names)} policy_joint_names")
        elif key != "default_pose" and any(v < 0 for v in values):
            problems.append(f"{key} has a negative gain")

    scale = settings.get("joint_pos_action_scale", 0.25)
    if not (_is_number(scale) and scale > 0):
        problems.append("joint_pos_action_scale must be a positive number")

    inputs = settings.get("policy_inputs")
    if not (isinstance(inputs, list) and all(isinstance(i, str) for i in inputs)):
        problems.append("policy_inputs must be a list of observation names")
    else:
        unknown = sorted(set(inputs) - DEPLOY_RUNTIME_OBS)
        if unknown:
            problems.append(f"policy_inputs {unknown} are not observations the runtime computes")
        if len(set(inputs)) != len(inputs):
            problems.append("policy_inputs has duplicates")

    outputs = settings.get("policy_outputs")
    if not (isinstance(outputs, list) and all(isinstance(o, str) for o in outputs)):
        problems.append("policy_outputs must be a list of output names")
    else:
        missing = [o for o in REQUIRED_OUTPUTS if o not in outputs]
        if missing:
            problems.append(f"policy_outputs is missing {missing}")

    carry = settings.get("carry", {})
    if not isinstance(carry, dict) or not all(
        isinstance(dims, list) and dims and all(isinstance(d, int) and d > 0 for d in dims) for dims in carry.values()
    ):
        problems.append("carry must map each carried tensor to a list of positive dimensions")

    if settings.get("use_onnx") is False:
        problems.append("use_onnx is false; the runtime loads ONNX policies only")


def _consumed_names(graph) -> set[str]:
    names = set()
    for node in graph.node:
        names.update(node.input)
        for attr in node.attribute:
            for sub in [attr.g, *attr.graphs] if attr.HasField("g") else attr.graphs:
                names |= _consumed_names(sub)
    return names


def prune_unused_graph_inputs(onnx_path: str | Path) -> list[str]:
    """Drop graph inputs no node reads, so the runtime is not required to feed them.

    The exporter traces the policy with every simulator measurement as an input, including
    privileged ones the policy never reads. ONNX Runtime still refuses a run that omits them.
    Weights stored next to the graph are left untouched. Returns the names removed.
    """
    import onnx

    onnx_path = Path(onnx_path)
    model = onnx.load(str(onnx_path), load_external_data=False)
    consumed = _consumed_names(model.graph) | {o.name for o in model.graph.output}
    unused = [i for i in model.graph.input if i.name not in consumed]
    if not unused:
        return []
    for value_info in unused:
        model.graph.input.remove(value_info)
    onnx.save(model, str(onnx_path))
    return [i.name for i in unused]


def _graph_io(onnx_path: Path) -> tuple[set[str], set[str]]:
    import onnx

    model = onnx.load(str(onnx_path), load_external_data=False)
    initializers = {init.name for init in model.graph.initializer}
    inputs = {i.name for i in model.graph.input if i.name not in initializers}
    outputs = {o.name for o in model.graph.output}
    return inputs, outputs


def _check_graph(bundle_dir: Path, settings: dict, problems: list[str]) -> None:
    graph_inputs, graph_outputs = _graph_io(bundle_dir / ONNX_FILE_NAME)
    carry = settings.get("carry", {}) if isinstance(settings.get("carry"), dict) else {}
    fed = set(settings.get("policy_inputs") or []) | set(carry)

    for name in sorted(fed - graph_inputs):
        problems.append(f"settings.json feeds '{name}', which is not an input of policy.onnx")
    for name in sorted(graph_inputs - fed):
        problems.append(f"policy.onnx input '{name}' is neither in policy_inputs nor a carry")
    for name in settings.get("policy_outputs") or []:
        if name not in graph_outputs:
            problems.append(f"policy_outputs names '{name}', which is not an output of policy.onnx")
    for key in carry:
        if f"{CARRY_OUTPUT_PREFIX}{key}" not in graph_outputs:
            problems.append(f"carry '{key}' has no '{CARRY_OUTPUT_PREFIX}{key}' output in policy.onnx")


def _check_metadata(bundle_dir: Path, metadata: dict, problems: list[str]) -> None:
    for file_name, key in ((ONNX_FILE_NAME, "onnx_sha256"), (ONNX_DATA_FILE_NAME, "onnx_data_sha256")):
        path = bundle_dir / file_name
        expected = metadata.get(key)
        if not path.exists():
            if expected is not None:
                problems.append(f"metadata.json records {key} but {file_name} is missing")
            continue
        if expected is None:
            problems.append(f"metadata.json is missing {key}")
        elif expected != file_sha256(path):
            problems.append(f"{file_name} does not match metadata.json {key}")


def validate_bundle(bundle_dir: str | Path) -> None:
    """Raise :class:`BundleValidationError` listing every way ``bundle_dir`` breaks the contract."""
    bundle_dir = Path(bundle_dir)
    problems: list[str] = []

    for file_name in (SETTINGS_FILE_NAME, METADATA_FILE_NAME, ONNX_FILE_NAME):
        if not (bundle_dir / file_name).is_file():
            problems.append(f"{file_name} is missing")
    if problems:
        raise BundleValidationError(bundle_dir, problems)

    try:
        settings = json.loads((bundle_dir / SETTINGS_FILE_NAME).read_text())
        metadata = json.loads((bundle_dir / METADATA_FILE_NAME).read_text())
    except json.JSONDecodeError as e:
        raise BundleValidationError(bundle_dir, [f"unreadable JSON: {e}"]) from e

    _check_settings(settings, problems)
    _check_graph(bundle_dir, settings, problems)
    _check_metadata(bundle_dir, metadata, problems)

    if problems:
        raise BundleValidationError(bundle_dir, problems)

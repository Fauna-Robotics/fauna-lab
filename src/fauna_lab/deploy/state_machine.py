# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Write and check the custom state machine the robot's ``custom-motor-control`` service runs.

A custom policies folder holds ``state_machine.json`` and the policy bundles it names. Copy the folder to
the robot's ``/var/lib/fauna/custom_policies/``, which the service mounts at ``/workspace/custom_policies/``,
so a bundle at ``<folder>/walk/`` is named ``/workspace/custom_policies/walk/``. Then switch
``motor-control`` off and ``custom-motor-control`` on. The file maps mode names to modes in the format of
``state_machine.schema.json``; motor-control refuses to start if the file or a bundle it names is invalid,
and :func:`validate_state_machine` checks the same rules before the folder gets there.
"""

from __future__ import annotations

import functools
import json
import re
from pathlib import Path
from xml.etree import ElementTree

from fauna_lab.deploy.bundle import BundleValidationError, validate_bundle

STATE_MACHINE_FILE_NAME = "state_machine.json"
# The file's reserved top-level key and the version this release writes; every other top-level key is a mode.
SCHEMA_VERSION_KEY = "schema_version"
SCHEMA_VERSION = 1
ROBOT_POLICY_ROOT = "/workspace/custom_policies"
SCHEMA_PATH = Path(__file__).with_name("state_machine.schema.json")

# The gamepad selects modes 0-15 (D-pad, alone or with L1, R1 or L4). The robot damps with the policy of
# the mode at index 0 before a mode is selected, so one mode must have it.
GAMEPAD_INDICES = range(16)

# Leave the mode when the base tilts this far from upright.
BAD_PROJECTED_GRAVITY_RAD = 0.5

MODE_NAME = re.compile(r"[a-z][a-z0-9_]*")

ROBOT_URDF_PATH = Path(__file__).resolve().parents[3] / "assets" / "robots" / "sprout" / "robot.urdf"


@functools.cache
def robot_joints() -> frozenset[str]:
    """The robot's movable joints, the names joint ranges in terminations and preconditions may use."""
    root = ElementTree.parse(ROBOT_URDF_PATH).getroot()
    return frozenset(joint.get("name") for joint in root.iter("joint") if joint.get("type") != "fixed")


def mode_id_for(config_path: str | Path) -> str:
    """``configs/compliant-walk.yaml`` -> ``compliant_walk``."""
    return Path(config_path).stem.replace("-", "_")


def modes_of(state_machine: dict) -> dict:
    """The modes of ``state_machine``: every top-level entry but ``schema_version``."""
    return {mode_id: mode for mode_id, mode in state_machine.items() if mode_id != SCHEMA_VERSION_KEY}


def load_schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text())


def add_mode(policies_dir: str | Path, mode_id: str, bundle_dir: str | Path) -> dict:
    """Write ``mode_id`` -> ``bundle_dir`` into ``<policies_dir>/state_machine.json``.

    ``bundle_dir`` must be inside ``policies_dir``; the mode names it by its path on the robot. Creates
    the file if it does not exist. An existing mode of the same name keeps its other fields and only
    points at the new bundle; a new mode takes the lowest free gamepad index, and can switch directly
    to and from every other mode in the file. Returns the written mode.
    """
    policies_dir = Path(policies_dir).resolve()
    if not MODE_NAME.fullmatch(mode_id):
        raise ValueError(f"mode name {mode_id!r} must match {MODE_NAME.pattern}")
    bundle = Path(bundle_dir).resolve()
    if not bundle.is_relative_to(policies_dir) or bundle == policies_dir:
        raise ValueError(f"bundle {bundle} is not a folder inside {policies_dir}")
    policy = f"{ROBOT_POLICY_ROOT}/{bundle.relative_to(policies_dir).as_posix()}/"

    path = policies_dir / STATE_MACHINE_FILE_NAME
    state_machine = {SCHEMA_VERSION_KEY: SCHEMA_VERSION, **(json.loads(path.read_text()) if path.exists() else {})}
    modes = modes_of(state_machine)
    if mode_id in modes:
        mode = {**modes[mode_id], "policy": policy}
    else:
        used = {m.get("gamepad_index") for m in modes.values()}
        free = [i for i in GAMEPAD_INDICES if i not in used]
        if not free:
            raise ValueError(f"{path}: every gamepad index is taken; remove a mode first")
        mode = {
            "display_name": mode_id.replace("_", " ").title(),
            "gamepad_index": free[0],
            "policy": policy,
            "terminations": {"bad_projected_gravity": {"threshold_rad": BAD_PROJECTED_GRAVITY_RAD}},
        }
    mode.setdefault("transitions", {})
    for other_id, other in modes.items():
        if other_id != mode_id:
            mode["transitions"].setdefault(other_id, {})
            other.setdefault("transitions", {}).setdefault(mode_id, {})
    state_machine[mode_id] = mode
    policies_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state_machine, indent=2) + "\n")
    return mode


def _where(path: list) -> str:
    """``['walk', 'transitions', 'run']`` -> ``mode 'walk': transitions.run``."""
    if not path:
        return STATE_MACHINE_FILE_NAME
    if path[0] == SCHEMA_VERSION_KEY:
        return f"{STATE_MACHINE_FILE_NAME}: {SCHEMA_VERSION_KEY}"
    mode, *rest = path
    location = ".".join(str(p) for p in rest)
    return f"mode '{mode}'" + (f": {location}" if location else "")


_JSON_TYPES = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
}


def _schema_errors(value, schema: dict, root: dict, path: list) -> list[tuple[list, str]]:
    """The JSON Schema keywords ``state_machine.schema.json`` uses, checked without a dependency."""
    if "$ref" in schema:
        node = root
        for part in schema["$ref"].removeprefix("#/").split("/"):
            node = node[part]
        return _schema_errors(value, node, root, path)
    errors: list[tuple[list, str]] = []
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_JSON_TYPES[t](value) for t in types):
            return [(path, f"{value!r} is not of type {', '.join(map(repr, types))}")]
    if "anyOf" in schema and not any(not _schema_errors(value, s, root, path) for s in schema["anyOf"]):
        errors.append((path, f"{value!r} does not match any of the allowed forms"))
    if "not" in schema and not _schema_errors(value, schema["not"], root, path):
        errors.append((path, f"{value!r} is not allowed"))
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            errors.append((path, f"{value!r} is too short"))
        if "pattern" in schema and not re.search(schema["pattern"], value):
            errors.append((path, f"{value!r} does not match {schema['pattern']!r}"))
    if _JSON_TYPES["number"](value):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append((path, f"{value!r} is less than the minimum of {schema['minimum']}"))
        if "maximum" in schema and value > schema["maximum"]:
            errors.append((path, f"{value!r} is greater than the maximum of {schema['maximum']}"))
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            errors.append((path, f"{value!r} should have at least {schema['minItems']} item(s)"))
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append((path, f"{value!r} should have at most {schema['maxItems']} item(s)"))
        if "items" in schema:
            for i, item in enumerate(value):
                errors += _schema_errors(item, schema["items"], root, [*path, i])
    if isinstance(value, dict):
        if len(value) < schema.get("minProperties", 0):
            errors.append((path, f"{value!r} should have at least {schema['minProperties']} key(s)"))
        errors += [(path, f"'{key}' is a required key") for key in schema.get("required", []) if key not in value]
        properties = schema.get("properties", {})
        extra = schema.get("additionalProperties", True)
        for key, item in value.items():
            if "propertyNames" in schema:
                errors += [(path, message) for _, message in _schema_errors(key, schema["propertyNames"], root, path)]
            matched = [s for pattern, s in schema.get("patternProperties", {}).items() if re.search(pattern, key)]
            for subschema in matched:
                errors += _schema_errors(item, subschema, root, [*path, key])
            if key in properties:
                errors += _schema_errors(item, properties[key], root, [*path, key])
            elif matched:
                pass
            elif extra is False:
                errors.append((path, f"unknown key '{key}' (allowed: {', '.join(sorted(properties))})"))
            elif isinstance(extra, dict):
                errors += _schema_errors(item, extra, root, [*path, key])
    return errors


def schema_problems(state_machine) -> list[str]:
    """Every way ``state_machine`` breaks ``state_machine.schema.json``, one line each."""
    schema = load_schema()
    errors = _schema_errors(state_machine, schema, schema, [])
    return [f"{_where(path)}: {message}" for path, message in sorted(errors, key=lambda e: [str(p) for p in e[0]])]


def _policy_paths(mode: dict) -> list[tuple[str, str]]:
    """``(where, path on the robot)`` for the mode's policy and every transition step's."""
    paths = [("", mode["policy"])]
    for target, transition in mode.get("transitions", {}).items():
        for i, step in enumerate(transition.get("steps", [])):
            paths.append((f"transition to '{target}', step {i}: ", step["policy"]))
    return paths


def _joint_range_problems(where: str, ranges: dict) -> list[str]:
    problems = []
    for joint, (low, high) in ranges.items():
        if joint not in robot_joints():
            problems.append(f"{where}: '{joint}' is not a joint of this robot")
        elif low > high:
            problems.append(f"{where}: the range for '{joint}' has min {low:g} above max {high:g}")
    return problems


def graph_problems(
    state_machine: dict, policies_dir: str | Path | None = None, *, check_bundles: bool = True
) -> list[str]:
    """The rules the schema cannot express, for a ``state_machine`` that passes it.

    With ``policies_dir``, also checks that every policy folder exists inside it and, with
    ``check_bundles``, that each is a valid deploy bundle.
    """
    problems: list[str] = []
    owners: dict[int, str] = {}
    modes = modes_of(state_machine)
    for mode_id, mode in modes.items():
        where = f"mode '{mode_id}'"
        for target in mode.get("transitions", {}):
            if target not in modes:
                problems.append(f"{where}: transition target '{target}' is not a mode in this file")
        target = mode.get("finish_transition")
        if target is not None and target not in modes:
            problems.append(f"{where}: finish_transition target '{target}' is not a mode in this file")
        index = mode.get("gamepad_index")
        if index is not None:
            if index in owners:
                problems.append(f"{where}: gamepad_index {index} is already used by mode '{owners[index]}'")
            else:
                owners[index] = mode_id
        terminations = [("", mode.get("terminations", {}))] + [
            (f": transition to '{t}', step {i}", step.get("terminations", {}))
            for t, transition in mode.get("transitions", {}).items()
            for i, step in enumerate(transition.get("steps", []))
        ]
        for suffix, term in terminations:
            problems += _joint_range_problems(
                f"{where}{suffix} terminations.joint_position", term.get("joint_position", {})
            )
        for target, transition in mode.get("transitions", {}).items():
            for i, ranges in enumerate(transition.get("preconditions", {}).get("joint_pos_limit", [])):
                problems += _joint_range_problems(
                    f"{where}: transition to '{target}' preconditions.joint_pos_limit[{i}]", ranges
                )
    if 0 not in owners:
        problems.append(
            f"{STATE_MACHINE_FILE_NAME}: no mode has gamepad_index 0; the robot uses that mode's policy for damping "
            "before a mode is selected"
        )

    if policies_dir is not None:
        root = Path(policies_dir).resolve()
        checked: set[Path] = set()
        for mode_id, mode in modes.items():
            for prefix, policy in _policy_paths(mode):
                where = f"mode '{mode_id}': {prefix}"
                folder = (root / policy.removeprefix(f"{ROBOT_POLICY_ROOT}/")).resolve()
                if not folder.is_relative_to(root):
                    problems.append(f"{where}policy folder '{policy}' leads to {folder}, outside {root}")
                elif not folder.is_dir():
                    problems.append(f"{where}policy folder '{policy}' does not exist in {root}")
                elif check_bundles and folder not in checked:
                    checked.add(folder)
                    try:
                        validate_bundle(folder)
                    except BundleValidationError as e:
                        problems += [f"{where}policy folder '{policy}': {p}" for p in e.problems]
    return problems


def validate_state_machine(policies_dir: str | Path, *, check_bundles: bool = True) -> list[str]:
    """Every problem with ``<policies_dir>/state_machine.json`` and the bundles it names, one line each.

    motor-control also loads every bundle when it starts, so an empty list is necessary for the robot to
    accept the folder, not sufficient.
    """
    path = Path(policies_dir) / STATE_MACHINE_FILE_NAME
    if not path.is_file():
        return [f"{STATE_MACHINE_FILE_NAME} not found at {path}"]
    try:
        state_machine = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        return [f"{STATE_MACHINE_FILE_NAME} is not valid JSON ({e})"]
    problems = schema_problems(state_machine)
    if problems:
        return problems
    return graph_problems(state_machine, policies_dir, check_bundles=check_bundles)

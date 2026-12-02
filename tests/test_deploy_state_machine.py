# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from fauna_lab.deploy.__main__ import main as validate_main
from fauna_lab.deploy.state_machine import (
    add_mode,
    graph_problems,
    load_schema,
    mode_id_for,
    robot_joints,
    schema_problems,
    validate_state_machine,
)


def _modes(policies_dir):
    return json.loads((policies_dir / "state_machine.json").read_text())


def test_mode_id_from_config_name():
    assert mode_id_for("configs/compliant-walk.yaml") == "compliant_walk"


def test_the_schema_uses_only_the_keywords_the_validator_checks():
    known = {
        "$schema", "title", "description", "definitions", "$ref", "type", "anyOf", "not", "minLength", "pattern",
        "minimum", "maximum", "minItems", "maxItems", "items", "minProperties", "required", "properties",
        "additionalProperties", "patternProperties", "propertyNames",
    }  # fmt: skip

    def keywords(node, in_properties=False):
        if isinstance(node, dict):
            for key, value in node.items():
                if not in_properties:
                    assert key in known, key
                yield from keywords(
                    value, in_properties=key in ("properties", "definitions", "patternProperties") and not in_properties
                )
        elif isinstance(node, list):
            for item in node:
                yield from keywords(item)
        yield None

    list(keywords(load_schema()))


def test_new_file_gets_one_mode_with_its_policy_at_its_path_on_the_robot(tmp_path):
    add_mode(tmp_path, "walk", tmp_path / "walk")
    assert _modes(tmp_path) == {
        "schema_version": 1,
        "walk": {
            "display_name": "Walk",
            "gamepad_index": 0,
            "policy": "/workspace/custom_policies/walk/",
            "terminations": {"bad_projected_gravity": {"threshold_rad": 0.5}},
            "transitions": {},
        },
    }


def test_second_mode_takes_the_next_free_gamepad_index_and_both_switch_to_each_other(tmp_path):
    add_mode(tmp_path, "walk", tmp_path / "a")
    add_mode(tmp_path, "compliant_walk", tmp_path / "b")
    modes = _modes(tmp_path)
    assert [modes[m]["gamepad_index"] for m in ("walk", "compliant_walk")] == [0, 1]
    assert modes["walk"]["transitions"] == {"compliant_walk": {}}
    assert modes["compliant_walk"]["transitions"] == {"walk": {}}


def test_re_export_keeps_the_mode_and_only_moves_its_policy(tmp_path):
    add_mode(tmp_path, "walk", tmp_path / "old")
    modes = _modes(tmp_path)
    modes["walk"]["gamepad_index"] = 5
    (tmp_path / "state_machine.json").write_text(json.dumps(modes))
    add_mode(tmp_path, "walk", tmp_path / "nested" / "new")
    walk = _modes(tmp_path)["walk"]
    assert (walk["gamepad_index"], walk["policy"]) == (5, "/workspace/custom_policies/nested/new/")


def test_full_gamepad_is_an_error(tmp_path):
    (tmp_path / "state_machine.json").write_text(
        json.dumps(
            {
                f"m{i}": {"gamepad_index": i, "policy": "/workspace/custom_policies/x/", "transitions": {}}
                for i in range(16)
            }
        )
    )
    with pytest.raises(ValueError, match="gamepad index"):
        add_mode(tmp_path, "walk", tmp_path / "a")


def test_a_bundle_outside_the_folder_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="not a folder inside"):
        add_mode(tmp_path / "custom", "walk", tmp_path / "elsewhere")


def test_mode_names_are_lowercase_identifiers(tmp_path):
    with pytest.raises(ValueError, match="must match"):
        add_mode(tmp_path, "My-Walk", tmp_path / "a")


def test_written_state_machines_pass_the_schema_and_the_rules(tmp_path):
    for mode, bundle in (("walk", "walk"), ("compliant_walk", "compliant"), ("dance", "moves/dance")):
        (tmp_path / bundle).mkdir(parents=True)
        add_mode(tmp_path, mode, tmp_path / bundle)
    assert validate_state_machine(tmp_path, check_bundles=False) == []


def test_validation_reports_each_problem_with_its_mode(tmp_path):
    (tmp_path / "walk").mkdir()
    (tmp_path / "state_machine.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "my_walk": {
                    "policy": "/workspace/custom_policies/walk/",
                    "gamepad_index": 0,
                    "transitions": {"walk": {}},
                },
                "run": {
                    "policy": "/workspace/custom_policies/run_v2/",
                    "gamepad_index": 0,
                    "transitions": {"my_walk": {}},
                },
            }
        )
    )
    assert validate_state_machine(tmp_path, check_bundles=False) == [
        "mode 'my_walk': transition target 'walk' is not a mode in this file",
        "mode 'run': gamepad_index 0 is already used by mode 'my_walk'",
        f"mode 'run': policy folder '/workspace/custom_policies/run_v2/' does not exist in {tmp_path.resolve()}",
    ]


def test_schema_problems_name_the_mode_and_key():
    for policy in (
        "walk/",
        "/workspace/policies/walk/",
        "/workspace/custom_policies/walk",
        "/workspace/custom_policies/../x/",
    ):
        problems = schema_problems(
            {"schema_version": 1, "walk": {"policy": policy, "gamepad_index": 0, "transitions": {}}}
        )
        assert len(problems) == 1, policy
        assert problems[0].startswith("mode 'walk': policy: ")
    walk = {"policy": "/workspace/custom_policies/walk/", "gamepad_index": 0, "transitions": {}, "speed": 1}
    assert schema_problems({"schema_version": 1, "walk": walk}) == [
        "mode 'walk': unknown key 'speed' (allowed: allow_collision_avoidance, allow_motor_disconnects, "
        "arm_gravity_compensation, arm_self_collision, description, display_name, entry_crossfade_steps, "
        "finish_transition, gamepad_index, max_exit_crossfade_steps, override_gripper_from_teleop, policy, tags, "
        "terminations, trajectory, transitions)"
    ]


def test_gamepad_indexes_run_from_0_to_15():
    walk = {"policy": "/workspace/custom_policies/walk/", "gamepad_index": 0, "transitions": {}}
    assert schema_problems({"schema_version": 1, "walk": walk, "sit": {**walk, "gamepad_index": 15}}) == []
    assert schema_problems({"schema_version": 1, "walk": walk, "sit": {**walk, "gamepad_index": 16}}) == [
        "mode 'sit': gamepad_index: 16 is greater than the maximum of 15"
    ]


def test_schema_version_is_required_and_supported():
    walk = {"policy": "/workspace/custom_policies/walk/", "gamepad_index": 0, "transitions": {}}
    assert schema_problems({"schema_version": 1, "walk": walk}) == []
    assert schema_problems({"walk": walk}) == ["state_machine.json: 'schema_version' is a required key"]
    assert schema_problems({"schema_version": "1", "walk": walk}) == [
        "state_machine.json: schema_version: '1' is not of type 'integer'"
    ]
    assert schema_problems({"schema_version": 2, "walk": walk}) == [
        "state_machine.json: schema_version: 2 is greater than the maximum of 1"
    ]


def test_validation_checks_the_bundles(tmp_path):
    (tmp_path / "walk").mkdir()
    add_mode(tmp_path, "walk", tmp_path / "walk")
    problems = validate_state_machine(tmp_path)
    assert "mode 'walk': policy folder '/workspace/custom_policies/walk/': settings.json is missing" in problems


def test_a_missing_file_is_one_problem(tmp_path):
    assert validate_state_machine(tmp_path) == [f"state_machine.json not found at {tmp_path / 'state_machine.json'}"]


def test_validate_command_checks_a_custom_policies_folder(tmp_path, capsys):
    (tmp_path / "walk").mkdir()
    add_mode(tmp_path, "walk", tmp_path / "walk")
    assert validate_main([str(tmp_path)]) == 1
    assert "would be refused by the robot" in capsys.readouterr().err


def test_joint_names_come_from_the_robot_model():
    assert {"left_hip_pitch_joint", "waist_yaw_joint", "right_gripper_joint"} <= robot_joints()
    walk = {
        "policy": "/workspace/custom_policies/walk/",
        "gamepad_index": 0,
        "transitions": {},
        "terminations": {"joint_position": {"left_knee_joint": [0.0, 1.0], "left_knee": [0.0, 1.0]}},
    }
    assert graph_problems({"walk": walk}) == [
        "mode 'walk' terminations.joint_position: 'left_knee' is not a joint of this robot"
    ]

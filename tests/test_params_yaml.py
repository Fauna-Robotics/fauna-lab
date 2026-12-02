# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Saved ``params/*.yaml`` load with only the tuple and slice tags Isaac Lab writes, and nothing else runs."""

from __future__ import annotations

import pytest
import yaml

from fauna_lab.envs.managers.utils import load_params_yaml

SAVED = """
scene:
  robot:
    init_state:
      pos: !!python/tuple
      - 0.0
      - 0.0
      - 0.7
    actuators:
      legs:
        joint_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        stiffness: {hip: 40.0}
observations:
  policy:
    joint_pos:
      params:
        asset_cfg:
          body_ids: !!python/object/apply:builtins.slice
          - 1
          - 5
          - 2
"""


def test_tuples_and_slices_round_trip():
    data = load_params_yaml(SAVED)
    assert data["scene"]["robot"]["init_state"]["pos"] == (0.0, 0.0, 0.7)
    assert data["scene"]["robot"]["actuators"]["legs"]["joint_ids"] == slice(None, None, None)
    assert data["observations"]["policy"]["joint_pos"]["params"]["asset_cfg"]["body_ids"] == slice(1, 5, 2)


def test_matches_what_dump_writes():
    value = {"pos": (1.0, 2.0), "ids": slice(None, 3, None), "nested": [(1, 2), {"s": slice(0, 1, None)}]}
    assert load_params_yaml(yaml.dump(value)) == value


@pytest.mark.parametrize(
    "document",
    [
        "!!python/object/apply:os.system ['true']",
        "!!python/name:os.system",
        "!!python/object/new:subprocess.Popen [['true']]",
        "!!python/module:os",
    ],
)
def test_other_python_tags_are_rejected(document):
    with pytest.raises(yaml.constructor.ConstructorError):
        load_params_yaml(document)

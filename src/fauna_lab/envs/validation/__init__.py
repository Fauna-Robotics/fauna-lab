# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validation checks for envs and exported policies.

Split by lifetime:
  - env_sanity:           run at env construction
  - training_consistency: compare training artifacts (resume_path) vs current env
  - export_safety:        interrogate an exported policy bridge before deploy
"""

from fauna_lab.envs.validation.env_sanity import check_all_joints_have_actuators
from fauna_lab.envs.validation.export_safety import (
    check_current_limiting_enabled,
    check_motor_targets_match_action_terms,
    check_valid_current_limit,
)
from fauna_lab.envs.validation.training_consistency import (
    check_action_limit_matches_training,
    check_joint_params_match_training,
)

__all__ = [
    "check_action_limit_matches_training",
    "check_all_joints_have_actuators",
    "check_current_limiting_enabled",
    "check_joint_params_match_training",
    "check_motor_targets_match_action_terms",
    "check_valid_current_limit",
]

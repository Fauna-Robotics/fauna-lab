# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared robot configurations, actuator presets, and contact force filter lists for Sprout scene configs."""

from fauna_lab.envs.configs.robots import get_robot_articulation

_SPROUT_WALK_ROBOT_CFG = get_robot_articulation("sprout").replace(prim_path="{ENV_REGEX_NS}/Robot")


# Stiffness/damping presets for upper-body actuator splits.
_COMPLIANT_STIFFNESS = 10.0


_COMPLIANT_DAMPING = 1.0


# Compliant walk joint positions: bent knees and elbows relative to base config.
_COMPLIANT_WALK_INIT_STATE = _SPROUT_WALK_ROBOT_CFG.init_state.replace(
    joint_pos={
        **_SPROUT_WALK_ROBOT_CFG.init_state.joint_pos,
        "left_knee_joint": 0.2,
        "right_knee_joint": 0.2,
        "left_elbow_joint": -0.25,
        "right_elbow_joint": 0.25,
    }
)


# Hip-yaw-only motor-l actuator (shared by all compliant/teleop variants).
_MOTOR_L_HIP_YAW = _SPROUT_WALK_ROBOT_CFG.actuators["motor-l"].replace(
    joint_names_expr=[".*hip_yaw_joint.*"],
)


# Compliant walk robot: upper-body stiffness/damping at compliant values, legs unchanged.
_SPROUT_COMPLIANT_WALK_ROBOT_CFG = _SPROUT_WALK_ROBOT_CFG.replace(
    init_state=_COMPLIANT_WALK_INIT_STATE,
    actuators={
        "motor-xl": _SPROUT_WALK_ROBOT_CFG.actuators["motor-xl"],
        "motor-l": _MOTOR_L_HIP_YAW,
        "motor-m": _SPROUT_WALK_ROBOT_CFG.actuators["motor-m"].replace(
            stiffness=_COMPLIANT_STIFFNESS, damping=_COMPLIANT_DAMPING
        ),
        "motor-s": _SPROUT_WALK_ROBOT_CFG.actuators["motor-s"].replace(
            stiffness=_COMPLIANT_STIFFNESS, damping=_COMPLIANT_DAMPING
        ),
        "motor-xs": _SPROUT_WALK_ROBOT_CFG.actuators["motor-xs"].replace(
            stiffness=_COMPLIANT_STIFFNESS, damping=_COMPLIANT_DAMPING
        ),
        "motor-l-arms": _SPROUT_WALK_ROBOT_CFG.actuators["motor-l"].replace(
            joint_names_expr=[".*shoulder_pitch_joint.*", ".*waist_yaw_joint.*"],
            stiffness=_COMPLIANT_STIFFNESS,
            damping=_COMPLIANT_DAMPING,
        ),
    },
)

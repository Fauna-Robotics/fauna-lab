# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Env-construction sanity checks. Run at env build, before training."""

from __future__ import annotations


def check_all_joints_have_actuators(env) -> None:
    """Assert that every joint in the robot is covered by at least one actuator.

    Catches configuration bugs where a joint is present in the USD but not
    matched by any actuator's ``joint_names_expr``, leaving it unactuated.
    """
    robot = env.unwrapped.scene["robot"]
    all_joint_names = set(robot.data.joint_names)
    actuated_joints: set[str] = set()
    for actuator in robot.actuators.values():
        actuated_joints.update(actuator.joint_names)

    unactuated = all_joint_names - actuated_joints
    if unactuated:
        raise RuntimeError(
            f"The following joints have no actuator assigned: {sorted(unactuated)}. "
            "Check the actuator joint_names_expr in the robot config."
        )

    # Check for joints claimed by multiple actuators.
    seen: dict[str, str] = {}
    for act_name, actuator in robot.actuators.items():
        for joint_name in actuator.joint_names:
            if joint_name in seen:
                raise RuntimeError(
                    f"Joint '{joint_name}' is assigned to both '{seen[joint_name]}' and '{act_name}'. "
                    "Each joint must belong to exactly one actuator."
                )
            seen[joint_name] = act_name

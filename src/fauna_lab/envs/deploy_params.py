# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

# Policy inputs a deploy bundle's settings.json may list; extended by registration.
VALID_DEPLOYMENT_OBS = [
    "base_ang_vel",
    "projected_gravity",
    "joint_pos",
    "joint_vel",
    "actions",
    "velocity_commands",
    "height_scan",
    "gyro",
    "quat",
    "jnt_pos",
    "jnt_vel",
    "carry",
    "measured_bus_currents",
    "measured_total_current",
]

CURRENT_LIMIT_BOUNDS = {
    "sprout": (0, 30.0),
}

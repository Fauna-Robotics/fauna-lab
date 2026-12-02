# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

MOTOR_PARAMETERS = {
    "motor-m": {
        "effort_limit": 30,  # experimental
        "saturation_effort": 114.72,  # calculated
        "velocity_limit": 15.72,  # calculated
        "rated_torque": 4.0,  # datasheet
        "bus_voltage": 48,
        "winding_resistance": 0.950,  # vendor supplied
        "torque_constant": 2.39,  # experimental
        "idle_current": 0.65,
        "armature": 0.027,  # experimental
        "mass_kg": 0.300,  # vendor
    },
    "motor-s": {
        "effort_limit": 18,  # datasheet
        "saturation_effort": 28.50,  # calculated
        "velocity_limit": 37.48,  # calculated
        "rated_torque": 2.0,  # datasheet
        "bus_voltage": 48,
        "winding_resistance": 0.770,  # vendor supplied
        "torque_constant": 0.819,  # experimental
        "idle_current": 0.0,
        "armature": 0.027,  # experimental
        "mass_kg": 0.234,  # vendor
    },
    "motor-xs": {
        "effort_limit": 3.5,  # hand-tuned
        "saturation_effort": 4.5,  # hand-tuned
        "velocity_limit": 17.5,  # hand-tuned
        "rated_torque": 1.0,  # datasheet
        "bus_voltage": 48,  #
        "winding_resistance": 0.8,  # experimental, directly measured
        "torque_constant": 1.44,  # datasheet
        "idle_current": 0.0,
        "armature": 0.027,  # guess
        "mass_kg": 0.150,  # vendor
    },
    "motor-l": {
        "effort_limit": 24,
        "saturation_effort": 105.12,  # calculated
        "velocity_limit": 19.04,  # calculated
        "rated_torque": 9,
        "bus_voltage": 48,
        "winding_resistance": 0.616,  # experimental, directly measured
        "torque_constant": 1.42,  # experimental
        "armature": 0.024624,  # vendor (24624 kg*mm^2)
        "idle_current": 0.036,  # experimental
        "mass_kg": 0.382,  # vendor
    },
    "motor-xl": {
        "effort_limit": 30,
        "saturation_effort": 128.2,  # calculated
        "velocity_limit": 15.4,  # calculated
        "rated_torque": 8,  # experimental
        "bus_voltage": 48,
        "winding_resistance": 0.835,  # experimental, directly measured
        "torque_constant": 2.35,  # datasheet
        "armature": 0.03875,  # vendor (38750 kg*mm^2)
        "idle_current": 0.034,  # experimental
        "mass_kg": 0.625,  # vendor
    },
}

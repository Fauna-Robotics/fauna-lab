# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sprout robot articulation, actuators and motor parameters."""

import isaaclab.sim as sim_utils

from fauna_lab.envs.actuators import DelayedDCMotorCfg
from fauna_lab.envs.articulation.current_limited import CurrentLimitedArticulationCfg
from sprout_motor_params import CURRENT_MODEL_COEFFS, DEFAULT_EFFICIENCY, JOINT_MOTORS
from sprout_motor_params import MOTOR_PARAMETERS as REAL_MOTOR_PARAMETERS

SIM_AND_REAL_MOTOR_PROPERTIES = [
    "effort_limit",
    "saturation_effort",
    "velocity_limit",
    "friction",
    "armature",
    "winding_resistance",
    "torque_constant",
    "bus_voltage",
]

# CAN bus configuration for Sprout robot
# Maps CAN bus name to (joint_name_patterns, current_limit_amps)
SPROUT_CAN_BUS_CONFIG: dict[str, tuple[list[str], float]] = {
    "CAN1": (
        ["left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle"],
        10.0,
    ),
    "CAN2": (
        ["waist_yaw", "left_shoulder_pitch", "right_shoulder_pitch"],
        7.5,
    ),
    "CAN3": (
        [
            "left_shoulder_roll",
            "left_shoulder_yaw",
            "left_elbow",
            "left_wrist_roll",
            "left_wrist_pitch",
            "left_gripper",
        ],  # noqa: E501
        7.5,
    ),
    "CAN4": (
        ["right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle"],
        10.0,
    ),
    "CAN5": (
        ["neck_pitch", "neck_yaw"],
        7.5,
    ),
    "CAN6": (
        [
            "right_shoulder_roll",
            "right_shoulder_yaw",
            "right_elbow",
            "right_wrist_roll",
            "right_wrist_pitch",
            "right_gripper",
        ],  # noqa: E501
        7.5,
    ),
}
SIM_MOTOR_PROPERTIES = {
    "min_delay": 1,
    "max_delay": 2,
    "efficiency": DEFAULT_EFFICIENCY,
    "velocity_limit_sim": 1e9,
    "effort_limit_sim": 1e9,
}


def merge_params(motor_key, real_motor_parameters=REAL_MOTOR_PARAMETERS, current_model_coeffs=CURRENT_MODEL_COEFFS):
    params = {
        **{
            key: real_motor_parameters[motor_key][key]
            for key in SIM_AND_REAL_MOTOR_PROPERTIES
            if key in real_motor_parameters[motor_key]
        },
        **SIM_MOTOR_PROPERTIES,
    }
    # Attach empirical power-law bus-current coefficients when this SKU has a
    # bench fit. SKUs without one keep current_model_* unset;
    # DelayedDCMotor.compute_current then raises for that motor, so any motor
    # whose current is actually computed must have a fit.
    coeffs = current_model_coeffs.get(motor_key)
    if coeffs is not None:
        params["current_model_a"] = coeffs.a
        params["current_model_n"] = coeffs.n
        params["current_model_eta"] = coeffs.eta
    return params


SIM_MOTOR_PARAMETERS = {key: merge_params(key) for key in REAL_MOTOR_PARAMETERS}


def _motor_group(sku: str, stiffness: float, damping: float) -> DelayedDCMotorCfg:
    return DelayedDCMotorCfg(
        joint_names_expr=[joint for joint, motor in JOINT_MOTORS.items() if motor == sku],
        stiffness=stiffness,
        damping=damping,
        **SIM_MOTOR_PARAMETERS[sku],
    )


RIGID_PROPS = sim_utils.RigidBodyPropertiesCfg(
    disable_gravity=False,
    retain_accelerations=False,
    linear_damping=0.0,
    angular_damping=0.0,
    max_linear_velocity=1000.0,
    max_angular_velocity=1000.0,
    max_depenetration_velocity=1.0,
)

ARTICULATION_PROPS = sim_utils.ArticulationRootPropertiesCfg(
    enabled_self_collisions=True,
    solver_position_iteration_count=4,
    solver_velocity_iteration_count=0,
)


SPROUT_CFG = CurrentLimitedArticulationCfg(
    # battery_cfg deliberately unset — added in the deploy env so it never
    # runs in training.
    spawn=sim_utils.UsdFileCfg(
        usd_path="",
        activate_contact_sensors=True,  # True
        rigid_props=RIGID_PROPS.copy(),
        articulation_props=ARTICULATION_PROPS.copy(),
    ),
    init_state=CurrentLimitedArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.7),
        joint_pos={
            "left_hip_pitch_joint": -0.06981317,
            "right_hip_pitch_joint": -0.06981317,
            "left_hip_roll_joint": 0.0,
            "right_hip_roll_joint": 0.0,
            "left_knee_joint": 0.122173048,
            "right_knee_joint": 0.122173048,
            "left_ankle_joint": -0.034906585,
            "right_ankle_joint": -0.034906585,
            "left_hip_yaw_joint": 0.0,
            "right_hip_yaw_joint": 0.0,
            "left_shoulder_pitch_joint": 0.073303829,
            "right_shoulder_pitch_joint": 0.073303829,
            "left_shoulder_roll_joint": -1.420698011,
            "right_shoulder_roll_joint": 1.420698011,
            "waist_yaw_joint": 0.0,
            "left_shoulder_yaw_joint": 0.212930169,
            "right_shoulder_yaw_joint": 0.212930169,
            "left_elbow_joint": -0.174532925,
            "right_elbow_joint": 0.174532925,
            "left_wrist_roll_joint": 0.0,
            "right_wrist_roll_joint": 0.0,
            "left_wrist_pitch_joint": 0.0,
            "right_wrist_pitch_joint": 0.0,
            "left_gripper_joint": 0.0,
            "right_gripper_joint": 0.0,
            "neck_yaw_joint": 0.0,
            "neck_pitch_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    # Policies index joints and bodies by position, and Newton enumerates the articulation in another
    # order than PhysX. Every backend presents the PhysX order, so a checkpoint runs on either.
    joint_ordering="physx",
    body_ordering="physx",
    actuators={
        sku: _motor_group(sku, stiffness=32.5, damping=1.0)
        for sku in ("motor-xl", "motor-l", "motor-m", "motor-s", "motor-xs")
    },  # type: ignore
)


# Robot type -> factory for its articulation config, read by :func:`get_robot_articulation`.
ROBOT_ARTICULATIONS = {
    "sprout": SPROUT_CFG.copy,
}


def get_robot_articulation(robot_type):
    if robot_type not in ROBOT_ARTICULATIONS:
        raise NotImplementedError("Robot type not found.")
    return ROBOT_ARTICULATIONS[robot_type]()

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

# Nominal SKU (a MOTOR_PARAMETERS key) on each actuated joint of Sprout. Joint names are those of the
# robot model's robot.xml.
JOINT_MOTORS: dict[str, str] = {
    "waist_yaw_joint": "motor-l",
    "left_hip_pitch_joint": "motor-xl",
    "left_hip_roll_joint": "motor-xl",
    "left_hip_yaw_joint": "motor-l",
    "left_knee_joint": "motor-xl",
    "left_ankle_joint": "motor-xl",
    "right_hip_pitch_joint": "motor-xl",
    "right_hip_roll_joint": "motor-xl",
    "right_hip_yaw_joint": "motor-l",
    "right_knee_joint": "motor-xl",
    "right_ankle_joint": "motor-xl",
    "neck_yaw_joint": "motor-s",
    "neck_pitch_joint": "motor-xs",
    "left_shoulder_pitch_joint": "motor-l",
    "left_shoulder_roll_joint": "motor-m",
    "left_shoulder_yaw_joint": "motor-m",
    "left_elbow_joint": "motor-m",
    "left_wrist_roll_joint": "motor-s",
    "left_wrist_pitch_joint": "motor-xs",
    "left_gripper_joint": "motor-xs",
    "right_shoulder_pitch_joint": "motor-l",
    "right_shoulder_roll_joint": "motor-m",
    "right_shoulder_yaw_joint": "motor-m",
    "right_elbow_joint": "motor-m",
    "right_wrist_roll_joint": "motor-s",
    "right_wrist_pitch_joint": "motor-xs",
    "right_gripper_joint": "motor-xs",
}

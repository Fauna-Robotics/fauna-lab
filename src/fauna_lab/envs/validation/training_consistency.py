# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Training↔current consistency checks. Compare a resume_path's training
artifacts against the currently-configured env / exported policy."""

from __future__ import annotations

import warnings

import isaaclab.utils.string as string_utils
import torch

from fauna_lab.envs.training_artifacts import TrainingArtifacts
from fauna_lab.rl.bridge import SimEnvInferenceBridge


def check_joint_params_match_training(resume_path: str, env, exported_policy) -> None:
    """Check if the joint parameters of the exported policy match the training articulation config."""
    training_env_dict = TrainingArtifacts.from_resume_path(resume_path).env_cfg
    articulation_cfg = training_env_dict["scene"]["robot"]

    robot = env.unwrapped.scene["robot"]

    action_ids = None
    if isinstance(exported_policy, SimEnvInferenceBridge):
        joint_params = exported_policy.joint_params
        default_joint_pos = joint_params["joint_pos_offset"]
        default_joint_stiffness = joint_params["default_stiffness"]
        default_joint_damping = joint_params["default_damping"]
        action_ids = joint_params.get("action_ids")
    else:
        default_joint_pos = exported_policy._default_joint_pos
        default_joint_stiffness = exported_policy._default_stiffness
        default_joint_damping = exported_policy._default_damping

    joint_names = robot.joint_names
    articulation_data = robot._data
    indices_list, _, values_list = string_utils.resolve_matching_names_values(
        articulation_cfg.init_state["joint_pos"], joint_names
    )
    training_default_joint_pos = torch.zeros_like(articulation_data.default_joint_pos, device=env.device)
    training_default_joint_pos[:, indices_list] = torch.tensor(values_list, device=env.device)

    # subset-joint training (e.g. upper body only): compare only the model's controlled joints
    if action_ids is not None and default_joint_pos.shape[-1] != training_default_joint_pos.shape[-1]:
        training_default_joint_pos = training_default_joint_pos[:, action_ids]

    if not torch.allclose(default_joint_pos, training_default_joint_pos):
        # Name the joints that actually disagree: the bare assertion leaves the operator
        # guessing which of ~27 joints drifted, and by how much, when a config has moved on
        # from the checkpoint being exported.
        # Either side may be (num_joints,) or (num_envs, num_joints); allclose broadcasts, so
        # normalize to one row before naming joints.
        exported = default_joint_pos.reshape(-1, default_joint_pos.shape[-1])[0]
        trained = training_default_joint_pos.reshape(-1, training_default_joint_pos.shape[-1])[0]
        compared_names = [joint_names[i] for i in action_ids] if action_ids is not None else joint_names
        rows = [
            f"  {compared_names[i] if i < len(compared_names) else f'joint[{i}]'}: "
            f"exported={exported[i].item():+.9f} training={trained[i].item():+.9f} "
            f"delta={(exported[i] - trained[i]).item():+.9f}"
            for i in range(exported.numel())
            if not torch.isclose(exported[i], trained[i])
        ]
        raise AssertionError(
            "Default joint positions do not match the training joint positions "
            f"({len(rows)} of {exported.numel()} joints differ):\n" + "\n".join(rows)
        )

    # Get the training default joint stiffness and damping by instantiating the training actuators
    training_default_joint_stiffness = torch.zeros_like(articulation_data.default_joint_stiffness, device=env.device)
    training_default_joint_damping = torch.zeros_like(articulation_data.default_joint_damping, device=env.device)
    for actuator_name, actuator_cfg in articulation_cfg.actuators.items():
        joint_ids, joint_names = robot.find_joints(actuator_cfg.joint_names_expr)
        if len(joint_names) == 0:
            raise ValueError(
                f"No joints found for actuator group: {actuator_name} with expression: {actuator_cfg.joint_names_expr}."
            )
        actuator = actuator_cfg.class_type(
            cfg=actuator_cfg,
            joint_names=joint_names,
            joint_ids=(
                slice(None) if len(joint_names) == robot.num_joints else torch.tensor(joint_ids, device=env.device)
            ),
            num_envs=robot.num_instances,
            device=robot.device,
            stiffness=robot._data.default_joint_stiffness[:, joint_ids],
            damping=robot._data.default_joint_damping[:, joint_ids],
        )
        training_default_joint_stiffness[:, actuator.joint_indices] = actuator.stiffness
        training_default_joint_damping[:, actuator.joint_indices] = actuator.damping

    if action_ids is not None and default_joint_stiffness.shape[-1] != training_default_joint_stiffness.shape[-1]:
        training_default_joint_stiffness = training_default_joint_stiffness[:, action_ids]
        training_default_joint_damping = training_default_joint_damping[:, action_ids]

    if not torch.allclose(default_joint_stiffness, training_default_joint_stiffness):
        warnings.warn(
            "Default joint stiffness does not match the training joint stiffness.",
            UserWarning,
            stacklevel=2,
        )
    if not torch.allclose(default_joint_damping, training_default_joint_damping):
        warnings.warn(
            "Default joint damping does not match the training joint damping.",
            UserWarning,
            stacklevel=2,
        )


def training_action_lim(resume_path: str) -> float:
    """The ``actor_critic.action_lim`` the run at ``resume_path`` trained with."""
    return TrainingArtifacts.from_resume_path(resume_path).agent_cfg["actor_critic"]["action_lim"]


def assert_action_lim(obj, expected: float, label: str) -> None:
    actual = getattr(obj, "action_lim", getattr(obj, "_action_lim", None))
    assert actual == expected, (
        f"Exported {label} action limit {actual} does not match training action limit {expected}."
    )


def check_action_limit_matches_training(resume_path: str, env, exported_policy) -> None:
    assert_action_lim(exported_policy.policy_wrapper, training_action_lim(resume_path), "policy")

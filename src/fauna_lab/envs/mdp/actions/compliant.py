# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch
from isaaclab.envs.mdp import JointPositionAction, JointPositionActionCfg
from isaaclab.managers.action_manager import ActionTerm
from isaaclab.utils import configclass

from fauna_lab.envs.random_walk import walk_step

from ._helpers import (
    initialize_compliant_action_tensors,
    resolve_action_dim,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class CompliantJointPositionAction(JointPositionAction):
    def __init__(self, cfg: CompliantJointPositionActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.initialize_noise_models(env)
        self._initialize_action_tensors(env)

        self._teleop_joint_ids, self._teleop_joint_names = self._asset.find_joints(cfg.teleop_joint_names)

    def initialize_noise_models(
        self,
        env: ManagerBasedEnv,
        env_ids: Sequence[int] | None = None,
    ) -> None:
        device = env.device
        num_envs = env.num_envs
        n_actions = resolve_action_dim(self._asset, self._joint_ids)

        if env_ids is None:
            env_ids = torch.arange(num_envs, device=device)
        else:
            env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=device)

        # Initialize tensors if this is the first time
        if not hasattr(self, "_controlled_joints"):
            self._controlled_joints = torch.ones((num_envs, n_actions), device=device, dtype=torch.bool)
            self._noise_means = torch.zeros((num_envs, n_actions), device=device, dtype=torch.float32)
            self._noise_scales = torch.ones((num_envs, n_actions), device=device, dtype=torch.float32)
            self._noise_ranges = self._asset.data.soft_joint_pos_limits.clone()
            self._noise_group_masks = self._build_noise_group_masks(device, n_actions)

        self._controlled_joints[env_ids] = True
        self._noise_means[env_ids] = 0.0
        self._noise_scales[env_ids] = 1.0
        self._noise_ranges[env_ids] = self._asset.data.soft_joint_pos_limits[env_ids].clone()

        for group, joint_mask, group_ranges in self._noise_group_masks:
            # A group whose curriculum has not started yet sits at proportion_envs 0 and selects
            # nothing. The test is host-side on purpose: counting the sampled envs instead would
            # synchronize the GPU to learn the same thing.
            if group.proportion_envs <= 0.0:
                continue

            joined = torch.zeros(num_envs, dtype=torch.bool, device=device)
            joined[env_ids] = torch.rand(env_ids.shape[0], device=device) < group.proportion_envs
            # Selecting envs as a mask rather than as gathered indices is what keeps this
            # synchronization-free: a boolean index has a host-side output size, so every write
            # below would stall the rollout once per group per reset tick.
            selected = joined.unsqueeze(1) & joint_mask

            controlled = torch.rand((num_envs, n_actions), device=device) < group.fraction_controlled
            self._controlled_joints = torch.where(selected, controlled, self._controlled_joints)
            self._noise_ranges = torch.where(selected.unsqueeze(-1), group_ranges, self._noise_ranges)
            self._noise_means = torch.where(selected, group.mean, self._noise_means)
            self._noise_scales = torch.where(selected, group.scale, self._noise_scales)

        # Clamp to hard joint limits
        joint_pos_limits = self._asset.data.default_joint_pos_limits[env_ids]
        lower = joint_pos_limits[:, :, 0]
        upper = joint_pos_limits[:, :, 1]
        self._noise_ranges[env_ids, :, 0] = self._noise_ranges[env_ids, :, 0].clamp(min=lower)
        self._noise_ranges[env_ids, :, 1] = self._noise_ranges[env_ids, :, 1].clamp(max=upper)

    def _build_noise_group_masks(
        self, device: torch.device, n_actions: int
    ) -> list[tuple[CompliantJointPositionActionCfg.GaussianRandomWalkCfg, torch.Tensor, torch.Tensor]]:
        """Resolve each noise group's joint patterns to a mask and a full-width range tensor.

        A group's joint set is fixed by its ``joint_ranges``; only ``proportion_envs`` is
        curriculum-driven. Resolving here rather than per call keeps roughly two thousand
        ``re.fullmatch`` calls off the critical path of every reset tick.

        The ranges are scattered to full action width so they can be selected with a
        ``torch.where`` against the live buffer; entries outside the mask are never read.
        """
        masks = []
        for group in self.cfg.noise_groups:
            joint_ids = self._asset.find_joints(group.joint_ranges.keys(), preserve_order=True)[0]

            joint_mask = torch.zeros(n_actions, dtype=torch.bool, device=device)
            joint_mask[joint_ids] = True

            group_ranges = torch.zeros((1, n_actions, 2), dtype=torch.float32, device=device)
            group_ranges[0, joint_ids] = torch.tensor(
                list(group.joint_ranges.values()), dtype=torch.float32, device=device
            )

            masks.append((group, joint_mask, group_ranges))
        return masks

    def _initialize_action_tensors(self, env: ManagerBasedEnv):
        n_actions = resolve_action_dim(self._asset, self._joint_ids)
        initialize_compliant_action_tensors(self, env, n_actions)

    def sample_uncontrolled_joint_positions(self):
        """Model the uncontrolled joints as a Gaussian random walk (``fauna_lab.envs.random_walk``)."""
        noise = torch.randn_like(self._uncontrolled_actions)
        lo = self._noise_ranges[:, :, 0]
        hi = self._noise_ranges[:, :, 1]
        walk, out_of_bounds = walk_step(
            self._uncontrolled_actions, self._noise_means, self._noise_scales, lo, hi, noise
        )
        # Reverse the mean direction on the joints that hit a bound. Multiplying every joint by
        # +1 or -1 is the masked write without the boolean index, whose output size is only
        # known on the host -- that would synchronize the GPU on every env step.
        self._noise_means.mul_(torch.where(out_of_bounds, -1.0, 1.0))
        # In place, so that the term's buffers keep their addresses.
        self._uncontrolled_actions.copy_(walk)
        return self._uncontrolled_actions

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions

        self._controlled_actions = self._raw_actions * self._scale + self._offset

        uncontrolled_actions = self.sample_uncontrolled_joint_positions()

        torch.where(
            self._controlled_joints, self._controlled_actions, uncontrolled_actions, out=self._processed_actions
        )
        self._total_prev_prev_raw_actions[:] = self._total_prev_raw_actions.clone()
        self._total_prev_raw_actions[:] = self._total_raw_actions.clone()
        self._total_raw_actions[:] = (self._processed_actions - self._offset) / self._scale

    def apply_actions(self):
        self._asset.set_joint_position_target(self.processed_actions)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids=env_ids)

        if env_ids is not None:
            # initialize the uncontrolled actions randomly within the noise ranges
            lo = self._noise_ranges[env_ids, :, 0]
            hi = self._noise_ranges[env_ids, :, 1]
            n_actions = self._uncontrolled_actions.shape[1]
            self._uncontrolled_actions[env_ids] = (
                torch.rand(
                    (len(env_ids), n_actions),
                    device=self._env.device,
                )
                * (hi - lo)
                + lo
            )


@configclass
class CompliantJointPositionActionCfg(JointPositionActionCfg):
    class_type: type[ActionTerm] = CompliantJointPositionAction

    @configclass
    class GaussianRandomWalkCfg:
        # Proportion of environments that will have noise applied.
        proportion_envs: float = MISSING

        # Proportion of valid joints that will not have noise applied.
        fraction_controlled: float = MISSING

        # Valid ranges for the noise applied to the joints.
        joint_ranges: dict[str, tuple[float, float]] = MISSING

        # Mean and scale of the Gaussian noise.
        mean: float = MISSING
        scale: float = MISSING

    noise_groups: list[GaussianRandomWalkCfg] = MISSING

    # Names of joints that can be controlled using teleop.
    teleop_joint_names: list[str] = MISSING

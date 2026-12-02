# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import warnings
from typing import TYPE_CHECKING

import torch

from fauna_lab.envs.joint_symmetry import (
    FLU_BASE_FRAME_ROBOT_TYPES,
    get_joint_symmetry_indices,
    get_left_right_idx,
)
from fauna_lab.envs.joint_symmetry import get_robot_type as _get_robot_type
from fauna_lab.rl.utils import get_inds

if TYPE_CHECKING:
    from fauna_lab.rl.him.him_actor_critic import HIMActorCritic


def flip_velocity_commands(velocity_commands):
    """Flip the y and wz components of velocity commands."""
    flipped_commands = velocity_commands.clone()
    flipped_commands[:, 1:] = velocity_commands[:, 1:] * -1
    return flipped_commands


def flip_ang_vel(ang_vel, robot_type: str):
    """Flip the body-frame angular velocity tensor based on robot type."""
    flipped_ang_vel = ang_vel.clone()
    if robot_type in FLU_BASE_FRAME_ROBOT_TYPES:
        flipped_ang_vel[:, 0] = ang_vel[:, 0] * -1
        flipped_ang_vel[:, 2] = ang_vel[:, 2] * -1
    else:
        raise ValueError("Unsupported robot type for symmetry operations.")
    return flipped_ang_vel


def flip_projected_gravity(projected_gravity, robot_type: str):
    """Flip the appropriate component of the IMU projected gravity vector based on robot type."""
    flipped_gravity = projected_gravity.clone()
    if robot_type in FLU_BASE_FRAME_ROBOT_TYPES:
        flipped_gravity[:, 1] = projected_gravity[:, 1] * -1
    else:
        raise ValueError("Unsupported robot type for symmetry operations.")
    return flipped_gravity


def flip_joint_or_action(
    tensor,
    mirrored_medial_idx,
    left_idx,
    right_idx,
    mirrored_left_idx,
    mirrored_right_idx,
):
    """Flip joint or action tensors by swapping and negating bilateral joints."""
    flipped_tensor = tensor.clone()

    temp = tensor[:, left_idx]
    flipped_tensor[:, left_idx] = tensor[:, right_idx]
    flipped_tensor[:, right_idx] = temp

    # Negate mirrored bilateral joints after having already swapped left and right
    flipped_tensor[:, mirrored_left_idx] = -1 * flipped_tensor[:, mirrored_left_idx]
    flipped_tensor[:, mirrored_right_idx] = -1 * flipped_tensor[:, mirrored_right_idx]

    flipped_tensor[:, mirrored_medial_idx] = tensor[:, mirrored_medial_idx] * -1
    return flipped_tensor


def flip_base_lin_vel(base_lin_vel):
    """Flip the y component of a base-frame (root link) linear velocity."""
    flipped_lin_vel = base_lin_vel.clone()
    flipped_lin_vel[:, 1] = base_lin_vel[:, 1] * -1
    return flipped_lin_vel


def flip_foot_height_scans(foot_height_scans):
    """Flip foot height scans along the width dimension."""
    return torch.flip(foot_height_scans, dims=[1])


def flip_height_scan(env, height_scan, scanner_name: str = "height_scanner"):
    """Flip a height scan (reshaped by scanner pattern size/resolution) about the lateral axis."""
    scanner_cfg = getattr(env.cfg.scene, scanner_name)
    scan_size = scanner_cfg.pattern_cfg.size
    scan_res = scanner_cfg.pattern_cfg.resolution

    n_x = int(round(scan_size[0] / scan_res)) + 1
    n_y = int(round(scan_size[1] / scan_res)) + 1
    if scanner_cfg.pattern_cfg.ordering == "xy":
        grid = height_scan.reshape(height_scan.shape[0], n_y, n_x)
        flipped_height_scan = torch.flip(grid, dims=[1])
    else:
        grid = height_scan.reshape(height_scan.shape[0], n_x, n_y)
        flipped_height_scan = torch.flip(grid, dims=[2])

    return flipped_height_scan.reshape((flipped_height_scan.shape[0], -1))


def flip_masses(masses, left_idx, right_idx):
    """Flip body masses by swapping left/right bodies."""
    flipped_masses = masses.clone()
    temp = masses[:, left_idx]
    flipped_masses[:, left_idx] = masses[:, right_idx]
    flipped_masses[:, right_idx] = temp
    return flipped_masses


def _device_index_args(args: dict | None, device) -> dict | None:
    """``args`` with each index list as a long tensor on ``device``.

    Indexing a CUDA tensor with a Python list copies the list to the device on every call, which
    also cannot be captured in a CUDA graph.
    """
    if args is None:
        return None
    return {
        k: torch.tensor(v, dtype=torch.long, device=device) if isinstance(v, (list, tuple)) else v
        for k, v in args.items()
    }


class SymmetryManager:
    """Manages symmetry-related operations for policy and critic in RL."""

    # Left/right critic terms the mirror swaps, flipped together by the left term's function. The
    # right term's function is ``None``.
    MERGED_CRITIC_TERMS = {"left_foot_height_scan": "right_foot_height_scan"}

    def __init__(
        self,
        env,
        actor_critic: HIMActorCritic,
    ):
        self.actor_critic = actor_critic
        self.env = env
        self.symmetry_functions = self._create_symmetry_functions()
        for group in ("policy", "critic"):
            for term_name in self.actor_critic.obs_spec.get(group, {}):
                if term_name not in self.symmetry_functions:
                    raise KeyError(
                        f"No symmetry function registered for observation '{term_name}'. "
                        f"Add an entry to SymmetryManager._create_symmetry_functions()."
                    )
        self.policy_inds, self.critic_inds = self._get_feature_inds()
        # The per-term flips index the (CUDA) observations with these; index tensors already on the
        # device avoid a host-to-device copy per call, which a CUDA graph also cannot capture.
        device = getattr(env, "device", "cpu")
        self._policy_inds_device = {k: torch.as_tensor(v, device=device) for k, v in self.policy_inds.items()}
        self._critic_inds_device = {k: torch.as_tensor(v, device=device) for k, v in self.critic_inds.items()}
        # Pre-compute permutation + sign tensors for ``flip_obs`` /
        # ``flip_critic_obs`` so the runtime call collapses to one ``index_select``
        # plus a multiply, instead of ~one indexed-write kernel per (obs term ×
        # n_history step). Falls back to the slow per-term loop if any registered
        # symmetry function isn't a permutation+sign linear map (e.g. one that
        # adds a constant offset).
        self._policy_flip_fast = self._try_build_flip_perm(
            group="policy",
            inds_map=self.policy_inds,
            n_history=self.env.n_history,
        )
        self._critic_flip_fast = self._try_build_flip_perm(
            group="critic",
            inds_map=self.critic_inds,
            n_history=1,
        )
        # Guard against a fast path that builds but silently disagrees with the
        # per-term reference (e.g. an index-map bug, or a flip func that probes
        # as linear+sign but isn't on real data). Validate each fast path
        # against its slow counterpart on a random batch; drop it on mismatch so
        # we fall back to the always-correct per-term loop rather than train on
        # wrong symmetry.
        self._policy_flip_fast = self._validate_flip_fast(self._policy_flip_fast, self._flip_obs_slow, label="policy")
        self._critic_flip_fast = self._validate_flip_fast(
            self._critic_flip_fast, self._flip_critic_obs_slow, label="critic"
        )

    def _try_build_flip_perm(self, group: str, inds_map: dict, n_history: int):
        """Probe each registered flip func with a one-hot identity probe and a
        zero probe to extract a (perm, sign) representation of the whole
        per-step flip operation.

        Why: the per-term torch path does ~O(n_terms * n_history) boolean-
        indexed scatters per call. Each scatter dispatch fences. Replacing
        the whole flip with one ``index_select`` + multiply collapses that
        to two kernels.

        Returns ``None`` if any term's flip func isn't a pure permutation+sign
        linear map (e.g. one with a constant offset).
        Caller must fall back to the slow path.
        """
        spec = self.actor_critic.obs_spec.get(group, {})
        if not spec:
            return None
        # ``obs_spec`` values may be ints or shape tuples — derive the per-step
        # dim from the inds map instead, which already merged things like
        # ``right_foot_height_scan`` into ``left_foot_height_scan``.
        one_step_dim = sum(int(inds.numel()) for inds in inds_map.values())
        device = self.env.device

        perm_one_step = torch.arange(one_step_dim, dtype=torch.long, device=device)
        sign_one_step = torch.ones(one_step_dim, dtype=torch.float32, device=device)

        for term_name, inds in inds_map.items():
            func = self.symmetry_functions.get(term_name)
            if func is None:
                # ``right_foot_height_scan`` is registered as None on the
                # policy side; never iterated on the critic side because
                # ``_get_feature_inds`` merges and deletes it.
                continue
            d = inds.numel()
            if d == 0:
                continue
            try:
                eye = torch.eye(d, dtype=torch.float32, device=device)
                zero = torch.zeros(1, d, dtype=torch.float32, device=device)
                with torch.no_grad():
                    eye_out = func(eye)
                    zero_out = func(zero)
            except Exception:
                # A flip that is not implemented, missing scene attrs from
                # flip_height_scan, etc.
                return None
            # Affine guard: f(0) must be 0 for the linear representation to
            # be exact. Catches anything with a bias.
            if not torch.allclose(zero_out, torch.zeros_like(zero_out), atol=1e-6):
                return None
            if eye_out.shape != (d, d):
                return None
            # eye_out[i, j] = output[j] when input was the i-th basis vector,
            # i.e. the linear coefficient mapping input dim i -> output dim j.
            nonzero = eye_out.abs() > 1e-5
            if (nonzero.sum(dim=0) != 1).any():
                return None
            src_local = eye_out.abs().argmax(dim=0)  # (d,) which input dim feeds each output dim
            sign_local = eye_out.gather(0, src_local.unsqueeze(0)).squeeze(0)
            if not torch.all((sign_local.abs() - 1.0).abs() < 1e-5):
                return None

            inds_t = inds.to(device=device, dtype=torch.long)
            perm_one_step[inds_t] = inds_t[src_local]
            sign_one_step[inds_t] = sign_local

        if n_history > 1:
            offsets = torch.arange(n_history, device=device, dtype=torch.long) * one_step_dim
            perm = (perm_one_step.unsqueeze(0) + offsets.unsqueeze(1)).reshape(-1)
            sign = sign_one_step.repeat(n_history)
        else:
            perm = perm_one_step
            sign = sign_one_step
        return {"perm": perm.contiguous(), "sign": sign.contiguous()}

    def _validate_flip_fast(self, fast, slow_fn, label: str):
        """Confirm a fast (perm, sign) flip agrees with the per-term reference.

        Runs both on a random batch sized to the fast path's flat dim and
        returns ``fast`` only if the two match. On any mismatch (or error) we
        warn and return ``None`` so the caller falls back to the correct slow
        loop. Cheap: one comparison at construction, never on the hot path.
        """
        if fast is None:
            return None
        try:
            flat_dim = int(fast["perm"].numel())
            probe = torch.randn(4, flat_dim, device=self.env.device)
            fast_out = probe.index_select(1, fast["perm"]) * fast["sign"]
            slow_out = slow_fn(probe)
            if fast_out.shape == slow_out.shape and torch.allclose(fast_out, slow_out, atol=1e-5):
                return fast
            warnings.warn(
                f"SymmetryManager: {label} fast flip disagreed with the per-term reference; "
                f"falling back to the slow path.",
                stacklevel=2,
            )
        except Exception as e:
            warnings.warn(
                f"SymmetryManager: {label} fast flip validation raised {e!r}; falling back to the slow path.",
                stacklevel=2,
            )
        return None

    def _get_feature_inds(self):
        self.policy_inds = {
            term_name: get_inds(self.actor_critic.obs_spec["policy"], [term_name], n_history=1)
            for term_name in self.actor_critic.obs_spec["policy"]
        }
        self.critic_inds = {
            term_name: get_inds(self.actor_critic.obs_spec["critic"], [term_name], n_history=1)
            for term_name in self.actor_critic.obs_spec["critic"]
        }

        # The mirror swaps the left and right terms of each pair, so each pair flips as one block,
        # under the left term.
        for left, right in self.MERGED_CRITIC_TERMS.items():
            if left in self.critic_inds:
                self.critic_inds[left] = get_inds(self.actor_critic.obs_spec["critic"], [left, right], n_history=1)
                del self.critic_inds[right]
        return self.policy_inds, self.critic_inds

    def _get_joint_symmetry_indices(self, joint_names, robot_type):
        return get_joint_symmetry_indices(joint_names, robot_type)

    def _create_symmetry_functions(self):
        """Create symmetry function mappings for policy and critic obs terms."""
        action_term = self.env.unwrapped.action_manager.get_term("joint_pos")
        # For partial control actions, use controllable joint names instead of all joints
        controllable_names = getattr(action_term, "controllable_joint_names", None)
        action_names = controllable_names if controllable_names is not None else action_term._joint_names
        joint_pos_names = self.env.cfg.observations.policy.joint_pos.params["asset_cfg"].joint_names
        joint_vel_names = self.env.cfg.observations.policy.joint_vel.params["asset_cfg"].joint_names
        if joint_pos_names is None:
            joint_pos_names = self.env.unwrapped.scene["robot"].data.joint_names
        if joint_vel_names is None:
            joint_vel_names = self.env.unwrapped.scene["robot"].data.joint_names
        body_names = list(self.env.unwrapped.scene["robot"].data.body_names)

        # Filter body names to match the mass observation, which excludes
        # near-zero-mass reference-frame bodies (imu_link, heel_link, etc.).
        # TODO: refactor mass thresholding — this threshold (0.002) is duplicated
        # in mdp/observations/body.py:masses(). Extract to a shared constant.
        asset = self.env.unwrapped.scene["robot"]
        body_mass = asset.data.body_mass
        if hasattr(body_mass, "torch"):
            body_mass = body_mass.torch
        all_masses = body_mass.to(self.env.device)
        nonzero_mask = all_masses[0] > 0.002
        if nonzero_mask.sum() < all_masses.shape[1]:
            skipped = [n for n, keep in zip(body_names, nonzero_mask.tolist(), strict=True) if not keep]
            filtered_body_names = [n for n, keep in zip(body_names, nonzero_mask.tolist(), strict=True) if keep]
            warnings.warn(
                f"flip_masses: skipping {len(skipped)} near-zero-mass bodies from symmetry indices: {skipped}",
                stacklevel=2,
            )
        else:
            filtered_body_names = body_names

        # Get robot type and relevant indices
        robot_type = _get_robot_type(self.env.unwrapped.scene["robot"].data.joint_names)
        joint_pos_args = dataclasses.asdict(self._get_joint_symmetry_indices(joint_pos_names, robot_type))
        joint_vel_args = dataclasses.asdict(self._get_joint_symmetry_indices(joint_vel_names, robot_type))
        action_args = dataclasses.asdict(self._get_joint_symmetry_indices(action_names, robot_type))
        left_idx, right_idx, _, _ = get_left_right_idx(filtered_body_names, left_tag="left_", right_tag="right_")
        body_args = {"left_idx": left_idx, "right_idx": right_idx}
        device = getattr(self.env.unwrapped, "device", "cpu")
        joint_pos_args, joint_vel_args, action_args, body_args = (
            _device_index_args(args, device) for args in (joint_pos_args, joint_vel_args, action_args, body_args)
        )
        # For subclasses that register flips for further terms.
        self._robot_type = robot_type
        self._index_args = {"joint_pos": joint_pos_args, "joint_vel": joint_vel_args, "action": action_args}

        symmetry_functions = {
            "velocity_commands": flip_velocity_commands,
            "base_ang_vel": lambda t: flip_ang_vel(t, robot_type),
            "projected_gravity": lambda t: flip_projected_gravity(t, robot_type),
            "joint_pos": lambda t: flip_joint_or_action(t, **joint_pos_args),
            "joint_vel": lambda t: flip_joint_or_action(t, **joint_vel_args),
            "last_actions": lambda t: flip_joint_or_action(t, **action_args),
            "base_lin_vel": flip_base_lin_vel,
            "left_foot_height_scan": flip_foot_height_scans,
            "right_foot_height_scan": None,
            "height_scan": lambda t: flip_height_scan(self.env, t, "height_scanner"),
            "default_joint_pos": lambda t: flip_joint_or_action(t, **joint_pos_args),
            "mass": lambda t: flip_masses(t, **body_args),
        }

        return symmetry_functions

    def _flip_one_step_obs(self, obs):
        """Flip one-step observations based on symmetry functions."""
        flipped_obs = obs.clone()
        for term_name in self.actor_critic.obs_spec["policy"]:
            func = self.symmetry_functions[term_name]
            inds = self._policy_inds_device[term_name]
            flipped_obs[:, inds] = func(obs[:, inds])
        return flipped_obs

    def flip_obs(self, obs):
        """Flip multi-step observations by processing each step."""
        if self._policy_flip_fast is not None:
            return obs.index_select(1, self._policy_flip_fast["perm"]) * self._policy_flip_fast["sign"]
        return self._flip_obs_slow(obs)

    def _flip_obs_slow(self, obs):
        """Ground-truth per-term flip over the multi-step policy observation.

        The vectorized ``index_select`` fast path in ``flip_obs`` is validated
        against this at init (see ``_validate_flip_fast``); this is the fallback
        whenever the fast path can't be built or fails validation.
        """
        n_dims = obs.shape[1]
        n_one_step_obs = int(n_dims / self.env.n_history)
        flipped_obs = obs.clone()
        for n_step in range(self.env.n_history):
            start = n_step * n_one_step_obs
            stop = (n_step + 1) * n_one_step_obs
            flipped_obs[:, start:stop] = self._flip_one_step_obs(obs[:, start:stop])
        return flipped_obs

    def flip_critic_obs(self, critic_obs):
        """Flip critic observations based on symmetry functions."""
        if self._critic_flip_fast is not None:
            return critic_obs.index_select(1, self._critic_flip_fast["perm"]) * self._critic_flip_fast["sign"]
        return self._flip_critic_obs_slow(critic_obs)

    def _flip_critic_obs_slow(self, critic_obs):
        """Ground-truth per-term flip over the (single-step) critic observation.

        Fallback for ``flip_critic_obs``; also the reference the fast path is
        validated against at init (see ``_validate_flip_fast``).
        """
        flipped_critic_obs = critic_obs.clone()
        for term_name in self.actor_critic.obs_spec["critic"]:
            if term_name in self.MERGED_CRITIC_TERMS.values():
                continue
            func = self.symmetry_functions[term_name]
            inds = self._critic_inds_device[term_name]
            flipped_critic_obs[:, inds] = func(critic_obs[:, inds])
        return flipped_critic_obs

    def flip_last_actions(self, last_actions):
        """Flip last actions based on the policy symmetry function."""
        return self.symmetry_functions["last_actions"](last_actions.clone())

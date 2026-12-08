# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import warnings
from pathlib import Path

import torch
from isaaclab.utils import DelayBuffer
from isaaclab.utils.math import quat_apply_inverse, quat_mul
from rsl_rl.modules.normalization import EmpiricalNormalization

from fauna_lab.envs.articulation import CurrentLimitedArticulation
from fauna_lab.rl.inference.policy_wrapper import PolicyWrapper
from fauna_lab.rl.normalization import AdaptiveEmpiricalNormalization
from fauna_lab.rl.utils import (
    NUM_CAN_BUSES,
    build_can_bus_joint_masks,
    parse_can_bus_slot,
    resolve_can_bus_config,
)

# Command inputs read from the command term their observation term names; extended by registration.
COMMANDS = [
    "velocity_commands",
]

ROS_OBSERVATION_SUFFIX = "_ros"


def _set_up_bias_joint_params(joint_params, exp_cfg, num_envs, device):
    joint_params["biased_joint_names"] = exp_cfg["inference"]["joint_action_bias"]["joint_names"]
    joint_params["action_bias_limit"] = exp_cfg["inference"]["joint_action_bias"]["bias_limit"]
    joint_params["action_bias_compliance_threshold"] = exp_cfg["inference"]["joint_action_bias"].get(
        "compliance_threshold"
    )
    # Use action_joint_names (the joints we actually control) instead of joint_names (all joints)
    action_joint_names = joint_params.get("action_joint_names", joint_params["joint_names"])
    joint_params["biased_joint_ids"] = [
        i
        for i, name in enumerate(action_joint_names)
        if any(bias_joint in name for bias_joint in joint_params["biased_joint_names"])
    ]
    joint_params["action_bias_stiffness"] = torch.zeros(
        (num_envs, len(action_joint_names)),
        device=device,
    )
    joint_params["action_bias_stiffness"][:, joint_params["biased_joint_ids"]] = exp_cfg["inference"][
        "joint_action_bias"
    ]["bias_stiffness"]
    return joint_params


def _load_training_joint_names(resume_path: str | Path | None) -> list[str] | None:
    """Read the joint-name order the policy was trained against.

    Newton (Isaac Lab v3) and PhysX (Isaac Lab v2) enumerate the same USD
    articulation in different orders, so a pre-v3 ONNX cannot be played under v3
    without permuting obs and actions. The trained order is recorded as
    ``policy_joint_names`` in the most recent ``exported_ckpts/*/settings.json``
    next to the resume checkpoint. Returns ``None`` if no exported settings file
    is found, in which case the bridge falls back to the runtime articulation
    order (correct only for natively-v3-trained checkpoints).
    """
    if resume_path is None:
        return None
    run_dir = Path(resume_path).parent
    exported_root = run_dir / "exported_ckpts"
    if not exported_root.is_dir():
        return None
    settings_files = sorted(exported_root.glob("*/settings.json"), key=lambda p: p.stat().st_mtime)
    if not settings_files:
        return None
    with open(settings_files[-1]) as f:
        data = json.load(f)
    names = data.get("policy_joint_names")
    if not names:
        return None
    return list(names)


class SimEnvInferenceBridge:
    def __init__(
        self,
        actor_critic,
        policy_wrapper,
        env,
        obs_normalizer,
        exp_cfg,
        *args,
        resume_path: str | Path | None = None,
        **kwargs,
    ) -> None:
        self._env = env
        self._num_envs = self._env.num_envs
        self._device = env.device

        # Joint order recorded at training/export time. When the runtime
        # articulation enumerates joints in a different order (e.g. a Newton
        # runtime playing a PhysX-trained checkpoint), we permute obs/actions at
        # the bridge boundary so the policy MLP always sees its training order.
        # None = no exported settings found; fall back to runtime order.
        self._training_joint_names = _load_training_joint_names(resume_path)

        # Delay buffers for inputs
        self._create_delay_buffers(exp_cfg["inference"]["time_lag"], self._num_envs, self._device)

        raw_input_keys = self._resolve_input_keys(actor_critic, self._env.unwrapped.observation_manager)

        # Observation terms with the ROS suffix are not graph inputs.
        self._input_keys = [k for k in raw_input_keys if ROS_OBSERVATION_SUFFIX not in k]

        self._gravity_vector = torch.tensor([0.0, 0.0, -1.0]).to(self._device)

        self._norm_params = self._get_norm_params(obs_normalizer)
        (
            self._num_actions,
            self._action_keys,
            self._joint_params,
            self._motor_params,
            self._phase_params,
        ) = self._get_joint_params(exp_cfg)

        # Permutation that converts an action vector ordered by
        # training_joint_names back into the env's action-term order. Built
        # only when training and runtime orderings differ; otherwise None and
        # __call__ skips the permutation.
        self._action_perm_to_runtime = self._build_action_perm_to_runtime()

        # ``PolicyWrapper`` builds its actor on the CPU, but every tensor fed to it lives on ``env.device``
        # (cuda for GPU play). ONNX records no device, so the exported graph is unaffected.
        self._policy = self._init_policy(actor_critic, policy_wrapper, exp_cfg, obs_normalizer).to(self._device)

    @property
    def ordered_joint_names(self):
        return self._joint_names

    @property
    def action_joint_names(self):
        # Controllable joints in action-space order. Matches ordered_joint_names for
        # full-control policies; differs for partial-control (subset of the full
        # articulation). Exposed so deployment can recover action-space ordering when
        # ordered_joint_names has been expanded to the full articulation.
        # The joint_params property, not the attribute: a subclass may expose another joint set.
        return self.joint_params["action_joint_names"]

    @property
    def input_keys(self):
        return self._policy.input_keys

    @property
    def carry_items(self):
        return self._policy.carry_items

    @property
    def carry_init(self) -> dict[str, list[float]]:
        """Initial values for carry buffers to embed in settings.json."""
        return getattr(self._policy, "carry_init", {})

    @property
    def output_keys(self):
        return self._policy.output_keys

    @property
    def can_bus_config(self):
        return self.joint_params.get("can_bus_config")

    def _build_can_bus_aggregation_buffers(self) -> None:
        """Build `[NUM_CAN_BUSES, num_policy_joints]` bool masks ordered [CAN1..CAN<N>] for bus aggregation."""
        # The joint_params property, not the attribute: it is the joint set self._joint_ids indexes.
        joint_names = self.joint_params["joint_names"]
        num_joints = len(joint_names)
        masks = torch.zeros(NUM_CAN_BUSES, num_joints, dtype=torch.bool, device=self._device)
        can_bus_config = self.joint_params.get("can_bus_config") or {}
        bus_name_to_mask = build_can_bus_joint_masks(can_bus_config, joint_names, device=self._device)
        for bus_name, mask in bus_name_to_mask.items():
            masks[parse_can_bus_slot(bus_name)] = mask
        self._can_bus_aggregation_masks = masks

    def _aggregate_per_bus_current(self, policy_joint_currents: torch.Tensor) -> torch.Tensor:
        """Sum per-policy-joint currents into a [num_envs, NUM_CAN_BUSES] tensor ordered [CAN1..CAN<N>]."""
        if not hasattr(self, "_can_bus_aggregation_masks"):
            self._build_can_bus_aggregation_buffers()
        # [num_envs, num_joints] @ [num_joints, 6] -> [num_envs, 6]
        return policy_joint_currents @ self._can_bus_aggregation_masks.to(policy_joint_currents.dtype).T

    @property
    def joint_params(self):
        """Joint params of the joints this bridge commands, used by the validators (current limiting,
        joint param matching, motor target checks)."""
        return self._joint_params

    @property
    def policy_wrapper(self):
        """The PolicyWrapper instance produced at construction."""
        return self._policy

    @property
    def default_joint_pos(self):
        return self._default_joint_pos

    @property
    def default_joint_stiffness(self):
        return self._policy.default_stiffness

    @property
    def default_joint_damping(self):
        return self._policy.default_damping

    @property
    def joint_pos_action_scale(self):
        return self._policy.joint_pos_action_scale

    def _base_policy_kwargs(self, exp_cfg) -> dict:
        return {
            "action_keys": self._action_keys,
            "action_dim": self._num_actions,
            "joint_params": self._joint_params,
            "motor_params": self._motor_params,
            "norm_params": self._norm_params,
            "phase_params": self._phase_params,
            "num_envs": self._num_envs,
            "joint_overrides": exp_cfg.get("exporting", {}).get("joint_overrides", None),
            "device": self._device,
        }

    def _resolve_input_keys(self, actor_critic, obs_manager) -> list[str]:
        """The policy's observation terms, which the deploy side feeds as graph inputs."""
        if "policy" not in obs_manager.active_terms:
            raise ValueError("No 'policy' obs group found; cannot resolve input_keys for the inference bridge.")
        return obs_manager.active_terms["policy"]

    def _extra_policy_kwargs(self, policy_wrapper, exp_cfg, policy_kwargs: dict) -> dict:
        """Wrapper constructor kwargs specific to ``policy_wrapper``'s type, added to ``policy_kwargs``."""
        return {}

    def _init_policy(self, actor_critic, policy_wrapper, exp_cfg, obs_normalizer):
        policy_kwargs = self._base_policy_kwargs(exp_cfg)

        if not issubclass(policy_wrapper, PolicyWrapper):
            raise ValueError("The exporter cls must be a subclass of PolicyWrapper.")

        policy_kwargs.update(self._extra_policy_kwargs(policy_wrapper, exp_cfg, policy_kwargs))

        return policy_wrapper(
            actor_critic=actor_critic,
            input_keys=self._input_keys,
            **policy_kwargs,
        )

    def _build_action_perm_to_runtime(self) -> torch.Tensor | None:
        """Permutation that maps training-order actions to action-term order.

        ``self._joint_params["action_ids"]`` is the controllable-joint id list in
        *training* order (set by ``_resolve_action_ids``). The env's action term
        owns the same set of joints in *runtime* order (its native enumeration).
        Build a ``[num_action_joints]`` long-tensor ``perm`` such that
        ``actions[:, perm]`` reorders policy outputs from training order into
        action-term order. Returns None when training order matches runtime
        order — in that case no permutation is needed.
        """
        if self._training_joint_names is None:
            return None
        action_ids_training = self._joint_params["action_ids"]
        action_term = self._env.unwrapped.action_manager._terms[self._action_keys[0]]
        runtime_ids = getattr(action_term, "controllable_joint_ids", None)
        if runtime_ids is None:
            runtime_names = list(self._env.unwrapped.scene["robot"].data.joint_names)
            runtime_ids = [runtime_names.index(n) for n in action_term._joint_names]
        else:
            runtime_ids = list(runtime_ids)
        if list(runtime_ids) == list(action_ids_training):
            return None
        position_in_training = {jid: i for i, jid in enumerate(action_ids_training)}
        perm = [position_in_training[jid] for jid in runtime_ids]
        return torch.tensor(perm, dtype=torch.long, device=self._device)

    def _get_norm_params(self, obs_normalizer) -> dict:
        norm_params = {}
        if isinstance(obs_normalizer, torch.nn.Identity):
            norm_params["obs_mean"] = 0.0
            norm_params["obs_std"] = 1.0
            norm_params["eps"] = 0.0
        elif isinstance(obs_normalizer, (EmpiricalNormalization, AdaptiveEmpiricalNormalization)):
            norm_params["obs_mean"] = obs_normalizer._mean.clone().to(  # type: ignore
                self._device
            )
            norm_params["obs_std"] = obs_normalizer._std.clone().to(self._device)
            norm_params["eps"] = obs_normalizer.eps
            if hasattr(obs_normalizer, "_skip_inds"):
                norm_params["skip_norm_inds"] = obs_normalizer._skip_inds.clone().to(self._device)
        elif (group_params := self._group_norm_params(obs_normalizer)) is not None:
            norm_params.update(group_params)
        else:
            raise ValueError(
                "Obs normalizer must be Identity, EmpiricalNormalization or AdaptiveEmpiricalNormalization."
            )

        return norm_params

    def _group_norm_params(self, obs_normalizer) -> dict | None:
        """Norm params for a normalizer type ``_get_norm_params`` does not handle; None for none."""
        return None

    def _policy_obs_cfg(self):
        """The observation group cfg whose joint terms select the policy's joints."""
        return self._env.cfg.observations.policy

    def _get_joint_params(self, exp_cfg):
        env_unwrapped = self._env.unwrapped
        robot = env_unwrapped.scene["robot"]
        policy_cfg = self._policy_obs_cfg()
        action_manager = env_unwrapped.action_manager
        obs_manager = env_unwrapped.observation_manager

        action_keys = list(action_manager._terms.keys())
        num_actions = action_manager.total_action_dim

        joint_params = {}

        self._joint_ids = self._resolve_joint_ids(policy_cfg, env_unwrapped, robot)
        joint_params["joint_ids"] = self._joint_ids
        joint_params["joint_names"] = [robot.data.joint_names[i] for i in self._joint_ids]

        action_term = action_manager._terms[action_keys[0]]
        action_ids, joint_params["num_action_joints"] = self._resolve_action_ids(action_term, robot)
        joint_params["action_ids"] = action_ids
        self._joint_names = [robot.data.joint_names[idx] for idx in action_ids]
        joint_params["action_joint_names"] = self._joint_names

        # Detect partial-control action terms as a single trio
        # (fixed_joint_ids, fixed_joint_values, fixed_joint_names).
        # Present on JointPositionPartialControlAction; the three are
        # inseparable by contract, so gate all three on one hasattr check.
        is_partial_control = hasattr(action_term, "fixed_joint_ids")
        if is_partial_control:
            fixed_joint_ids = list(action_term.fixed_joint_ids)
            fixed_joint_names = list(action_term.fixed_joint_names)
            joint_params["fixed_joint_ids"] = fixed_joint_ids
            # fixed_joint_values is (1, num_fixed_joints), squeeze to (num_fixed_joints,)
            joint_params["fixed_joint_values"] = action_term.fixed_joint_values.squeeze(0).clone()
            num_all_joints = len(action_ids) + len(fixed_joint_ids)
            joint_params["num_all_joints"] = num_all_joints
            articulation_joint_names = [""] * num_all_joints
            for idx, name in zip(action_ids, self._joint_names, strict=True):
                articulation_joint_names[idx] = name
            for idx, name in zip(fixed_joint_ids, fixed_joint_names, strict=True):
                articulation_joint_names[idx] = name
            joint_params["articulation_joint_names"] = articulation_joint_names
        else:
            assert action_ids == sorted(action_ids), (
                f"Non-partial action term must list joints in articulation order; got action_ids={action_ids}"
            )
            joint_params["fixed_joint_ids"] = None
            joint_params["fixed_joint_values"] = None
            joint_params["num_all_joints"] = None
            joint_params["articulation_joint_names"] = joint_params["action_joint_names"]

        # Handles models trained with a subset of joints (e.g., upper body only)
        obs_term_dims = obs_manager.group_obs_term_dim.get("policy", [])
        obs_active_terms = obs_manager.active_terms.get("policy", [])
        obs_last_actions_dim = None
        for term_name, dim_tuple in zip(obs_active_terms, obs_term_dims, strict=False):
            if term_name == "last_actions":
                obs_last_actions_dim = dim_tuple[0] if dim_tuple else None
                break

        if obs_last_actions_dim is not None and obs_last_actions_dim != len(action_ids):
            # Partial-control terms size last_actions to match the controllable subset,
            # so this branch should never fire for them. Any other mismatch means the
            # obs layout and the action term disagree on which joints the policy drives;
            # silent first-N truncation would bind the policy to the wrong joints.
            raise ValueError(
                f"Observation manager's last_actions dim ({obs_last_actions_dim}) does not match "
                f"action term's controllable-joint count ({len(action_ids)}). "
                "The obs-space last_actions and action-space controllable joints must align; "
                "fix the env config so they describe the same joint subset."
            )

        # Set up bias params after action_joint_names is known (must match action dimension)
        joint_params = _set_up_bias_joint_params(joint_params, exp_cfg, self._num_envs, self._device)

        usd_joint_pos = robot.data.default_joint_pos[0, :].to(self._device)
        self._default_joint_pos = usd_joint_pos[self._joint_ids]
        self._joint_limits = robot.data.joint_limits

        joint_params["joint_pos_offset"] = usd_joint_pos
        joint_params["action_joint_pos_offset"] = usd_joint_pos[action_ids]
        joint_params["action_joint_pos_scale"] = action_manager._terms[action_keys[0]]._scale

        joint_stiffness, joint_damping = self._extract_actuator_gain_params(robot)

        # Default stiffness and damping params (for controllable joints)
        joint_params["default_stiffness"] = (
            torch.tensor(
                [joint_stiffness[name] for name in self._joint_names],
                device=self._device,
            )
            .unsqueeze(0)
            .repeat(self._num_envs, 1)
        )
        joint_params["default_damping"] = (
            torch.tensor([joint_damping[name] for name in self._joint_names], device=self._device)
            .unsqueeze(0)
            .repeat(self._num_envs, 1)
        )

        if is_partial_control:
            fixed_joint_names = action_term.fixed_joint_names
            joint_params["fixed_joint_stiffness"] = torch.tensor(
                [joint_stiffness[name] for name in fixed_joint_names],
                device=self._device,
            )
            joint_params["fixed_joint_damping"] = torch.tensor(
                [joint_damping[name] for name in fixed_joint_names],
                device=self._device,
            )

            # Expand export properties to full joint space when using partial control.
            # The policy wrapper outputs full-articulation joint targets, so export
            # metadata (joint names, defaults, gains) must match that shape. This
            # intentionally overloads self._joint_names / self._default_joint_pos:
            # for non-partial control they are controllable-length; for partial control
            # they are full-articulation length. ordered_joint_names / default_joint_pos
            # always match the policy wrapper's output dimension, which is what
            # downstream exporters (inference.py:_save_policy_settings) need.
            num_all = joint_params["num_all_joints"]
            fixed_ids = joint_params["fixed_joint_ids"]

            self._joint_names = list(robot.data.joint_names)
            self._default_joint_pos = usd_joint_pos.clone()

            full_stiffness = torch.zeros(num_all, device=self._device)
            controllable_stiffness = torch.tensor(
                [joint_stiffness[name] for name in joint_params["action_joint_names"]],
                device=self._device,
            )
            full_stiffness[action_ids] = controllable_stiffness
            full_stiffness[fixed_ids] = joint_params["fixed_joint_stiffness"]
            joint_params["default_stiffness"] = full_stiffness.unsqueeze(0).repeat(self._num_envs, 1)

            full_damping = torch.zeros(num_all, device=self._device)
            controllable_damping = torch.tensor(
                [joint_damping[name] for name in joint_params["action_joint_names"]],
                device=self._device,
            )
            full_damping[action_ids] = controllable_damping
            full_damping[fixed_ids] = joint_params["fixed_joint_damping"]
            joint_params["default_damping"] = full_damping.unsqueeze(0).repeat(self._num_envs, 1)
        else:
            joint_params["fixed_joint_stiffness"] = None
            joint_params["fixed_joint_damping"] = None

        # Offsets/scales used when stiffness is a predicted action
        (
            joint_params["action_stiffness_offset"],
            joint_params["action_stiffness_scale"],
        ) = self._resolve_action_offsets(action_manager, action_keys, "stiffness")

        # Offsets/scales used when damping is a predicted action
        joint_params["action_damping_offset"], joint_params["action_damping_scale"] = self._resolve_action_offsets(
            action_manager, action_keys, "damping"
        )

        motor_params = self._get_motor_constants(robot, usd_joint_pos)

        joint_params["max_total_current"] = exp_cfg["inference"]["max_total_current"]
        joint_params["per_can_bus_limits"] = exp_cfg["inference"].get("per_can_bus_limits", False)
        joint_params["can_bus_config"] = resolve_can_bus_config(joint_params["per_can_bus_limits"])
        if joint_params["can_bus_config"] is not None:
            limits_summary = {bus: limit for bus, (_, limit) in joint_params["can_bus_config"].items()}
            print(f"[PolicyWrapper] Per-CAN-bus current limits: {limits_summary}")
        # Telemetry-only per-bus grouping for the expected_current_per_bus estimate.
        # Read from the robot's articulation cfg; unset for robots that group the
        # estimate by can_bus_config.
        joint_params["current_estimate_bus_config"] = getattr(robot.cfg, "current_estimate_bus_config", None)
        # Closed-loop current limiting requires (a) warn_max_current disabled — when it's
        # enabled, the play loop owns excess-current detection — and (b) a CurrentLimitedArticulation,
        # which is the only robot type whose sim bridge populates measured_bus_currents /
        # measured_total_current. On a plain Articulation the wrapper has no measurements to
        # close the loop on, so it must skip _current_limit_gains and fall back to predicted.
        warn_max_current = exp_cfg["inference"].get("warn_max_current", False)
        joint_params["apply_current_limits"] = not warn_max_current and isinstance(robot, CurrentLimitedArticulation)

        phase_params = {}
        phase_params["phase_start_offset"] = exp_cfg["inference"]["phase_start_offset"]
        phase_params["phase_completion_threshold"] = exp_cfg["inference"]["phase_completion_threshold"]
        phase_params["num_period_timesteps"] = exp_cfg["inference"]["num_period_timesteps"]
        if not (0 <= phase_params["phase_completion_threshold"] <= 1):
            raise ValueError("Phase completion threshold must be between 0 and 1.")
        if not (0 <= phase_params["phase_start_offset"] <= 1):
            raise ValueError("Phase start offset must be between 0 and 1.")
        if not (phase_params["phase_start_offset"] < phase_params["phase_completion_threshold"]):
            raise ValueError("Phase start offset must be less than completion threshold.")

        return num_actions, action_keys, joint_params, motor_params, phase_params

    def _extract_actuator_gain_params(self, robot):
        # Read NOMINAL gains from ``robot.data.default_joint_*``, not the live
        # ``actuator.stiffness`` / ``.damping`` buffers: reset-mode events may
        # mutate the live gains in place before export runs, and the exported
        # baseline must be episode-independent.
        default_stiffness = robot.data.default_joint_stiffness[0]
        default_damping = robot.data.default_joint_damping[0]
        stiffness, damping = {}, {}
        for actuator in robot.actuators.values():
            joint_ids = range(robot.num_joints) if isinstance(actuator.joint_indices, slice) else actuator.joint_indices
            for joint_name, joint_id in zip(actuator.joint_names, joint_ids, strict=True):
                stiffness[joint_name] = default_stiffness[joint_id].cpu().item()
                damping[joint_name] = default_damping[joint_id].cpu().item()

        return stiffness, damping

    def _resolve_joint_ids(self, policy_cfg, env_unwrapped, robot):
        # Training-time joint order takes priority: we want the policy MLP to
        # always see joints in the order it was trained against, regardless of
        # how the runtime articulation enumerates them.
        if self._training_joint_names is not None:
            return self._build_training_order_joint_ids(robot, self._training_joint_names)

        joint_ids = None
        asset_cfg = policy_cfg.joint_pos.params.get("asset_cfg")
        if asset_cfg:
            joint_names_cfg = getattr(asset_cfg, "joint_names", None)
            if isinstance(asset_cfg.joint_ids, list):
                return asset_cfg.joint_ids
            asset_cfg._resolve_joint_names(env_unwrapped.scene)
            joint_ids = asset_cfg.joint_ids

            # If resolution failed but we have explicit joint names, manually resolve them
            if (joint_ids is None or isinstance(joint_ids, slice)) and joint_names_cfg:
                all_joint_names = list(robot.data.joint_names)
                joint_ids = []
                for name in joint_names_cfg:
                    if name in all_joint_names:
                        joint_ids.append(all_joint_names.index(name))
                if not joint_ids:
                    joint_ids = None  # Fall through to default

        if joint_ids is None or isinstance(joint_ids, slice):
            n_joints = robot.data.joint_pos.shape[-1]
            joint_ids = list(range(n_joints))

        return joint_ids

    @staticmethod
    def _build_training_order_joint_ids(robot, training_joint_names: list[str]) -> list[int]:
        runtime_names = list(robot.data.joint_names)
        runtime_index = {name: i for i, name in enumerate(runtime_names)}
        missing = [n for n in training_joint_names if n not in runtime_index]
        if missing:
            raise ValueError(
                f"Trained-policy joints missing from runtime articulation: {missing}. Runtime joints: {runtime_names}"
            )
        extra = [n for n in runtime_names if n not in training_joint_names]
        if extra:
            warnings.warn(
                f"Runtime articulation has joints not present at training time: {extra}. "
                "These joints will be ignored by the policy.",
                UserWarning,
                stacklevel=2,
            )
        return [runtime_index[n] for n in training_joint_names]

    def _resolve_action_ids(self, term, robot):
        # action_dim accounts for partial control (controllable joints only) whereas
        # JointPositionPartialControlAction's inherited _num_joints is full articulation.
        num_action_joints = term.action_dim

        # Partial-control terms expose controllable_joint_ids as a public property;
        # plain JointAction has no public joint-id accessor, so fall back to resolving
        # term._joint_names against the articulation order. This avoids binding to
        # term._joint_ids, which IsaacLab may set to slice(None) when the term covers
        # the entire articulation.
        controllable_ids = getattr(term, "controllable_joint_ids", None)
        if controllable_ids is None:
            all_joint_names = list(robot.data.joint_names)
            controllable_ids = [all_joint_names.index(name) for name in term._joint_names]
        else:
            controllable_ids = list(controllable_ids)

        # Reorder controllable joints to match training order so policy output
        # slot `i` maps to training_joint_names[i]. The bridge then permutes
        # outputs["actions"] back to runtime order before env.step.
        if self._training_joint_names is not None:
            controllable_ids = self._reorder_action_ids_to_training(robot, controllable_ids)

        return controllable_ids, num_action_joints

    def _reorder_action_ids_to_training(self, robot, controllable_ids: list[int]) -> list[int]:
        """Reorder controllable_ids to match training_joint_names.

        Output slot ``i`` corresponds to ``training_joint_names[i]``; preserves
        only joints that actually appear among the controllable set, in
        training order.
        """
        runtime_names = list(robot.data.joint_names)
        controllable_names = {runtime_names[i] for i in controllable_ids}
        ordered: list[int] = []
        runtime_index = {name: i for i, name in enumerate(runtime_names)}
        for name in self._training_joint_names:
            if name in controllable_names:
                ordered.append(runtime_index[name])
        return ordered

    def _resolve_action_offsets(self, action_manager, action_keys, param_name):
        if param_name in action_keys:
            offset = action_manager._terms[param_name]._offset
            scale = action_manager._terms[param_name]._scale
        else:
            offset, scale = 0.0, 0.0

        return offset, scale

    def _create_delay_buffers(self, time_lag: int, num_envs: int, device: str) -> None:
        # Create a delay buffer for IMU quaternion
        self._delayed_imu_quat = DelayBuffer(time_lag, num_envs, device=device)
        self._delayed_imu_quat.set_time_lag(time_lag)

        # Create a delay buffer for base angular velocity
        self._delayed_imu_ang_vel = DelayBuffer(time_lag, num_envs, device=device)
        self._delayed_imu_ang_vel.set_time_lag(time_lag)

    def reset(self, mask: torch.Tensor) -> None:
        """Drop the delayed IMU readings of the envs in ``mask`` (they just reset)."""
        env_ids = mask.nonzero(as_tuple=False).squeeze(-1)
        self._delayed_imu_quat.reset(env_ids)
        self._delayed_imu_ang_vel.reset(env_ids)

    def _live_joint_obs(self, env, robot_asset) -> tuple[torch.Tensor, torch.Tensor]:
        """Policy-frame ``(joint_pos_rel, joint_vel)`` read from the articulation's live state."""
        del env
        # Newton-backed articulations expose .data buffers as ProxyArrays; the obs-term
        # equivalents (mdp.joint_pos_rel etc.) unwrap with .torch before indexing.
        joint_pos = robot_asset.data.joint_pos
        if hasattr(joint_pos, "torch"):
            joint_pos = joint_pos.torch
        joint_vel = robot_asset.data.joint_vel
        if hasattr(joint_vel, "torch"):
            joint_vel = joint_vel.torch
        joint_pos_rel = (
            torch.clip(
                joint_pos[..., self._joint_ids].to(self._device),
                min=self._joint_limits[:, self._joint_ids, 0],
                max=self._joint_limits[:, self._joint_ids, 1],
            )
            - self._default_joint_pos
        )
        return joint_pos_rel, joint_vel[..., self._joint_ids].to(self._device)

    def get_measurements(self, env):
        """Retrieve sensor measurements from the environment as a dict."""
        measured_obs = {}

        robot_asset = env.unwrapped.scene["robot"]

        # Use the observation manager directly (correct filtering) when the policy observes a different joint set
        obs_manager = env.unwrapped.observation_manager
        active_terms = obs_manager.active_terms.get("policy", [])
        term_dims = obs_manager.group_obs_term_dim.get("policy", [])

        term_to_dim = {}
        if len(active_terms) == len(term_dims):
            for term_name, dim_tuple in zip(active_terms, term_dims, strict=True):
                term_to_dim[term_name] = dim_tuple[0] if dim_tuple else 0

        use_obs_manager = "joint_pos" in term_to_dim and term_to_dim.get("joint_pos", 0) != len(self._joint_ids)

        if use_obs_manager:
            policy_obs_tensor = obs_manager.compute_group("policy")

            idx = 0
            for term_name in active_terms:
                dim = term_to_dim.get(term_name, 0)
                if dim > 0:
                    measured_obs[term_name] = policy_obs_tensor[:, idx : idx + dim].to(self._device)
                    idx += dim
        else:
            measured_obs["joint_pos"], measured_obs["joint_vel"] = self._live_joint_obs(env, robot_asset)

        # Measured per-CAN-bus and global currents for closed-loop gain scaling. Populated each
        # physics substep by CurrentLimitedArticulation's current limiting; absent on plain
        # Articulation, in which case the policy wrapper falls back to predicted current.
        if hasattr(robot_asset.data, "current"):
            policy_joint_currents = robot_asset.data.current[..., self._joint_ids].to(self._device)
            measured_obs["measured_bus_currents"] = self._aggregate_per_bus_current(policy_joint_currents)
            measured_obs["measured_total_current"] = policy_joint_currents.sum(dim=-1, keepdim=True)

        # IMU data. Lab v3 ImuData carries no quat_w; the scene parents the
        # "imu" sensor on the robot's torso, so we pull the host body's world
        # quaternion (XYZW) directly from the articulation, then compose the
        # IMU's offset.rot to recover the IMU site frame -- the frame in which
        # `imu.data.ang_vel_b` is expressed.
        imu_body_idx = robot_asset.body_names.index("torso_link")
        imu_quat_w = robot_asset.data.body_link_quat_w[:, imu_body_idx]
        if hasattr(imu_quat_w, "torch"):
            imu_quat_w = imu_quat_w.torch
        imu = env.unwrapped.scene["imu"]
        offset_quat = torch.tensor(imu.cfg.offset.rot, device=imu_quat_w.device, dtype=imu_quat_w.dtype).expand_as(
            imu_quat_w
        )
        imu_quat_w = quat_mul(imu_quat_w, offset_quat)
        quat = self._delayed_imu_quat.compute(imu_quat_w)
        measured_obs["projected_gravity"] = quat_apply_inverse(
            quat,
            self._gravity_vector.unsqueeze(0).repeat(quat.shape[0], 1),
        )
        ang_vel_b = imu.data.ang_vel_b
        if hasattr(ang_vel_b, "torch"):
            ang_vel_b = ang_vel_b.torch
        measured_obs["base_ang_vel"] = self._delayed_imu_ang_vel.compute(ang_vel_b)

        # Velocity data. Newton-backed articulations expose .data buffers as
        # ProxyArrays (Warp); .torch unwraps to a torch.Tensor. The obs-term
        # equivalents (mdp.imu_ang_vel etc.) all do this conversion explicitly,
        # so the manual fallback path here must mirror them or the policy MLP
        # ends up reading mismatched dtypes.
        base_lin_vel = robot_asset.data.root_lin_vel_b
        if hasattr(base_lin_vel, "torch"):
            base_lin_vel = base_lin_vel.torch
        measured_obs["base_lin_vel"] = base_lin_vel

        if hasattr(env.cfg.observations.policy, "estimated_base_lin_vel"):
            estimated = env.cfg.observations.policy.estimated_base_lin_vel
            measured_obs["estimated_base_lin_vel"] = estimated.func(env.unwrapped, **estimated.params).to(self._device)

        measured_obs["root_pos_w"] = robot_asset.data.root_pos_w - env.unwrapped.scene.env_origins
        root_quat_w = robot_asset.data.root_quat_w
        measured_obs["root_quat_w"] = root_quat_w.torch if hasattr(root_quat_w, "torch") else root_quat_w

        if hasattr(env.cfg.observations.policy, "height_scan"):
            scan = env.cfg.observations.policy.height_scan
            try:
                if hasattr(scan.params, "kwargs") and hasattr(scan.params["kwargs"], "head_asset_cfg"):  # noqa: SIM102
                    if type(scan.params["kwargs"]["head_asset_cfg"].body_ids) is not list:
                        scan.params["kwargs"]["head_asset_cfg"].resolve(env.unwrapped.scene)
            except Exception as e:
                print(f"Could not resolve head_asset_cfg in height_scan obs config. {e}")
            measured_obs["height_scan"] = scan.func(env.unwrapped, **scan.params).to(self._device)
            if scan.clip:
                measured_obs["height_scan"] = measured_obs["height_scan"].clip_(min=scan.clip[0], max=scan.clip[1])

        if hasattr(env.cfg.observations.policy, "estimated_base_lin_vel"):
            estimated = env.cfg.observations.policy.estimated_base_lin_vel
            measured_obs["estimated_base_lin_vel"] = estimated.func(env.unwrapped, **estimated.params).to(self._device)

        if len(env.unwrapped.command_manager.active_terms) > 0:
            for command in COMMANDS:
                if command in self._input_keys:
                    command_name = getattr(env.cfg.observations.policy, command).params["command_name"]
                    measured_obs[command] = env.unwrapped.command_manager.get_command(command_name)

        return measured_obs

    @staticmethod
    def _resolve_motor_property(actuator, property_name):
        """Read one motor property off an actuator, instance attribute first.

        ``saturation_effort`` is reachable only through the *config*: isaaclab's
        ``DCMotor`` keeps the resolved value in a private ``_saturation_effort``
        (``actuator_pd.py``), a convention ``DelayedDCMotor`` mirrors, so an
        instance-only lookup finds nothing. The config declares it as a plain float,
        so read that when the instance has no such attribute.

        ``None`` is the declared way to say "this actuator has no such property" —
        either the config class does not define it (isaaclab's ``ImplicitActuator``
        has no ``saturation_effort``) or it defines it optional with a ``None``
        default (``current_model_a``). Anything else unusable — ``MISSING`` on a
        mandatory field, a per-joint dict that cannot be scattered by joint index —
        is a declaration that never got filled in, and raises rather than passing a
        zero downstream where it would read as "no limit".
        """
        value = getattr(actuator, property_name, None)
        if value is None:
            value = getattr(actuator.cfg, property_name, None)
        if isinstance(value, torch.Tensor) or (isinstance(value, (int, float)) and not isinstance(value, bool)):
            return value
        if value is None:
            return None
        raise ValueError(
            f"{type(actuator.cfg).__name__} declares {property_name}={value!r}, which cannot be read as a "
            f"per-joint motor property. Give it a value on the actuator config, or leave it None to declare "
            f"that {type(actuator).__name__} has no {property_name}."
        )

    def _extract_motor_property(self, robot, usd_joint_pos, property_name):
        property_tensor = torch.zeros_like(usd_joint_pos)
        for actuator in robot.actuators.values():
            property_value = self._resolve_motor_property(actuator, property_name)
            if property_value is not None:
                # IsaacLab actuator properties may be 2D [num_envs, num_joints], extract first row
                if isinstance(property_value, torch.Tensor) and property_value.dim() > 1:
                    property_value = property_value[0]
                property_tensor[actuator.joint_indices] = property_value
        return property_tensor

    def _extract_envelope_property(self, robot, usd_joint_pos, property_name):
        """Read one DC torque-envelope property, which every actuator must declare.

        PolicyWrapper clips the expected torque against the envelope on every joint, so
        an actuator without one (isaaclab's ``ImplicitActuator`` has no
        ``saturation_effort``) cannot be exported: nothing here knows what bounds it.
        """
        undeclared = sorted(
            {
                type(actuator).__name__
                for actuator in robot.actuators.values()
                if self._resolve_motor_property(actuator, property_name) is None
            }
        )
        if undeclared:
            raise ValueError(
                f"Actuators {undeclared} declare no {property_name}, so the policy's expected torque "
                "cannot be clipped against a DC motor envelope on their joints. Use a DC motor "
                "actuator config (e.g. DelayedDCMotorCfg) that declares saturation_effort, "
                "velocity_limit and effort_limit."
            )
        return self._extract_motor_property(robot, usd_joint_pos, property_name)

    def _get_motor_constants(self, robot, usd_joint_pos):
        motor_constants = {
            "torque_constant": self._extract_motor_property(robot, usd_joint_pos, "torque_constant"),
            "winding_resistance": self._extract_motor_property(robot, usd_joint_pos, "winding_resistance"),
            "efficiency": self._extract_motor_property(robot, usd_joint_pos, "efficiency"),
            "bus_voltage": self._extract_motor_property(robot, usd_joint_pos, "bus_voltage"),
        }
        # DC motor torque-speed envelope. PolicyWrapper clips against it on every joint
        # with no opt-out, so it always ships, complete.
        for envelope_property in PolicyWrapper.ENVELOPE_PARAMS:
            motor_constants[envelope_property] = self._extract_envelope_property(
                robot, usd_joint_pos, envelope_property
            )
        # Empirical power-law bus-current coefficients. The actuator exposes a
        # presence flag (``has_current_model``) and the fitted coefficients.
        # A current-computing robot must have a fit on every joint; PolicyWrapper validates the mask is
        # all-ones at construction and DelayedDCMotor.compute_current raises
        # otherwise.
        motor_constants["current_model_mask"] = self._extract_motor_property(robot, usd_joint_pos, "has_current_model")
        motor_constants["current_model_a"] = self._extract_motor_property(robot, usd_joint_pos, "current_model_a")
        motor_constants["current_model_n"] = self._extract_motor_property(robot, usd_joint_pos, "current_model_n")
        motor_constants["current_model_eta"] = self._extract_motor_property(robot, usd_joint_pos, "current_model_eta")
        return motor_constants

    def __call__(self, inputs):
        outputs = self._policy(inputs)
        if self._action_perm_to_runtime is not None:
            outputs["actions"] = outputs["actions"][:, self._action_perm_to_runtime]
        return outputs

    def export_policy(
        self,
        sample_input_dict: dict,
        sample_output_dict: dict,
        export_path_root: Path,
        onnx: bool = True,
        onnx_optimize: bool = True,
    ) -> None:
        self._policy.num_envs = 1

        if onnx:
            torch.onnx.export(
                self._policy,
                ({"inputs": sample_input_dict},),
                (export_path_root / "policy.onnx").resolve(),
                input_names=list(sample_input_dict.keys()),
                output_names=list(sample_output_dict.keys()),
                opset_version=21,
                dynamo=True,
                optimize=onnx_optimize,
            )
        else:
            traced_script_module = torch.jit.script(self._policy)
            traced_script_module.save((export_path_root / "policy.pt").resolve())

        self._policy.num_envs = self._num_envs

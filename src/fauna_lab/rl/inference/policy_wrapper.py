# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod
from copy import deepcopy as copy

import torch
import torch.nn as nn

from fauna_lab.rl.utils import build_can_bus_joint_masks, parse_can_bus_slot
from sprout_motor_params import bus_current


class PolicyWrapper(nn.Module, ABC):
    # The DC motor torque-speed envelope, which is exported and clipped against as a set.
    ENVELOPE_PARAMS = ("saturation_effort", "velocity_limit", "effort_limit")

    def __init__(
        self,
        actor_critic,
        input_keys: list[str],
        action_keys: list[str],
        action_dim: int,
        joint_params: dict,
        motor_params: dict,
        norm_params: dict,
        num_envs: int = 1,
        joint_overrides: dict | None = None,
        device: str | torch.device = "cpu",
        *args,
        **kwargs,
    ) -> None:
        super().__init__()

        self._num_envs = num_envs
        self._action_dim = action_dim

        # Inference device. Defaults to "cpu", the device the ONNX export traces on.
        # Subclasses copy actor / estimator / encoder modules onto this device so a
        # GPU-resident env can run an in-process GPU policy.
        self._inference_device = torch.device(device)

        # Networks and related params
        self._actor = copy(actor_critic.actor).to(self._inference_device)
        self._action_lim = actor_critic.cfg.action_lim

        self._num_one_step_obs = actor_critic.num_one_step_obs
        self._n_history = actor_critic.n_history

        self._input_keys = input_keys

        self._action_keys = action_keys

        self._norm_params = norm_params
        self._joint_params = joint_params
        self._motor_params = motor_params
        self._require_current_model_fits()
        # Whether this policy models motor current: a fit is present on at least
        # one joint. Computed once here (a Python bool, so it is a static branch
        # under torch.export) and honored by _compute_per_joint_current, keeping
        # the compute path in agreement with _require_current_model_fits — which
        # allows the mask-absent (synthetic wrappers) and all-zero (non-DC robots)
        # cases. A *partial* fit has already been rejected above.
        _mask = motor_params.get("current_model_mask")
        self._models_current = (
            motor_params.get("current_model_a") is not None
            and _mask is not None
            and bool(torch.as_tensor(_mask).bool().any())
        )
        self._require_envelope_params()

        self.register_buffer("default_stiffness", joint_params["default_stiffness"])
        self.register_buffer("action_bias_stiffness", joint_params["action_bias_stiffness"])
        self.register_buffer("default_damping", joint_params["default_damping"])

        # Joint override configuration and name-to-index mappings.
        # _obs_joint_name_to_idx indexes the obs subset (inputs["joint_pos"]).
        # _joint_name_to_idx indexes scaled_actions["joint_pos"] at override time.
        # Under partial control _expand_to_full_joint_space has already padded
        # the tensor to full articulation; under non-partial control shipping
        # action terms list joints in articulation order, so articulation
        # indices coincide with action-space indices in both regimes.
        self._joint_overrides = joint_overrides
        self._obs_joint_name_to_idx = {name: i for i, name in enumerate(joint_params["joint_names"])}
        self._joint_name_to_idx = {name: i for i, name in enumerate(joint_params["articulation_joint_names"])}

        # Build CAN bus masks for per-bus current limiting (ONNX-compatible)
        self._bus_mask_names: list[str] = []
        self._can_bus_limits: list[float] = []
        # Slot index into `measured_bus_currents` (NUM_CAN_BUSES-vector [CAN1..]) for each mask in insertion order.
        # Populated so the closed-loop branch can read the pre-aggregated measurement directly.
        self._can_bus_measured_slots: list[int] = []
        can_bus_config = joint_params.get("can_bus_config")
        if can_bus_config is not None:
            joint_names = joint_params["articulation_joint_names"]
            bus_name_to_mask = build_can_bus_joint_masks(can_bus_config, joint_names)
            for bus_idx, (bus_name, (_joint_patterns, current_limit)) in enumerate(can_bus_config.items()):
                bus_mask = bus_name_to_mask.get(bus_name)
                if bus_mask is None:
                    continue
                self.register_buffer(f"_can_bus_mask_{bus_idx}", bus_mask)
                self._bus_mask_names.append(f"_can_bus_mask_{bus_idx}")
                self._can_bus_limits.append(current_limit)
                self._can_bus_measured_slots.append(parse_can_bus_slot(bus_name))

        # Telemetry-only per-bus grouping for the expected_current_per_bus estimate.
        # Independent of can_bus_config above: no parse_can_bus_slot, so it is not
        # tied to the fixed NUM_CAN_BUSES-wide measured_bus_currents vector and can
        # span a robot's true bus topology. Falls back to
        # _can_bus_masks in _compute_per_bus_current when this is unset.
        self._estimate_mask_names: list[str] = []
        current_estimate_bus_config = joint_params.get("current_estimate_bus_config")
        if current_estimate_bus_config is not None:
            joint_names = joint_params["articulation_joint_names"]
            estimate_name_to_mask = build_can_bus_joint_masks(current_estimate_bus_config, joint_names)
            for bus_idx, bus_name in enumerate(current_estimate_bus_config):
                bus_mask = estimate_name_to_mask.get(bus_name)
                if bus_mask is None:
                    continue
                self.register_buffer(f"_current_estimate_mask_{bus_idx}", bus_mask)
                self._estimate_mask_names.append(f"_current_estimate_mask_{bus_idx}")

        # Partial-control config: when set, the wrapper drives only a subset of the
        # robot's joints; the rest are held at fixed values from the action term cfg.
        # Index lists and per-joint constants are registered as buffers so they:
        #   - move with the module on .to(device)
        #   - get hoisted into ONNX initializers (no duplicate-constant graphs that
        #     break LiftConstantsToInitializersPass)
        action_ids = joint_params.get("action_ids")
        fixed_joint_ids = joint_params.get("fixed_joint_ids")
        fixed_joint_values = joint_params.get("fixed_joint_values")
        fixed_joint_stiffness = joint_params.get("fixed_joint_stiffness")
        fixed_joint_damping = joint_params.get("fixed_joint_damping")
        num_all_joints = joint_params.get("num_all_joints")

        is_partial = (
            action_ids is not None
            and fixed_joint_ids is not None
            and fixed_joint_values is not None
            and num_all_joints is not None
        )
        self._num_all_joints = num_all_joints if num_all_joints is not None else 0

        if is_partial:
            self.register_buffer("_action_joint_ids", torch.as_tensor(action_ids, dtype=torch.long))
            self.register_buffer("_fixed_joint_ids", torch.as_tensor(fixed_joint_ids, dtype=torch.long))
            self.register_buffer("_fixed_joint_values", fixed_joint_values.to(torch.float32).clone())
            if fixed_joint_stiffness is not None and fixed_joint_damping is not None:
                self.register_buffer("_fixed_joint_stiffness", fixed_joint_stiffness.to(torch.float32).clone())
                self.register_buffer("_fixed_joint_damping", fixed_joint_damping.to(torch.float32).clone())
            else:
                self._fixed_joint_stiffness = None
                self._fixed_joint_damping = None
        else:
            self._action_joint_ids = None
            self._fixed_joint_ids = None
            self._fixed_joint_values = None
            self._fixed_joint_stiffness = None
            self._fixed_joint_damping = None

    @property
    def _partial_control(self) -> bool:
        """Whether this wrapper is configured for partial joint control.

        Derived from the registered buffers so the flag stays consistent with
        the tensor state (including after ``load_state_dict``) rather than
        living as a separate Python-only attribute.
        """
        return self._action_joint_ids is not None

    @property
    def _can_bus_masks(self) -> list[torch.Tensor]:
        """The CAN bus mask buffers, in the order of ``_can_bus_limits``.

        Read from the buffers on each access, so the list follows a move, a cast or a swap of a buffer.
        """
        return [getattr(self, name) for name in self._bus_mask_names]

    @property
    def _current_estimate_masks(self) -> list[torch.Tensor]:
        """The current-estimate mask buffers, read from the buffers on each access."""
        return [getattr(self, name) for name in self._estimate_mask_names]

    def _expand_to_full_joint_space(self, scaled_actions: dict[str, torch.Tensor]) -> None:
        """Expand controllable-joint values + fixed-joint values into full-articulation space.

        Mutates ``scaled_actions`` in place: ``joint_pos``, and — when fixed-joint
        gains are available — ``stiffness`` and ``damping`` are replaced with
        full-articulation-sized tensors. Returns nothing; callers should read
        the mutated dict directly.

        Telemetry (``expected_torque`` etc.) is computed *after* this call in
        ``_postprocess_actions``, so it inherits the expanded full-articulation
        width. The C++ deploy side stores ``expected_torque`` as a
        variable-length ``std::vector<float>`` and does not reindex it, so the
        wider output is consumed safely.

        Only called when ``self._partial_control`` is True, which guarantees
        the index/value buffers below are non-None.
        """
        assert self._fixed_joint_values is not None  # noqa: S101  (partial-control invariant)
        batch_size = scaled_actions["joint_pos"].shape[0]
        device = scaled_actions["joint_pos"].device
        n_all = self._num_all_joints

        full_joint_pos = torch.zeros(batch_size, n_all, device=device)
        full_joint_pos[:, self._action_joint_ids] = scaled_actions["joint_pos"]
        full_joint_pos[:, self._fixed_joint_ids] = self._fixed_joint_values.unsqueeze(0).expand(batch_size, -1)
        scaled_actions["joint_pos"] = full_joint_pos

        if self._fixed_joint_stiffness is not None and self._fixed_joint_damping is not None:
            for key, fixed_buf in (
                ("stiffness", self._fixed_joint_stiffness),
                ("damping", self._fixed_joint_damping),
            ):
                full = torch.zeros(batch_size, n_all, device=device)
                full[:, self._action_joint_ids] = scaled_actions[key]
                full[:, self._fixed_joint_ids] = fixed_buf.unsqueeze(0).expand(batch_size, -1)
                scaled_actions[key] = full

    @property
    def joint_pos_action_scale(self):
        return self._joint_params["action_joint_pos_scale"]

    @property
    def input_keys(self):
        return self._input_keys

    @property
    @abstractmethod
    def carry_items(self):
        """
        Use this to initialize the carry tensors.
        NOTE: Important to maintain the order of the keys in the output dictionary since
        this affects export.
        """
        pass

    @property
    def output_keys(self):
        """
        Use this while exporting the policy.
        NOTE: Important to maintain the order of the keys in the output dictionary since
        this affects export.
        """
        return [
            "actions",
            "motor_targets",
            "stiffness",
            "damping",
            "expected_torque",
            "expected_total_current",
            "expected_current_per_bus",
            "unlimited_expected_torque",
            "unlimited_expected_total_current",
            "unlimited_expected_current_per_bus",
        ] + [f"updated_{carry_key}" for carry_key in self.carry_items]

    def _normalize_obs(self, obs: torch.Tensor) -> torch.Tensor:
        normalized = (obs - self._norm_params["obs_mean"]) / (self._norm_params["obs_std"] + self._norm_params["eps"])
        skip_inds = self._norm_params.get("skip_norm_inds")
        if skip_inds is not None:
            normalized[:, skip_inds] = obs[:, skip_inds]
        return normalized

    def _handle_zero_obs_hist(self, obs: torch.Tensor) -> torch.Tensor:
        # Empirical obs normalization does not work with zeros initialization
        # for the obs hist. Instead we fill with the current obs.
        return torch.concatenate([obs for _ in range(self._n_history)], dim=-1)

    def _scale_actions(self, actions: torch.Tensor) -> dict[str, torch.Tensor]:
        # Assuming that there is no compute overhead (for copying the tensor)
        scaled_actions = {
            "stiffness": self.default_stiffness.clone(),
            "damping": self.default_damping.clone(),
        }

        for idx, key in enumerate(self._action_keys):
            scaled_actions[key] = (
                self._joint_params[f"action_{key}_scale"]
                * actions[
                    :,
                    idx * self._joint_params["num_action_joints"] : (idx + 1) * self._joint_params["num_action_joints"],
                ]
            ) + self._joint_params[f"action_{key}_offset"]

        if self._partial_control:
            for key in ("stiffness", "damping"):
                if key not in self._action_keys:
                    scaled_actions[key] = scaled_actions[key][:, self._action_joint_ids]

        return scaled_actions  # type: ignore

    def _require_current_model_fits(self) -> None:
        """Fail fast on a *partial* current-model fit.

        A robot where some joints have a power-law fit and others do not would
        estimate current for only part of the robot. Detect that as a hard,
        visible error at construction.

        ``has_current_model`` (the mask) is 1.0 exactly where a joint has a bench
        fit. We enforce ONLY when it is present and mixed (some 1, some 0):

        * mask absent — synthetic/minimal wrappers (e.g. parity tests) that don't
          model current; nothing to enforce.
        * all zeros — a non-DC robot (isaaclab ``DCMotorCfg``/G1 expose no
          ``has_current_model``, so the bridge fills zeros); it doesn't use this
          power-law path.
        * all ones — fully fitted (Sprout); fine.

        An actuator that genuinely lacks a fit still fails visibly the moment its
        current is computed (``DelayedDCMotor.compute_current``).
        """
        mask = self._motor_params.get("current_model_mask")
        if mask is None:
            return
        mask_tensor = torch.as_tensor(mask).bool()
        if bool(mask_tensor.any()) and not bool(mask_tensor.all()):
            joint_names = self._joint_params.get("articulation_joint_names", [])
            unfit = [
                joint_names[i] if i < len(joint_names) else str(i)
                for i, has_fit in enumerate(mask_tensor)
                if not has_fit
            ]
            raise ValueError(
                f"Partial current-model fit: joints {unfit} have no empirical power-law fit while "
                "others on the robot do. Add their SKU fits to sprout_motor_params.current_model._SKU_TO_FIT / "
                "CURRENT_MODEL_COEFFS."
            )

    def _require_envelope_params(self) -> None:
        """Fail fast on a torque envelope that cannot bound the expected torque.

        ``_clip_torque_with_motor_limits`` is the only thing between the raw PD
        command and the current estimate that scales gains, and it clips every joint
        with no escape, so an envelope that did not survive export has to fail here
        rather than at the joint: a joint allowed through unbounded feeds the estimate
        a current the motor cannot draw, which drops stiffness on the whole body.

        Every policy ships the envelope, complete: all three parameters, positive on
        every joint. There is no opt-out.
        """
        envelope = {name: self._motor_params.get(name) for name in self.ENVELOPE_PARAMS}
        missing = sorted(name for name, value in envelope.items() if value is None)
        if missing:
            raise ValueError(
                f"DC motor envelope incomplete: {missing} missing or None. The expected torque — and "
                "the current estimated from it, which scales stiffness and damping on every joint — is "
                "clipped against all of "
                f"{list(self.ENVELOPE_PARAMS)}, so every policy must ship them; see "
                "SimEnvInferenceBridge._get_motor_constants."
            )

        saturation_effort = torch.as_tensor(envelope["saturation_effort"]).reshape(-1)
        velocity_limit = torch.as_tensor(envelope["velocity_limit"]).reshape(-1)
        valid = (saturation_effort > 0) & (velocity_limit > 0)
        if bool(valid.all()):
            return

        joint_names = self._joint_params.get("articulation_joint_names", [])
        unbounded = [
            joint_names[i] if i < len(joint_names) else str(i) for i, bounded in enumerate(valid) if not bounded
        ]
        raise ValueError(
            f"Incomplete DC motor envelope on joints {unbounded}: saturation_effort and velocity_limit "
            "must both be positive, since the expected torque this policy reports — and estimates "
            "current from — is clipped against them. Both are read off the actuator in "
            "SimEnvInferenceBridge._get_motor_constants; check that these joints' actuator config "
            "declares them."
        )

    def _compute_per_joint_current(self, torque: torch.Tensor, joint_vel: torch.Tensor) -> torch.Tensor:
        """Battery current required to achieve the given torque.

        Uses the shared empirical power-law model (matches sim
        ``DelayedDCMotor.compute_current``)::

            I = (a*|τ|^n + τ*ω * η^(-sign(τ*ω))) / V_bus

        where η flips from divisor to multiplier under regeneration. A *partial*
        fit is rejected in ``__init__``. When the policy models no current at all — no fit present
        (synthetic/minimal wrappers) or an all-zero mask (non-DC robots) — there
        is nothing to estimate, so return zeros rather than reading absent
        coefficients (``KeyError``) or evaluating ``eta**-1`` on a zero eta
        (``inf``).

        Returns:
            Per-joint current tensor of shape [num_envs, num_joints].
        """
        if not self._models_current:
            return torch.zeros_like(torque)
        current = bus_current(
            torque,
            joint_vel,
            self._motor_params["current_model_a"],
            self._motor_params["current_model_n"],
            self._motor_params["current_model_eta"],
            self._motor_params["bus_voltage"],
        )
        # Eager-only sanity check. Calling `.item()` on a tensor (which `assert
        # <tensor>` does) emits an unbacked symbolic int that `torch.export`
        # cannot prove, breaking ONNX export, so skip it while tracing/compiling.
        if not torch.jit.is_tracing() and not torch.compiler.is_compiling():
            assert torch.isfinite(current).all(), "non-finite per-joint current; check motor coefficients"
        return current

    def _clip_torque_with_motor_limits(self, torque: torch.Tensor, joint_vel: torch.Tensor) -> torch.Tensor:
        """Clamp torque to the DC motor torque-speed envelope.

        The torque-speed envelope is a linear relationship:
            max_torque = saturation_effort * (1 - |velocity| / velocity_limit)

        This represents the physical limitation where motor torque decreases
        as speed increases due to back-EMF.

        Args:
            torque: Desired torque tensor of shape [num_envs, num_joints]
            joint_vel: Joint velocity tensor of shape [num_envs, num_joints]

        Returns:
            Clipped torque tensor respecting the motor envelope.
        """
        saturation_effort = self._motor_params["saturation_effort"]
        velocity_limit = self._motor_params["velocity_limit"]
        effort_limit = self._motor_params["effort_limit"]

        effort_cap = torch.where(effort_limit > 0, effort_limit, saturation_effort)

        # At zero velocity max_effort = saturation_effort; at velocity_limit it reaches 0.
        # Every joint is clipped: there is no per-joint escape from the envelope, because
        # an unbounded expected torque feeds the current estimate a current the motor
        # cannot draw and that drops stiffness on the whole body. ``_require_envelope_params``
        # is what guarantees all three are present and ``velocity_limit`` is positive here.
        max_effort = saturation_effort * (1.0 - joint_vel / velocity_limit)
        max_effort = torch.clip(max_effort, min=torch.zeros_like(max_effort), max=effort_cap)

        min_effort = saturation_effort * (-1.0 - joint_vel / velocity_limit)
        min_effort = torch.clip(min_effort, min=-effort_cap, max=torch.zeros_like(min_effort))

        return torch.clip(torque, min=min_effort, max=max_effort)

    def _compute_expected_torque(
        self,
        scaled_actions: dict[str, torch.Tensor],
        curr_joint_pos: torch.Tensor,
        curr_joint_vel: torch.Tensor,
    ) -> torch.Tensor:
        """Compute expected torque from PD controller with motor envelope clipping.

        Args:
            scaled_actions: Dictionary containing joint_pos, stiffness, damping
            curr_joint_pos: Current joint positions [num_envs, num_joints]
            curr_joint_vel: Current joint velocities [num_envs, num_joints]

        Returns:
            Expected torque tensor [num_envs, num_joints]
        """
        error_pos = scaled_actions["joint_pos"] - (curr_joint_pos + self._joint_params["joint_pos_offset"])
        error_vel = -curr_joint_vel
        torque = scaled_actions["stiffness"] * error_pos + scaled_actions["damping"] * error_vel
        return self._clip_torque_with_motor_limits(torque, curr_joint_vel)

    def _compute_per_bus_current(
        self, joint_currents: torch.Tensor, masks: list[torch.Tensor] | None = None
    ) -> torch.Tensor:
        """Compute expected current per CAN bus.

        Args:
            joint_currents: Per-joint current tensor [num_envs, num_joints]
            masks: Bus masks to aggregate over. When ``None``, uses the
                telemetry-only estimate grouping if set, else the
                measured/limiting ``can_bus_config`` masks. Callers that must be
                aligned to a specific grouping (e.g. per-bus current limiting,
                which indexes ``_can_bus_masks``) pass that mask set explicitly so
                the telemetry grouping can never perturb them.

        Returns:
            Per-bus current tensor [num_envs, num_buses]. Returns empty tensor if no masks.
        """
        if masks is None:
            masks = self._current_estimate_masks or self._can_bus_masks
        if not masks:
            return torch.zeros(joint_currents.shape[0], 0, device=joint_currents.device)

        bus_currents = []
        for bus_mask in masks:
            # Sum current for this CAN bus using mask (ONNX-compatible)
            bus_current = torch.sum(joint_currents * bus_mask, dim=-1, keepdim=True)
            bus_currents.append(bus_current)

        return torch.cat(bus_currents, dim=-1)

    def _compute_torque_and_current(
        self,
        scaled_actions: dict[str, torch.Tensor],
        joint_pos: torch.Tensor,
        joint_vel: torch.Tensor,
        per_bus_masks: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute expected torque and current from scaled actions.

        Args:
            scaled_actions: Dict containing joint_pos, stiffness, damping
            joint_pos: Current joint positions [num_envs, num_joints]
            joint_vel: Current joint velocities [num_envs, num_joints]
            per_bus_masks: Bus masks for the per-bus current (see
                ``_compute_per_bus_current``). ``None`` (telemetry) uses the
                estimate grouping; the limiter passes ``_can_bus_masks``.

        Returns:
            Tuple of (expected_torque, expected_total_current, expected_current_per_bus)
        """
        expected_torque = self._compute_expected_torque(scaled_actions, joint_pos, joint_vel)

        joint_currents = self._compute_per_joint_current(expected_torque, joint_vel)

        # keepdim keeps the per-env total as a 1D tensor for ONNX.
        expected_total_current = torch.sum(joint_currents, dim=-1, keepdim=True)

        expected_current_per_bus = self._compute_per_bus_current(joint_currents, per_bus_masks)

        return expected_torque, expected_total_current, expected_current_per_bus

    def _add_dc_motor_telemetry(
        self,
        scaled_actions: dict[str, torch.Tensor],
        joint_pos: torch.Tensor,
        joint_vel: torch.Tensor,
        unlimited_torque: torch.Tensor | None = None,
        unlimited_total_current: torch.Tensor | None = None,
        unlimited_current_per_bus: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute DC motor model telemetry and add to scaled_actions dict.

        Computes expected torque, total current, and per-bus current based on
        the DC motor torque-speed envelope model.

        Args:
            scaled_actions: Dict containing joint_pos, stiffness, damping
            joint_pos: Current joint positions [num_envs, num_joints]
            joint_vel: Current joint velocities [num_envs, num_joints]
            unlimited_torque: Pre-computed unlimited torque (before gain limiting)
            unlimited_total_current: Pre-computed unlimited total current
            unlimited_current_per_bus: Pre-computed unlimited per-bus current

        Returns:
            scaled_actions dict with added telemetry fields:
            - expected_torque: Per-joint expected torque after limiting [num_envs, num_joints]
            - expected_total_current: Total battery current after limiting [num_envs, 1]
            - expected_current_per_bus: Per-CAN-bus current after limiting [num_envs, num_buses]
            - unlimited_expected_torque: Per-joint expected torque before limiting
            - unlimited_expected_total_current: Total battery current before limiting
            - unlimited_expected_current_per_bus: Per-CAN-bus current before limiting
        """
        expected_torque, expected_total_current, expected_current_per_bus = self._compute_torque_and_current(
            scaled_actions, joint_pos, joint_vel
        )

        scaled_actions["expected_torque"] = expected_torque
        scaled_actions["expected_total_current"] = expected_total_current
        scaled_actions["expected_current_per_bus"] = expected_current_per_bus

        if unlimited_torque is not None:
            scaled_actions["unlimited_expected_torque"] = unlimited_torque
        if unlimited_total_current is not None:
            scaled_actions["unlimited_expected_total_current"] = unlimited_total_current
        if unlimited_current_per_bus is not None:
            scaled_actions["unlimited_expected_current_per_bus"] = unlimited_current_per_bus

        return scaled_actions

    def _predicted_gate(self, measured_current: torch.Tensor) -> torch.Tensor:
        """
        Sentinel mask indicating "no current measurement available".

        Returns 0 where ``measured_current`` is non-trivially positive (a real
        measurement exists, so use it), and 1 where it is at/near zero (treat
        as missing and fall back to the predicted current).

        NOTE: The 1e-5 threshold relies on cross-repo coupling — both the sim
        init values (Python) and the C++ default-init on uncalibrated robots
        produce exactly 0.0 for unmeasured currents. If either side starts
        emitting a different sentinel (NaN, -1, small non-zero noise, etc.),
        this gate will silently misbehave and the fallback path must be revisited.
        """
        return 1 - torch.clamp(torch.ceil(measured_current - 1e-5), 0, 1)

    def _current_limit_gains(
        self,
        scaled_actions: dict[str, torch.Tensor],
        curr_joint_pos: torch.Tensor,
        curr_joint_vel: torch.Tensor,
        measured_bus_currents: torch.Tensor,
        measured_total_current: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        # Closed-loop when pre-aggregated bus/total currents are provided; otherwise predict from command.
        # Per-bus prediction MUST be grouped by _can_bus_masks (the measured/limiting
        # config), not the telemetry estimate grouping, since it is indexed by
        # _can_bus_masks order below.
        stiffness = scaled_actions["stiffness"]
        _, total_current_predicted, predicted_current_per_bus = self._compute_torque_and_current(
            scaled_actions, curr_joint_pos, curr_joint_vel, per_bus_masks=self._can_bus_masks
        )

        if self._can_bus_masks:
            # Per-CAN-bus current limiting: scale each bus's joints independently
            scaling = torch.ones_like(stiffness)

            for mask_idx, (bus_mask, bus_limit) in enumerate(
                zip(self._can_bus_masks, self._can_bus_limits, strict=True)
            ):
                # Aggregate measurement comes pre-summed for this CAN bus.
                slot = self._can_bus_measured_slots[mask_idx]
                bus_current_measured = measured_bus_currents[..., slot]
                bus_current = (
                    bus_current_measured
                    + self._predicted_gate(bus_current_measured) * predicted_current_per_bus[:, mask_idx]
                )

                # Compute scaling factor for this bus (only where current is positive).
                bus_scaling = torch.clamp(bus_limit / bus_current, max=1.0)
                positive_current = bus_current > 0.0
                bus_scaling = torch.where(positive_current, bus_scaling, torch.ones_like(bus_scaling))

                # Apply scaling to this bus's joints using mask (ONNX-compatible).
                scaling = torch.where(bus_mask, bus_scaling.unsqueeze(-1), scaling)

            scaled_actions["stiffness"] = scaled_actions["stiffness"] * scaling
            scaled_actions["damping"] = scaled_actions["damping"] * scaling

            # Total current limit is applied after per-bus scaling.
            if self._joint_params.get("max_total_current") is not None:
                # measured_total_current arrives shaped [num_envs, 1]; collapse to [num_envs].
                total_current_measured = measured_total_current.squeeze(-1)
                _, total_current_predicted, _ = self._compute_torque_and_current(
                    scaled_actions, curr_joint_pos, curr_joint_vel
                )
                total_current = (
                    total_current_measured
                    + self._predicted_gate(total_current_measured) * total_current_predicted.flatten()
                )

                total_scaling = torch.clamp(self._joint_params["max_total_current"] / total_current, max=1.0)
                positive_total = total_current > 0.0
                total_scaling = torch.where(positive_total, total_scaling, torch.ones_like(total_scaling))

                scaled_actions["stiffness"] = scaled_actions["stiffness"] * total_scaling.unsqueeze(-1)
                scaled_actions["damping"] = scaled_actions["damping"] * total_scaling.unsqueeze(-1)
        else:
            # Global total current limit only
            total_current_measured = measured_total_current.squeeze(-1)
            total_current = (
                total_current_measured
                + self._predicted_gate(total_current_measured) * total_current_predicted.flatten()
            )

            scaling_factor = torch.clamp(self._joint_params["max_total_current"] / total_current, max=1.0)
            positive_current = total_current > 0.0
            scaling_factor = torch.where(positive_current, scaling_factor, torch.ones_like(scaling_factor))
            scaling = scaling_factor.unsqueeze(-1).expand_as(stiffness)

            scaled_actions["stiffness"] = scaled_actions["stiffness"] * scaling
            scaled_actions["damping"] = scaled_actions["damping"] * scaling

        return scaled_actions

    def _preprocess_inputs(self, inputs: dict[str, torch.Tensor], obs_hist_tensor: torch.Tensor) -> torch.Tensor:
        """Preprocess the inputs before passing to the policy."""
        required_inputs_list = []
        for key in self._input_keys:
            required_inputs_list.append(inputs[key])

        processed_inputs = torch.cat(required_inputs_list, dim=-1)

        # Concat current obs as history if history is empty
        obs_hist_tensor = torch.where(
            torch.all(obs_hist_tensor == 0),
            self._handle_zero_obs_hist(processed_inputs),
            obs_hist_tensor,
        )

        return torch.concatenate(
            [processed_inputs, obs_hist_tensor[:, : -processed_inputs.shape[1]]],
            dim=-1,
        )

    def _compute_scaled_actions(
        self, actions: torch.Tensor, inputs: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Compute scaled action dict from raw network output.

        Subclasses override this to inject alternative scaling (e.g. target-pose
        or reference-pose centering). The base implementation delegates to
        ``_scale_actions``.
        """
        return self._scale_actions(actions)

    def _postprocess_actions(self, actions: torch.Tensor, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        scaled_actions = self._compute_scaled_actions(actions, inputs)

        if self._partial_control:
            self._expand_to_full_joint_space(scaled_actions)

        self._apply_action_overrides(scaled_actions)

        unlimited_torque, unlimited_total_current, unlimited_current_per_bus = self._compute_torque_and_current(
            scaled_actions, inputs["joint_pos"], inputs["joint_vel"]
        )

        if self._joint_params["apply_current_limits"]:
            scaled_actions = self._current_limit_gains(
                scaled_actions,
                inputs["joint_pos"],
                inputs["joint_vel"],
                measured_bus_currents=inputs.get("measured_bus_currents"),
                measured_total_current=inputs.get("measured_total_current"),
            )

        scaled_actions = self._add_dc_motor_telemetry(
            scaled_actions,
            inputs["joint_pos"],
            inputs["joint_vel"],
            unlimited_torque=unlimited_torque,
            unlimited_total_current=unlimited_total_current,
            unlimited_current_per_bus=unlimited_current_per_bus,
        )

        return scaled_actions

    def _bias_actions(self, actions: torch.Tensor, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Bias actions toward the default pose if they exceed the bias limit.

        The default pose is assumed to be the zero vector in the action space. With an
        ``action_bias_compliance_threshold`` set, the bias applies only to envs whose
        ``compliance`` command is strictly above it.
        """
        mask = actions.abs() > self._joint_params["action_bias_limit"]
        compliance_threshold = self._joint_params.get("action_bias_compliance_threshold")
        if compliance_threshold is not None:
            mask = mask & (inputs["compliance"] > compliance_threshold)

        bias = -self.action_bias_stiffness * actions * mask
        return actions + bias

    def _apply_observation_overrides(self, inputs: dict[str, torch.Tensor]) -> None:
        """Apply observation overrides to inputs before policy inference."""
        if self._joint_overrides is None:
            return
        obs_overrides = self._joint_overrides.get("observation_overrides", None)
        if obs_overrides is None:
            return
        for obs_key in ("joint_pos", "joint_vel"):
            key_overrides = obs_overrides.get(obs_key, None)
            if key_overrides is None:
                continue
            for joint_name, value in key_overrides.items():
                if joint_name not in self._obs_joint_name_to_idx:
                    valid_names = list(self._obs_joint_name_to_idx.keys())
                    raise KeyError(f"Joint '{joint_name}' not in observation joints: {valid_names}")
                joint_idx = self._obs_joint_name_to_idx[joint_name]
                inputs[obs_key][:, joint_idx] = value

    def _apply_action_overrides(self, post_processed_actions: dict[str, torch.Tensor]) -> None:
        """Apply action overrides to post-processed joint positions."""
        if self._joint_overrides is None:
            return
        action_overrides = self._joint_overrides.get("action_overrides", None)
        if action_overrides is None:
            return
        for joint_name, value in action_overrides.items():
            if joint_name not in self._joint_name_to_idx:
                valid_names = list(self._joint_name_to_idx.keys())
                raise KeyError(f"Joint '{joint_name}' not in list of joints: {valid_names}")
            joint_idx = self._joint_name_to_idx[joint_name]
            post_processed_actions["joint_pos"][:, joint_idx] = value

    @abstractmethod
    def inference(self, normalized_obs: torch.Tensor) -> torch.Tensor:
        """Compute prescaled actions from normalized observations."""
        pass

    def forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Forward pass of the policy."""
        full_obs = self._preprocess_inputs(inputs, inputs["obs_hist"])
        normalized_obs = self._normalize_obs(full_obs)

        actions, est_obs = self.inference(normalized_obs)
        actions, est_obs = actions.detach(), est_obs.detach()

        actions = self._bias_actions(actions, inputs)

        # Post-process the outputs (includes torque/current computation)
        post_processed_actions = self._postprocess_actions(actions, inputs)

        return {
            "actions": actions,
            "motor_targets": post_processed_actions["joint_pos"],
            "stiffness": post_processed_actions["stiffness"],
            "damping": post_processed_actions["damping"],
            "expected_torque": post_processed_actions["expected_torque"],
            "expected_total_current": post_processed_actions["expected_total_current"],
            "expected_current_per_bus": post_processed_actions["expected_current_per_bus"],
            "unlimited_expected_torque": post_processed_actions["unlimited_expected_torque"],
            "unlimited_expected_total_current": post_processed_actions["unlimited_expected_total_current"],
            "unlimited_expected_current_per_bus": post_processed_actions["unlimited_expected_current_per_bus"],
            "updated_obs_hist": full_obs,
            "updated_last_actions": actions.clone(),
            "est_observations": est_obs,
        }

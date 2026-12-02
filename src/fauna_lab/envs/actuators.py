# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING

import torch
from isaaclab.actuators.actuator_cfg import DelayedPDActuatorCfg
from isaaclab.actuators.actuator_pd import DelayedPDActuator, IdealPDActuator
from isaaclab.utils import DelayBuffer, configclass

import fauna_lab.envs.sync_free_buffers  # noqa: F401  (patches CircularBuffer/DelayBuffer on import)
from sprout_motor_params import bus_current


class DelayedDCMotor(DelayedPDActuator):
    """DCMotor with delayed actuation."""

    cfg: DelayedDCMotorCfg
    """The configuration for the actuator model."""

    def __init__(self, cfg: DelayedDCMotorCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        # Whether the velocity and effort targets can be anything but their initial zeros. True
        # unless the owning articulation tracks its target writes and clears it
        # (``CurrentLimitedArticulation``); while False those two delay buffers are skipped.
        self.velocity_effort_targets_written = True
        if self.cfg.saturation_effort is not None:
            self._saturation_effort = self.cfg.saturation_effort
        else:
            self._saturation_effort = torch.inf

        self.winding_resistance = self.cfg.winding_resistance
        self.torque_constant = self.cfg.torque_constant
        self.efficiency = self.cfg.efficiency
        self.bus_voltage = self.cfg.bus_voltage

        # Empirical power-law bus-current model coefficients (per-SKU). A fit is
        # required to compute current -- but that is enforced lazily in
        # ``compute_current`` (and eagerly for the deploy estimate in PolicyWrapper
        # via has_current_model), NOT here: actuators that never compute current
        # (e.g. a robot cfg without these coefficients) must still construct.
        # ``has_current_model`` is the presence flag deploy extracts to build its
        # per-joint mask.
        self.current_model_a = self.cfg.current_model_a
        self.current_model_n = self.cfg.current_model_n
        self.current_model_eta = self.cfg.current_model_eta
        self.has_current_model = 1.0 if self.current_model_a is not None else 0.0

        self._joint_vel = torch.zeros_like(self.computed_effort)
        self._zeros_effort = torch.zeros_like(self.computed_effort)

        # ActuatorBase resolves the actuator-model velocity limit from whichever cfg
        # field supplied it and defaults it to inf. The DC-motor torque-speed curve
        # divides by it, so an unset limit must fail loudly rather than flatten the
        # curve to a constant saturation torque.
        if not bool(torch.isfinite(self.actuator_velocity_limit).all()):
            raise ValueError("The velocity limit must be provided for the DC motor actuator model.")

        if self.cfg.variable_stiffness:
            self.stiffness_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)
        if self.cfg.variable_damping:
            self.damping_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)

    def reset(self, env_ids: Sequence[int]):
        # env_ids can be a slice
        if env_ids is None or env_ids == slice(None):  # noqa: SIM108
            num_envs = self._num_envs
        else:
            num_envs = len(env_ids)
        time_lags = torch.randint(
            low=self.cfg.min_delay,
            high=self.cfg.max_delay + 1,
            size=(num_envs,),
            dtype=torch.int,
            device=self._device,
        )
        buffers = [self.positions_delay_buffer, self.velocities_delay_buffer, self.efforts_delay_buffer]
        if self.cfg.variable_stiffness:
            buffers.append(self.stiffness_delay_buffer)
        if self.cfg.variable_damping:
            buffers.append(self.damping_delay_buffer)
        # Written into the buffers' lag tensors in place: ``DelayBuffer.set_time_lag`` reduces the
        # lags to host ints (two GPU syncs per buffer) for bounds that the randint range already
        # guarantees, and a reset runs on nearly every env step.
        lag_ids = slice(None) if env_ids is None else env_ids
        for buffer in buffers:
            buffer.time_lags[lag_ids] = time_lags
            buffer.reset(env_ids)

    def compute_gains(self, stiffness, damping):
        if self.cfg.variable_stiffness:
            self.stiffness = self.stiffness_delay_buffer.compute(stiffness)

        if self.cfg.variable_damping:
            self.damping = self.damping_delay_buffer.compute(damping)

    def compute(self, control_action, joint_pos: torch.Tensor, joint_vel: torch.Tensor):
        self._joint_vel[:] = joint_vel
        if self.velocity_effort_targets_written:
            return super().compute(control_action, joint_pos, joint_vel)
        # A delayed stream of zeros is zeros, so only the position targets need their delay buffer;
        # ``DelayedPDActuator.compute`` would push and read all three every physics substep.
        control_action.joint_positions = self.positions_delay_buffer.compute(control_action.joint_positions)
        return IdealPDActuator.compute(self, control_action, joint_pos, joint_vel)

    def _clip_effort(self, effort: torch.Tensor, joint_vel: torch.Tensor | None = None) -> torch.Tensor:
        max_effort = self._saturation_effort * (1.0 - self._joint_vel / self.actuator_velocity_limit)
        max_effort = torch.clip(max_effort, min=self._zeros_effort, max=self.actuator_effort_limit)
        min_effort = self._saturation_effort * (-1.0 - self._joint_vel / self.actuator_velocity_limit)
        min_effort = torch.clip(min_effort, min=-self.actuator_effort_limit, max=self._zeros_effort)
        return torch.clip(effort, min=min_effort, max=max_effort)

    def compute_current(self, torque: torch.Tensor) -> torch.Tensor:
        """Battery current required to achieve the given torque, via the shared
        empirical power-law model (``sprout_motor_params.bus_current``).

        Requires a per-SKU fit: a motor without a complete fit fails here the
        first time current is computed, rather than silently substituting an
        inaccurate estimate.
        """
        if self.current_model_a is None or self.current_model_n is None or self.current_model_eta is None:
            raise ValueError(
                f"DelayedDCMotor for joints {self.cfg.joint_names_expr} has no complete empirical "
                "power-law current-model fit (current_model_a/n/eta must all be set), so its current "
                "cannot be computed. Add the SKU's fit to sprout_motor_params.current_model._SKU_TO_FIT / "
                "CURRENT_MODEL_COEFFS."
            )
        return bus_current(
            torque,
            self._joint_vel,
            self.current_model_a,
            self.current_model_n,
            self.current_model_eta,
            self.bus_voltage,
        )


@configclass
class DelayedDCMotorCfg(DelayedPDActuatorCfg):
    """Configuration for direct control (DC) motor actuator model."""

    class_type: type = DelayedDCMotor

    """Peak motor force/torque of the electric DC motor (in N-m)."""
    saturation_effort: float = MISSING

    """To enable variable gains."""
    variable_stiffness: bool = False
    variable_damping: bool = False

    """Parameters for current computation."""
    winding_resistance: float = MISSING
    torque_constant: float = MISSING
    efficiency: float = MISSING
    bus_voltage: float = MISSING

    # Empirical power-law bus-current model coefficients. compute_current uses
    # I = (a*|tau|^n + tau*omega*eta^(-sign(tau*omega))) / V_bus. Left as None
    # for SKUs without a bench fit; compute_current then raises for that motor.
    current_model_a: float | None = None
    current_model_n: float | None = None
    current_model_eta: float | None = None

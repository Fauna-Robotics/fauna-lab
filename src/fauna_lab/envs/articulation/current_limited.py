# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Portions adapted from Isaac Lab (https://github.com/isaac-sim/IsaacLab):
# Articulation.set_joint_stiffness / set_joint_damping.
# Copyright (c) 2022-2025, The Isaac Lab Project Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Articulation with fauna's current-limited DC-motor actuator model, on PhysX or Newton.

Each physics substep the stock actuator collection runs every actuator group's
``compute`` (delayed PD + DC-motor torque-speed clip). This articulation then
estimates the motor currents from the clipped torques, scales the torques down to the
per-CAN-bus and total current limits, optionally solves and steps the battery model,
and submits the limited torques as the joint effort targets.

``CurrentLimitedArticulation(cfg)`` returns the implementation for the running
physics backend (:mod:`._current_limited_physx` or :mod:`._current_limited_newton`),
both of which are instances of :class:`CurrentLimitedArticulation`. Lab v3's
``Articulation`` factory only accepts subclasses defined inside the ``isaaclab``
package, so the implementations subclass the concrete backend articulations instead.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from isaaclab.actuators import ActuatorCollection
from isaaclab.assets.articulation.articulation_cfg import ArticulationCfg
from isaaclab.utils import configclass

from fauna_lab.envs.battery import BatteryModel, BatteryModelCfg
from fauna_lab.envs.physics_backend import resolve_backend_class

# A ``max_total_current`` at or above this is a sentinel for "no global limit": 33 motors
# cannot draw a gigaamp, so the limiting stage can never fire and its inputs need not exist.
CURRENT_LIMIT_DISABLED = 1.0e9

# Floor for the limit/total division. Only reached on envs the ``torch.where`` discards,
# so it changes no selected value -- it exists to keep the discarded lane finite.
_CURRENT_EPS = 1.0e-6


def _physx_impl() -> type:
    from fauna_lab.envs.articulation._current_limited_physx import PhysxCurrentLimitedArticulation  # noqa: PLC0415

    return PhysxCurrentLimitedArticulation


def _newton_impl() -> type:
    from fauna_lab.envs.articulation._current_limited_newton import (  # noqa: PLC0415
        NewtonCurrentLimitedArticulation,
    )

    return NewtonCurrentLimitedArticulation


# The class ``CurrentLimitedArticulation(cfg)`` builds on each backend, as a lazy import. A package
# that extends the model with subclasses of these implementations replaces the entries.
BACKEND_IMPLEMENTATIONS: dict[str, Callable[[], type]] = {"physx": _physx_impl, "newton": _newton_impl}


def _torch(arr):
    """Unwrap an Isaac Lab ``ProxyArray`` to its zero-copy torch view."""
    return arr.torch if hasattr(arr, "torch") else arr


class _CurrentLimitedActuatorCollection(ActuatorCollection):
    """Actuator collection whose ``compute`` also runs the owning articulation's current limiting.

    ``write_data_to_sim`` calls ``compute`` and then submits the collection's effort
    targets, so the limited torques written here are what the backend applies.
    """

    _articulation: CurrentLimitedArticulation

    def compute(self, dt: float = 0.0) -> None:
        self._articulation._compute_current_limited_actuators(super().compute, dt)


class CurrentLimitedArticulation:
    """Backend-independent current-limited actuator model (see module docstring).

    Mixed in ahead of a concrete backend ``Articulation``.
    """

    cfg: CurrentLimitedArticulationCfg

    def __new__(cls, *args, **kwargs):
        if cls is CurrentLimitedArticulation:
            cls = resolve_backend_class(
                physx=BACKEND_IMPLEMENTATIONS["physx"], newton=BACKEND_IMPLEMENTATIONS["newton"]
            )
        return super().__new__(cls)

    def __init__(self, cfg: CurrentLimitedArticulationCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self.max_total_current = self.cfg.max_total_current

    def _initialize_impl(self):
        super()._initialize_impl()
        for actuator in self.actuators.values():
            assert hasattr(actuator, "compute_current")
        self._create_current_limited_buffers()

        self._battery_model: BatteryModel | None = None
        if self._uses_battery_model():
            self._battery_model = BatteryModel(self.cfg.battery_cfg, num_envs=self.num_instances, device=self.device)
            from isaaclab.sim import SimulationContext  # noqa: PLC0415

            self._battery_physics_dt = SimulationContext.instance().get_physics_dt()

            # V-I solve requires DC-motor actuator attributes
            for name, actuator in self.actuators.items():
                for attr in ("_joint_vel", "winding_resistance", "torque_constant", "efficiency", "bus_voltage"):
                    assert hasattr(actuator, attr), (
                        f"Battery V-I solve requires DC-motor actuators; actuator '{name}' missing '{attr}'"
                    )

        # Nothing consumes the estimate, so nothing keeps it up to date. NaN rather than the
        # initial zeros so a consumer that reads it anyway sees that, not a plausible 0 A.
        if not self._tracks_current():
            self._data.current.fill_(float("nan"))

    def reset(self, env_ids: Sequence[int] | None = None, *args, **kwargs):
        # A reset env starts on a full pack, so a long session (an eval suite, a recording)
        # does not drain the published SOC across episodes into the low-battery alerts.
        super().reset(env_ids, *args, **kwargs)
        if getattr(self, "_battery_model", None) is not None:
            self._battery_model.reset(env_ids=env_ids)

    def _uses_battery_model(self) -> bool:
        return self.cfg.battery_cfg is not None

    def _limits_total_current(self) -> bool:
        return self.max_total_current < CURRENT_LIMIT_DISABLED

    def _tracks_current(self) -> bool:
        """Whether ``data.current`` has to be maintained each physics substep.

        Read once per substep, so it stays host-side: three Python predicates, no tensor
        access and no synchronization.
        """
        if self.cfg.track_current is not None:
            return self.cfg.track_current
        return self._battery_model is not None or bool(self._can_bus_masks) or self._limits_total_current()

    def _process_actuators_cfg(self):
        super()._process_actuators_cfg()
        # The backend builds a stock ActuatorCollection with its own control adapter;
        # retyping it (no extra state) routes compute() through the current limiting.
        self.actuators.__class__ = _CurrentLimitedActuatorCollection
        self.actuators._articulation = self

    def _create_current_limited_buffers(self):
        # Per-env battery state [num_envs] (battery_voltage, battery_soc,
        # battery_total_current) is set on the data object each substep when a
        # battery model is configured.
        self._data.current = torch.zeros_like(_torch(self._data.default_joint_pos))

        # Build CAN bus masks for per-bus current limiting
        self._can_bus_masks: list[torch.Tensor] = []
        self._can_bus_limits: list[float] = []
        if self.cfg.can_bus_config is not None:
            joint_names = self._data.joint_names
            num_joints = len(joint_names)
            for _bus_name, (joint_patterns, current_limit) in self.cfg.can_bus_config.items():
                bus_mask = torch.zeros(num_joints, dtype=torch.bool, device=self.device)
                for idx, jname in enumerate(joint_names):
                    for pattern in joint_patterns:
                        if pattern in jname:
                            bus_mask[idx] = True
                            break
                if bus_mask.any():
                    self._can_bus_masks.append(bus_mask)
                    self._can_bus_limits.append(current_limit)

    def _compute_current_limited_actuators(self, compute, dt: float) -> None:
        """Gains, stock per-group actuator compute, then current limiting (one physics substep)."""
        self._compute_gains()
        compute(dt)
        self._apply_current_limits()

    def _compute_gains(self) -> None:
        stiffness = _torch(self._data.joint_stiffness)
        damping = _torch(self._data.joint_damping)
        for actuator in self.actuators.values():
            cfg = actuator.cfg
            # compute_gains only reads the gains for variable-gain actuators; skip the gathers otherwise.
            if hasattr(actuator, "compute_gains") and (
                getattr(cfg, "variable_stiffness", False) or getattr(cfg, "variable_damping", False)
            ):
                actuator.compute_gains(stiffness[:, actuator.joint_indices], damping[:, actuator.joint_indices])

    def _compute_currents(self, applied_torque: torch.Tensor) -> None:
        for actuator in self.actuators.values():
            torque = applied_torque[:, actuator.joint_indices]
            self._data.current[:, actuator.joint_indices] = actuator.compute_current(torque)

    def _solve_voltage_and_currents(self, applied_torque: torch.Tensor) -> None:
        """Solve per-env for battery terminal voltage and update actuator bus_voltage.

        Uses the quadratic:  V² − V_oc_eff·V + A·R0 = 0
        where A = Σ(A_j / η_j) is the voltage-independent current numerator sum
        computed from applied_torque (post-clip actual motor output). All
        quantities are per-env tensors of shape [num_envs].
        """
        bm = self._battery_model
        v_oc = bm.open_circuit_voltage()
        v_oc_eff = v_oc - bm.idle_current * bm.r0  # [num_envs]

        a_total = self._add_current_numerators(torch.zeros_like(v_oc_eff), applied_torque).clamp(min=0.0)

        discriminant = v_oc_eff**2 - 4.0 * a_total * bm.r0
        # disc >= 0: larger root (physical). disc < 0 (demand exceeds pack):
        # fall back to vertex v_oc_eff/2 — lowest V, most conservative current.
        sqrt_disc = torch.sqrt(discriminant.clamp(min=0.0))
        voltage = torch.where(discriminant >= 0.0, (v_oc_eff + sqrt_disc) / 2.0, v_oc_eff / 2.0)

        for actuator in self.actuators.values():
            if hasattr(actuator, "bus_voltage"):
                # [num_envs] -> [num_envs, 1] so compute_current broadcasts over joints.
                actuator.bus_voltage = voltage.unsqueeze(1)

    def _add_current_numerators(self, a_total: torch.Tensor, applied_torque: torch.Tensor) -> torch.Tensor:
        """Add each env's sum of A_j / η_j (see :meth:`_solve_voltage_and_currents`) into ``a_total``."""
        for actuator in self.actuators.values():
            torque = applied_torque[:, actuator.joint_indices]
            numerator = (
                actuator._joint_vel * torque + (torque**2 * actuator.winding_resistance) / actuator.torque_constant**2
            )
            a_total += torch.sum(numerator, dim=1) / actuator.efficiency
        return a_total

    def _apply_current_limits(self) -> None:
        # ── V-I solve + current limiting on applied_torque ──
        # Uses post-clip applied_torque (actual motor output) for current
        # estimation. The V-I solve determines battery terminal voltage
        # simultaneously with total current draw via the quadratic:
        #   V² − V_oc_eff·V + A·R0 = 0
        # After each limiting stage (per-bus, global), we re-solve since
        # reduced torques change total current and thus terminal voltage.
        applied_torque = self.actuators.applied_effort.torch  # zero-copy view, scaled in place
        has_battery = self._battery_model is not None

        # Every stage below serves a consumer of the current estimate. With none configured the
        # block is a per-substep round trip through the power-law model whose result is discarded.
        if not self._tracks_current():
            self.actuators.output_command.effort.torch.copy_(applied_torque)
            return

        if has_battery:
            self._solve_voltage_and_currents(applied_torque)

        # Compute current from the post-clip applied torque
        self._compute_currents(applied_torque)

        # Stage 1: Per-CAN-bus current limiting
        if self._can_bus_masks:
            for bus_mask, bus_limit in zip(self._can_bus_masks, self._can_bus_limits, strict=True):
                bus_current = torch.sum(self._data.current * bus_mask, dim=1)
                positive_current = bus_current > 0.0
                bus_scaling = torch.where(
                    positive_current,
                    torch.clamp(bus_limit / bus_current, max=1.0),
                    torch.ones_like(bus_current),
                )
                scaling_matrix = torch.where(
                    bus_mask,
                    bus_scaling.unsqueeze(1),
                    torch.ones_like(applied_torque),
                )
                applied_torque *= scaling_matrix

            # Re-solve and recompute: bus limiting changed torques
            if has_battery:
                self._solve_voltage_and_currents(applied_torque)
            self._compute_currents(applied_torque)

        # Stage 2: Global total current limiting
        if self._limits_total_current():
            # Branchless: gating on ``overcurrent.any()`` would sync the GPU every substep. Envs within
            # the limit scale by exactly 1.0 and re-derive the same currents and voltage.
            total_current = torch.sum(self._data.current, dim=1)
            overcurrent = total_current > self.max_total_current
            # On CPU the test is a cheap host read, so with no env over the limit the no-op rescale and
            # the re-solve (which reruns the same ops on the same inputs) are skipped.
            if not (self.cfg.cpu_current_limit_shortcut and applied_torque.is_cpu and not bool(overcurrent.any())):
                scaling = torch.where(overcurrent, self.max_total_current / total_current.clamp(min=_CURRENT_EPS), 1.0)
                # Scale only applied_torque; current is recomputed from it below
                # (current is nonlinear in torque, so a linear scale would be wrong).
                applied_torque *= scaling.unsqueeze(1)

                if has_battery:
                    self._solve_voltage_and_currents(applied_torque)
                self._compute_currents(applied_torque)

        # Step battery with final per-env current after all limiting
        if has_battery:
            bm = self._battery_model
            i_motor = torch.sum(self._data.current, dim=1).clamp(min=0.0)  # [num_envs]
            i_total = i_motor + bm.idle_current
            voltage_stepped, soc = bm.step(i_total, self._battery_physics_dt)
            self._data.battery_voltage = voltage_stepped
            self._data.battery_soc = soc
            self._data.battery_total_current = i_total

        # The backend submits the collection's processed effort command.
        self.actuators.output_command.effort.torch.copy_(applied_torque)

    def set_joint_stiffness(
        self,
        target: torch.Tensor,
        joint_ids: Sequence[int] | slice | None = None,
        env_ids: Sequence[int] | None = None,
    ):
        """Set joint stiffness into internal buffers.

        .. note::
            This function does not apply the joint stiffness to the actuators. It only fills the buffers with
            the desired values. To apply the joint stiffness, call the :meth:`write_data_to_sim` function.

        Args:
            target: Joint stiffness. Shape is (len(env_ids), len(joint_ids)).
            joint_ids: The joint indices to set the stiffness for. Defaults to None (all joints).
            env_ids: The environment indices to set the stiffness for. Defaults to None (all environments).
        """
        if env_ids is None:
            env_ids = slice(None)
        if joint_ids is None:
            joint_ids = slice(None)
        # broadcast env_ids for double indexing
        if env_ids != slice(None) and joint_ids != slice(None):
            env_ids = env_ids[:, None]
        _torch(self._data.joint_stiffness)[env_ids, joint_ids] = target

    def set_joint_damping(
        self,
        target: torch.Tensor,
        joint_ids: Sequence[int] | slice | None = None,
        env_ids: Sequence[int] | None = None,
    ):
        """Set joint damping into internal buffers.

        .. note::
            This function does not apply the joint damping to the actuators. It only fills the buffers with
            the desired values. To apply the joint damping, call the :meth:`write_data_to_sim` function.

        Args:
            target: Joint effort damping. Shape is (len(env_ids), len(joint_ids)).
            joint_ids: The joint indices to set the damping for. Defaults to None (all joints).
            env_ids: The environment indices to set the damping for. Defaults to None (all environments).
        """
        if env_ids is None:
            env_ids = slice(None)
        if joint_ids is None:
            joint_ids = slice(None)
        # broadcast env_ids for double indexing
        if env_ids != slice(None) and joint_ids != slice(None):
            env_ids = env_ids[:, None]
        _torch(self._data.joint_damping)[env_ids, joint_ids] = target

    def set_explicit_actuator_stiffness(self, stiffness: torch.Tensor):
        """Set joint stiffness directly on the explicit actuator models.

        Only meaningful for explicit (DC-motor / PD) actuators: writes the
        per-actuator ``stiffness`` attribute that they read when computing
        torque each substep. Implicit actuators ignore this Python attribute
        (their gains live in the solver, set via :meth:`write_joint_stiffness_to_sim`),
        so callers using this on an implicit-actuator articulation will get a
        silent no-op.

        Unlike :meth:`set_joint_stiffness` (which only fills the
        ``joint_stiffness`` buffer), this is the path that actually changes
        the applied torque for explicit actuators, which ignore both the
        ``joint_stiffness`` buffer and the solver-side stiffness set by
        :meth:`write_joint_stiffness_to_sim` unless ``variable_stiffness`` is
        enabled. The write persists until overwritten.

        Args:
            stiffness: Desired stiffness over all envs and joints. Shape is
                (num_envs, num_joints), ordered to match ``data.joint_names``.
        """
        for actuator in self.actuators.values():
            actuator.stiffness[:] = stiffness[:, actuator.joint_indices]


@configclass
class CurrentLimitedArticulationCfg(ArticulationCfg):
    """Configuration parameters for an articulation with current limited actuators."""

    class_type: type = CurrentLimitedArticulation

    battery_cfg: BatteryModelCfg | None = None
    """Optional battery model configuration. When set, the articulation steps an RC2
    battery model each physics substep, feeding estimated terminal voltage back into
    actuator bus_voltage. Battery state is available on the data object."""

    max_total_current: float = 1000000000.0
    """Maximum total current across all motors.

    CurrentLimitedArticulation scales the computed torque across all
    motors such that the total current is at most the max_total_current.

    For training, the recommended strategy is to use a large value so that the policy
    can essentially learn without this constraint. The influence of lower values on
    training is unknown.

    During inference the constraint can be imposed by setting max_total_current in the
    inference config or the articulation config. Reasonable values for inference range
    from 20-80A.
    """

    cpu_current_limit_shortcut: bool = True
    """On CPU, skip the global limit's rescale and re-solve on a substep where no env is over the limit: the
    scale is exactly 1.0 there and the re-solve repeats the last one, so the result is the same bits.
    ``False`` always runs them (for comparison)."""

    track_current: bool | None = None
    """Whether ``data.current`` is recomputed every physics substep.

    ``None`` derives it from the consumers this class knows about: a battery model,
    ``can_bus_config``, or a ``max_total_current`` below ``CURRENT_LIMIT_DISABLED``. Training
    configures none of the three, so the estimate costs one tensor slice plus one power-law
    evaluation per actuator group per substep and is then discarded; deriving it skips that
    work and leaves ``data.current`` filled with NaN, so a read of the unmaintained buffer is
    visible instead of looking like 0 A.

    Set ``True`` for a consumer that reads ``data.current`` without configuring any of the
    three. ``inference.warn_max_current`` is the one in tree: it raises the limit to the
    disabled sentinel and reports overruns instead of scaling torque, so it needs the
    estimate with limiting off.
    """

    can_bus_config: dict[str, tuple[list[str], float]] | None = None
    """Per-CAN-bus current limiting configuration.

    Maps CAN bus names to (joint_name_patterns, current_limit_amps).
    Joint name patterns use substring matching against articulation joint names
    (e.g., "left_hip_pitch" matches "left_hip_pitch_joint").

    When provided, per-bus scaling is applied BEFORE global total current scaling,
    matching the deployment policy wrapper behavior.

    When None (default), only global total current limiting is applied.
    """

    current_estimate_bus_config: dict[str, tuple[list[str], float]] | None = None
    """Per-CAN-bus grouping for the ``expected_current_per_bus`` telemetry estimate.

    Same shape as ``can_bus_config`` (bus name -> (joint_name_patterns,
    current_limit_amps)), but used ONLY to group the DC-motor current estimate
    for telemetry — it never feeds current limiting and is fully decoupled from
    the fixed ``NUM_CAN_BUSES``-wide ``measured_bus_currents`` input. This lets a
    robot report the estimate over its true bus topology without touching the
    6-slot measured/limiting path.

    When None (default), the estimate groups by ``can_bus_config``.
    """

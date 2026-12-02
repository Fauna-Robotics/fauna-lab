# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Empirical bus-current model: the shared formula, fitted coefficients, and SKU map.

The bus-current draw of an actuator is modeled with a power-law electrical-loss
term plus mechanical power and a bus-side efficiency::

    I = (a * |tau|^n  +  tau * omega * eta^(-sign(tau*omega))) / V_bus

The ``a`` / ``n`` coefficients are fit from bench / vendor-curve data and capture
inverter switching, conduction, and current-dependent magnetic losses that a
pure ``I^2 * R`` term misses (the fitted exponent ``n`` is typically > 2). The
efficiency term flips from divisor to multiplier under regeneration
(``tau * omega < 0``), modeling gearbox friction absorbing returned power.

``bus_current`` is written with plain arithmetic operators (``**``, ``abs``,
comparisons) so it runs unchanged on Python scalars, numpy arrays, and torch
tensors, and this package stays dependency-free.
"""

from __future__ import annotations

from dataclasses import dataclass

# Default motor-driver efficiency (0-1) for SKUs without a bench fit.
DEFAULT_EFFICIENCY = 0.9


@dataclass(frozen=True)
class ActuatorParams:
    """Fitted power-law bus-current parameters for a single actuator model.

    Attributes:
        model_name: Actuator identifier (e.g. ``'fit-xl'``).
        a: Electrical-loss coefficient (W / (N*m)**n).
        n: Electrical-loss exponent (dimensionless), typically in [2.0, 2.5].
        eta: Gear-train / bus-side efficiency in (0, 1].
    """

    model_name: str
    a: float
    n: float
    eta: float

    def __post_init__(self) -> None:
        if self.a < 0:
            raise ValueError(f"Loss coefficient 'a' must be non-negative, got {self.a}")
        if self.n < 1.0:
            raise ValueError(f"Loss exponent 'n' must be >= 1.0, got {self.n}")
        if not 0 < self.eta <= 1.0:
            raise ValueError(f"Efficiency 'eta' must be in (0, 1], got {self.eta}")


def bus_current(tau, omega, a, n, eta, v_bus):
    """Power-law bus current at an operating point. Backend-agnostic.

    Implements ``I = (a*|tau|^n + tau*omega * eta^(-sign(tau*omega))) / V_bus``
    using only arithmetic operators, so ``tau`` / ``omega`` (and the
    coefficients) may be Python scalars, numpy arrays, or torch tensors, mixed
    freely as long as their shapes broadcast. Positive current is drawn from the
    bus; negative is regenerated into it.

    Args:
        tau: Output-shaft torque (N*m). Positive = motoring direction.
        omega: Output-shaft speed (rad/s). Positive = motoring direction.
        a, n, eta: Power-law coefficients (scalars or per-element arrays).
        v_bus: DC bus voltage (V).
    """
    mechanical_power = omega * tau
    # eta flips from divisor (motoring) to multiplier (regen). The boolean
    # ``mechanical_power > 0`` acts as 1/0 across all three backends, giving
    # eta_exp = -1 when motoring and +1 when regenerating (or at zero power,
    # where the eta term vanishes anyway).
    eta_exp = 1 - 2 * (mechanical_power > 0)
    electrical_power = a * abs(tau) ** n
    return (electrical_power + mechanical_power * eta**eta_exp) / v_bus


# ── Fitted coefficients ──────────────────────────────────────────────────────
# BENCH_FIT_PARAMS: models fit from bench data. CURVE_FIT_PARAMS: models fit from vendor
# curves.
# fmt: off
BENCH_FIT_PARAMS: dict[str, ActuatorParams] = {
    "fit-l": ActuatorParams(model_name="fit-l", a=0.051246, n=2.3832, eta=0.7938),
    "fit-xl": ActuatorParams(model_name="fit-xl", a=0.039884, n=2.4041, eta=0.7401),
}

CURVE_FIT_PARAMS: dict[str, ActuatorParams] = {
    "fit-xs": ActuatorParams(model_name="fit-xs", a=1.767743, n=2.5000, eta=0.4595),
    "fit-s": ActuatorParams(model_name="fit-s", a=0.477902, n=2.4871, eta=0.6241),
    "fit-m": ActuatorParams(model_name="fit-m", a=0.091745, n=2.5000, eta=0.6332),
}
# fmt: on


def get_params(model_name: str) -> ActuatorParams:
    """Look up fitted parameters by actuator model name (checks both tables).

    Raises:
        KeyError: If the model name is in neither ``BENCH_FIT_PARAMS`` nor ``CURVE_FIT_PARAMS``.
    """
    if model_name in BENCH_FIT_PARAMS:
        return BENCH_FIT_PARAMS[model_name]
    if model_name in CURVE_FIT_PARAMS:
        return CURVE_FIT_PARAMS[model_name]
    available = ", ".join(sorted(list(BENCH_FIT_PARAMS.keys()) + list(CURVE_FIT_PARAMS.keys())))
    raise KeyError(f"Unknown actuator model '{model_name}'. Available: {available}")


def coeffs_for_parallel(base: ActuatorParams, n_motors: int) -> ActuatorParams:
    """Scale single-motor coefficients for ``n_motors`` sharing a joint's load.

    The fit assumes one physical motor carries the full output torque. When
    ``n_motors`` identical actuators drive a joint in parallel, each carries
    ``tau / n_motors`` and the joint's total electrical loss is::

        n_motors * a * |tau / n_motors|^n  =  (a * n_motors**(1 - n)) * |tau|^n

    so the effective coefficient is ``a_eff = a * n_motors**(1 - n)`` with ``n``
    and ``eta`` unchanged. The mechanical-power term is already in joint-output
    terms and does not scale.
    """
    if n_motors < 1:
        raise ValueError(f"n_motors must be >= 1, got {n_motors}")
    a_eff = base.a * n_motors ** (1.0 - base.n)
    return ActuatorParams(model_name=f"{base.model_name} x{n_motors}", a=a_eff, n=base.n, eta=base.eta)


# ── SKU -> coefficients map ──────────────────────────────────────────────────
# Maps the SKU keys of ``MOTOR_PARAMETERS`` to the fitted ``ActuatorParams``
# above (``model_name`` records which fit each came from). The model divides out
# ``V_bus`` explicitly, so a fit applies at any bus voltage.
#   motor-l         -> fit-l   (same motor)
#   motor-xl      -> fit-xl   (mid gear ratio)
#   motor-m  -> fit-m (nearest frame size)
#   motor-s  -> fit-s (nearest frame size)
#   motor-xs  -> fit-xs (same motor)
_SKU_TO_FIT: dict[str, str] = {
    "motor-l": "fit-l",
    "motor-xl": "fit-xl",
    "motor-m": "fit-m",
    "motor-s": "fit-s",
    "motor-xs": "fit-xs",
}

CURRENT_MODEL_COEFFS: dict[str, ActuatorParams] = {sku: get_params(fit) for sku, fit in _SKU_TO_FIT.items()}

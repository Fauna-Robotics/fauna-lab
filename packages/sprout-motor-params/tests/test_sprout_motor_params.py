# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Invariants for the Sprout motor tables and the bus-current model."""

from __future__ import annotations

import math

import pytest

from sprout_motor_params import (
    BENCH_FIT_PARAMS,
    CURRENT_MODEL_COEFFS,
    CURVE_FIT_PARAMS,
    MOTOR_PARAMETERS,
    ActuatorParams,
    bus_current,
    coeffs_for_parallel,
    get_params,
)


def test_every_motor_has_a_fit():
    assert set(CURRENT_MODEL_COEFFS) == set(MOTOR_PARAMETERS)


def test_motor_params_have_required_keys():
    required = {"torque_constant", "winding_resistance"}
    for motor, params in MOTOR_PARAMETERS.items():
        missing = required - set(params)
        assert not missing, f"Motor '{motor}' missing required keys: {missing}"


def test_fitted_coeffs_in_valid_ranges():
    for name, c in {**BENCH_FIT_PARAMS, **CURVE_FIT_PARAMS}.items():
        assert c.a >= 0, f"{name}: a must be >= 0"
        assert c.n >= 1.0, f"{name}: n must be >= 1"
        assert 0 < c.eta <= 1.0, f"{name}: eta must be in (0, 1]"


@pytest.mark.parametrize(
    "bad",
    [
        dict(a=-0.1, n=2.0, eta=0.8),
        dict(a=0.1, n=0.5, eta=0.8),
        dict(a=0.1, n=2.0, eta=0.0),
        dict(a=0.1, n=2.0, eta=1.5),
    ],
)
def test_actuator_params_validates(bad):
    with pytest.raises(ValueError):
        ActuatorParams(model_name="bad", **bad)


def test_get_params_unknown_model():
    with pytest.raises(KeyError):
        get_params("not-a-motor")


def test_parallel_scaling():
    base = CURRENT_MODEL_COEFFS["motor-xl"]
    doubled = coeffs_for_parallel(base, 2)
    assert math.isclose(doubled.a, base.a * 2 ** (1 - base.n), rel_tol=1e-12)
    assert (doubled.n, doubled.eta) == (base.n, base.eta)


def test_bus_current_regen_draws_less():
    c = CURRENT_MODEL_COEFFS["motor-xl"]
    v = MOTOR_PARAMETERS["motor-xl"]["bus_voltage"]
    motoring = bus_current(10.0, 3.0, c.a, c.n, c.eta, v)
    regen = bus_current(10.0, -3.0, c.a, c.n, c.eta, v)
    assert motoring > 0 and regen < motoring


def test_no_fit_placeholder_is_pure_mechanical():
    assert math.isclose(bus_current(10.0, 2.0, 0.0, 1.0, 1.0, 48.0), 20.0 / 48.0)

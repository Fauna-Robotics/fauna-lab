# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavioral tests for fauna_lab.envs.config_overrides.apply_overrides."""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from fauna_lab.envs.config_overrides import (
    ConfigOverrideError,
    TypeMismatchError,
    apply_overrides,
    coerce,
)


@dataclass
class _Inner:
    weight: float = 1.0
    name: str = "x"


@dataclass
class _Outer:
    inner: _Inner = field(default_factory=_Inner)
    scale: float = 0.5


def test_sets_nested_attribute_on_dataclass():
    cfg = _Outer()
    apply_overrides(cfg, {"inner.weight": 2.5})
    assert cfg.inner.weight == 2.5
    # Sibling fields untouched.
    assert cfg.inner.name == "x"
    assert cfg.scale == 0.5


@dataclass
class _EventTerm:
    params: dict = field(default_factory=lambda: {"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}})


@dataclass
class _Events:
    push_robot: _EventTerm = field(default_factory=_EventTerm)


@dataclass
class _Item:
    value: float = 0.0


@dataclass
class _ListHolder:
    items: list = field(default_factory=lambda: [_Item(value=1.0), _Item(value=2.0)])


def test_rejects_type_mismatch_against_existing_value():
    cfg = _Outer()
    with pytest.raises(ConfigOverrideError) as exc:
        apply_overrides(cfg, {"inner.weight": "not-a-number"})
    assert exc.value.path == "inner.weight"
    assert "type" in exc.value.reason.lower()
    assert cfg.inner.weight == 1.0  # Unchanged.


def test_missing_intermediate_attribute_raises_with_full_path():
    cfg = _Outer()
    with pytest.raises(ConfigOverrideError) as exc:
        apply_overrides(cfg, {"inner.does_not_exist.weight": 1.0})
    assert exc.value.path == "inner.does_not_exist.weight"
    assert "does_not_exist" in exc.value.reason


def test_refuses_to_create_new_leaf_attribute():
    cfg = _Outer()
    with pytest.raises(ConfigOverrideError) as exc:
        apply_overrides(cfg, {"inner.brand_new_field": 1.0})
    assert exc.value.path == "inner.brand_new_field"
    assert "new attribute" in exc.value.reason or "brand_new_field" in exc.value.reason


def test_applies_multiple_overrides():
    cfg = _Outer()
    apply_overrides(cfg, {"inner.weight": 2.5, "scale": 3.0, "inner.name": "y"})
    assert cfg.inner.weight == 2.5
    assert cfg.scale == 3.0
    assert cfg.inner.name == "y"


def test_widens_int_to_float_field():
    cfg = _Outer()
    apply_overrides(cfg, {"inner.weight": 5})
    assert cfg.inner.weight == 5.0
    # Coerced to float so downstream consumers doing dtype-sensitive work see a float.
    assert type(cfg.inner.weight) is float


def test_bool_is_rejected_for_float_field_not_coerced():
    # Guard: bool is a subclass of int, but a sweep that assigns True to a float field
    # almost certainly indicates a YAML mistake, not numeric widening.
    cfg = _Outer()
    with pytest.raises(ConfigOverrideError) as exc:
        apply_overrides(cfg, {"inner.weight": True})
    assert "type" in exc.value.reason.lower()
    assert cfg.inner.weight == 1.0  # Unchanged.


def test_supports_list_index_in_path():
    cfg = _ListHolder()
    apply_overrides(cfg, {"items[1].value": 9.5})
    assert cfg.items[1].value == 9.5
    assert cfg.items[0].value == 1.0


def test_traverses_dict_keys_uniformly_with_attrs():
    cfg = _Events()
    apply_overrides(cfg, {"push_robot.params.velocity_range.x": (-1.0, 1.0)})
    assert cfg.push_robot.params["velocity_range"]["x"] == (-1.0, 1.0)
    # Sibling key untouched.
    assert cfg.push_robot.params["velocity_range"]["y"] == (-0.5, 0.5)


def test_list_coerces_to_tuple_field():
    # YAML can't express tuples, but sweep targets (pose_range, velocity_range, etc.)
    # are tuple-typed. A YAML list of the right length must reach the tuple field.
    cfg = _Events()
    apply_overrides(cfg, {"push_robot.params.velocity_range.x": [-1.0, 1.0]})
    assert cfg.push_robot.params["velocity_range"]["x"] == (-1.0, 1.0)
    assert type(cfg.push_robot.params["velocity_range"]["x"]) is tuple


def test_list_to_tuple_length_mismatch_rejected():
    cfg = _Events()
    with pytest.raises(ConfigOverrideError, match="length"):
        apply_overrides(cfg, {"push_robot.params.velocity_range.x": [-1.0, 0.0, 1.0]})
    # Unchanged.
    assert cfg.push_robot.params["velocity_range"]["x"] == (-0.5, 0.5)


class TestCoerce:
    def test_same_type_passes_through(self):
        assert coerce(1.0, 2.0) == 2.0
        assert coerce("a", "b") == "b"

    def test_widens_int_to_float(self):
        out = coerce(1.0, 5)
        assert out == 5.0
        assert type(out) is float

    def test_bool_not_coerced_to_float(self):
        with pytest.raises(TypeMismatchError, match="type mismatch"):
            coerce(1.0, True)

    def test_list_to_tuple_length_matched(self):
        out = coerce((1.0, 2.0), [-1.0, 1.0])
        assert out == (-1.0, 1.0)
        assert type(out) is tuple

    def test_list_to_tuple_length_mismatch(self):
        with pytest.raises(TypeMismatchError, match="length"):
            coerce((1.0, 2.0), [-1.0, 0.0, 1.0])

    def test_none_accepts_anything(self):
        assert coerce(None, 42) == 42
        assert coerce(None, "x") == "x"

    def test_unrelated_types_rejected(self):
        with pytest.raises(TypeMismatchError, match="type mismatch"):
            coerce(1.0, "not-a-number")

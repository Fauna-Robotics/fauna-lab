# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Device constants: one tensor per value, the same as ``torch.tensor`` of it."""

from __future__ import annotations

import pytest
import torch

from fauna_lab.envs.utils.device_constants import device_constant


@pytest.mark.parametrize(
    ("values", "dtype"),
    [
        (0.0, torch.float32),
        (0.5, torch.bool),
        ((1, 2), None),
        ((1.0, 2.0), None),
        ((True, False), None),
        (((0.0, -1.0), (1.0, 0.0)), None),
        ([0.299, 0.587, 0.114], torch.float16),
        ((-0.0, 0.0), None),
    ],
)
def test_the_tensor_of_the_values(values, dtype):
    out = device_constant(values, "cpu", dtype)
    expected = torch.tensor(values, device="cpu", dtype=dtype)
    assert out.dtype == expected.dtype and out.shape == expected.shape
    assert torch.equal(out, expected)
    assert torch.equal(torch.signbit(out.float()), torch.signbit(expected.float()))
    assert device_constant(values, "cpu", dtype) is out


def test_any_sequence_of_numbers():
    class Values(list):
        __hash__ = None

    out = device_constant(Values([1.0, -2.0]), "cpu")
    assert torch.equal(out, torch.tensor([1.0, -2.0]))
    assert device_constant([1.0, -2.0], "cpu") is out


def test_equal_comparing_values_of_other_types_get_their_own_tensor():
    assert device_constant((1, 2), "cpu").dtype == torch.int64
    assert device_constant((1.0, 2.0), "cpu").dtype == torch.float32
    assert device_constant((True, False), "cpu").dtype == torch.bool
    assert torch.signbit(device_constant(-0.0, "cpu")) and not torch.signbit(device_constant(0.0, "cpu"))

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""The lag range a reset redraws a :class:`CaptureSafeDelayBuffer`'s lags from."""

from __future__ import annotations

import torch

from fauna_lab.envs.utils.capture_safe_delay_buffer import CaptureSafeDelayBuffer


def test_the_configured_range_holds_whatever_lags_are_set():
    buffer = CaptureSafeDelayBuffer(2, 4, device="cpu", lag_range=(1, 2))
    buffer.set_time_lag(torch.ones(4, dtype=torch.int))
    assert buffer.lag_range == (1, 2)
    assert (buffer.min_time_lag, buffer.max_time_lag) == (1, 1)


def test_without_a_configured_range_it_is_the_set_lags_min_and_max():
    buffer = CaptureSafeDelayBuffer(3, 4, device="cpu")
    buffer.set_time_lag(torch.tensor([1, 3, 2, 1], dtype=torch.int))
    assert buffer.lag_range == (1, 3)

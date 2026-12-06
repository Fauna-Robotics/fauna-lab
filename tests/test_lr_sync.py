# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""``fauna_lab.rl.lr_sync``: an algorithm's learning rate and its optimizer's param groups move together."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from fauna_lab.rl.lr_sync import follow_learning_rate, set_optimizer_lr


def _holder(lr=1.0e-3):
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1)), torch.nn.Parameter(torch.zeros(1))], lr=lr)
    optimizer.add_param_group({"params": [torch.nn.Parameter(torch.zeros(1))], "lr": lr})
    return SimpleNamespace(learning_rate=lr, optimizer=optimizer)


def test_every_param_group_takes_the_rate():
    holder = _holder()
    follow_learning_rate(holder, 1.0e-4)
    assert holder.learning_rate == 1.0e-4
    assert [group["lr"] for group in holder.optimizer.param_groups] == [1.0e-4, 1.0e-4]


def test_a_tensor_rate_is_filled_in_place():
    holder = _holder()
    shared = torch.tensor(1.0e-3)
    for group in holder.optimizer.param_groups:
        group["lr"] = shared
    set_optimizer_lr(holder.optimizer, 1.0e-4)
    assert all(group["lr"] is shared for group in holder.optimizer.param_groups)
    assert shared.item() == pytest.approx(1.0e-4)

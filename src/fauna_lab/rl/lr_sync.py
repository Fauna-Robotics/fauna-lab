# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch


def set_optimizer_lr(optimizer: torch.optim.Optimizer, lr) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def follow_learning_rate(holder, lr) -> None:
    """Give `holder` (with `learning_rate` and `optimizer`) the rate `lr`; `None` keeps the current one."""
    if lr is None:
        return
    holder.learning_rate = lr
    set_optimizer_lr(holder.optimizer, lr)

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Gaussian random walk that perturbs joints (the uncontrolled joints of the compliant action terms,
``CompliantJointPositionAction``), as one pure step."""

from __future__ import annotations

import torch
from torch import Tensor


def walk_step(
    walk: Tensor, mean: Tensor, scale: Tensor, lo: Tensor, hi: Tensor, noise: Tensor
) -> tuple[Tensor, Tensor]:
    """One step of the walk ρ [..., J] in its range [``lo``, ``hi``]: ``(clamp(ρ', lo, hi), out)``, with ρ' = ρ + (σ n +
    μ) for ``noise`` n ~ N(0, 1) and ``out`` where ρ' reached an end of the range, where the caller turns the mean
    (μ ← -μ). Every argument broadcasts against ``walk``."""
    step = walk + (scale * noise + mean)
    out = (step <= lo) | (step >= hi)
    return torch.clamp(step, lo, hi), out

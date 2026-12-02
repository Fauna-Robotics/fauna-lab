# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Custom EmpiricalNormalization variants used by the training runners.

Colocated here so readers don't have to hunt across modules for analogous
classes:

- ``UpdatingEmpiricalNormalization`` is rsl_rl's ``EmpiricalNormalization`` learning its statistics
  from every batch it normalizes in train mode. rsl_rl 3.x's ``forward()`` only applies them (they
  are learned through a separate ``update()``), and the runners normalize through ``forward()``.
- ``PartialEmpiricalNormalization`` preserves raw values at specified indices
  (used by residual policies so the high-level policy learns a delta over raw
  low-level actions).
- ``AdaptiveEmpiricalNormalization`` keeps updating after the Welford phase via
  a fixed-rate EMA so statistics can track non-stationary distributions (e.g.
  terrain curriculum, stage transitions).
- ``PartialAdaptiveEmpiricalNormalization`` combines both behaviors.
"""

from __future__ import annotations

import torch
from torch import nn

FREEZE_UNLEARNED_WARNING = (
    "%s normalizer in %s never learned (count 0), so it stays at mean 0 / std 1, as the policy trained "
    "behind it; set freeze_unlearned_obs_norm=False in the runner cfg to let it learn"
)

# UpdatingEmpiricalNormalization and PartialEmpiricalNormalization subclass rsl_rl's
# EmpiricalNormalization, but the adaptive tests in this repo run without rsl_rl / Isaac Lab
# installed. Guard the import so module load doesn't fail in that environment; production code
# always has rsl_rl.
try:
    from rsl_rl.modules.normalization import EmpiricalNormalization

    class UpdatingEmpiricalNormalization(EmpiricalNormalization):
        """rsl_rl's EmpiricalNormalization, updating its statistics on each forward() in train mode."""

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.training:
                self.update(x)
            return super().forward(x)

        @torch.jit.unused
        def update(self, x: torch.Tensor) -> None:
            """rsl_rl's update, read nowhere on the host so a CUDA graph can capture it.

            Learning stops once ``count`` reaches ``until``, gated on the device; ``until`` <= 0 (a frozen
            normalizer) skips it outright. The buffers are updated in place: under torch.inference_mode()
            (the rollout) a rebound ``_std`` would be an inference tensor, which a later load_state_dict
            outside it cannot copy into.
            """
            if not self.training or (self.until is not None and self.until <= 0):
                return
            added = x.shape[0] if self.until is None else x.shape[0] * (self.count < self.until)
            self.count += added
            rate = added / self.count.clamp(min=1)
            var_x = torch.var(x, dim=0, unbiased=False, keepdim=True)
            mean_x = torch.mean(x, dim=0, keepdim=True)
            delta_mean = mean_x - self._mean
            self._mean += rate * delta_mean
            self._var += rate * (var_x - self._var + delta_mean * (mean_x - self._mean))
            torch.sqrt(self._var, out=self._std)

    class PartialEmpiricalNormalization(UpdatingEmpiricalNormalization):
        """EmpiricalNormalization that preserves raw values at specified indices.

        Used by residual policies to keep low-level policy actions un-normalized,
        so the high-level policy learns a delta over raw actions rather than
        normalized ones.
        """

        def __init__(self, shape: int | tuple[int, ...] | list[int], skip_inds: torch.Tensor, **kwargs) -> None:
            super().__init__(shape, **kwargs)
            self.register_buffer("_skip_inds", skip_inds)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            result = super().forward(x)
            result[:, self._skip_inds] = x[:, self._skip_inds]
            return result

        def load_state_dict(self, state_dict, strict=True, **kwargs):
            # Handle loading from regular EmpiricalNormalization checkpoints
            # that don't contain _skip_inds.
            if "_skip_inds" not in state_dict:
                state_dict = dict(state_dict)
                state_dict["_skip_inds"] = self._skip_inds
            super().load_state_dict(state_dict, strict=strict, **kwargs)
except ImportError:  # pragma: no cover - test-only path without rsl_rl installed
    EmpiricalNormalization = UpdatingEmpiricalNormalization = PartialEmpiricalNormalization = None


class AdaptiveEmpiricalNormalization(nn.Module):
    """Normalize mean and variance of values based on empirical values.

    Uses Welford's online algorithm, clamped to a fixed-rate exponential
    moving average via ``max(count_x / count, min_rate)``.  Welford dominates
    early (the sample weight is larger than ``min_rate``), then EMA takes over
    once ``count > count_x / min_rate`` — the crossover is implicit.

    Args:
        shape: Shape of input values (excluding batch axis).
        eps: Small constant added to std for numerical stability.
        min_rate: Lower bound on the update rate — controls how quickly
            statistics adapt to distribution changes after the Welford phase.
            Effective half-life is ``~ln(2) / min_rate`` update calls.
    """

    def __init__(
        self,
        shape: int | tuple[int, ...] | list[int],
        eps: float = 1e-2,
        min_rate: float = 1e-4,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.min_rate = min_rate
        self.register_buffer("_mean", torch.zeros(shape).unsqueeze(0))
        self.register_buffer("_var", torch.ones(shape).unsqueeze(0))
        self.register_buffer("_std", torch.ones(shape).unsqueeze(0))
        self.register_buffer("count", torch.tensor(0, dtype=torch.long))
        # Learning stops once count reaches it, as in rsl_rl's EmpiricalNormalization; not saved.
        self.until: int | None = None

    @property
    def mean(self) -> torch.Tensor:
        return self._mean.squeeze(0).clone()

    @property
    def std(self) -> torch.Tensor:
        return self._std.squeeze(0).clone()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize *x*, updating running statistics first when in train mode.

        The same contract as ``UpdatingEmpiricalNormalization``, so callers treat
        both interchangeably with a single ``normalizer(x)`` call.
        """
        if self.training:
            self.update(x)
        return (x - self._mean) / (self._std + self.eps)

    @torch.jit.unused
    def update(self, x: torch.Tensor) -> None:
        """Update running statistics from a batch *x* (no-op in eval mode)."""
        if not self.training or (self.until is not None and self.until <= 0):
            return
        count_x = x.shape[0]
        # On the device (no host read of ``count``), in float64 like a Python float, then rounded
        # to the statistics' dtype as a Python scalar operand would be. Past ``until`` the rate is 0.
        active = None if self.until is None else self.count < self.until
        self.count += count_x if active is None else count_x * active
        rate = torch.clamp(count_x / self.count.to(torch.float64), min=self.min_rate)
        if active is not None:
            rate = rate * active
        rate = rate.to(self._mean.dtype)
        var_x = torch.var(x, dim=0, unbiased=False, keepdim=True)
        mean_x = torch.mean(x, dim=0, keepdim=True)
        delta_mean = mean_x - self._mean
        self._mean += rate * delta_mean
        self._var += rate * (var_x - self._var + delta_mean * (mean_x - self._mean))
        torch.sqrt(self._var, out=self._std)

    @torch.jit.unused
    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        """De-normalize values based on current statistics."""
        return y * (self._std + self.eps) + self._mean


class PartialAdaptiveEmpiricalNormalization(AdaptiveEmpiricalNormalization):
    """AdaptiveEmpiricalNormalization that preserves raw values at specified indices.

    Used by residual policies to keep low-level policy actions un-normalized,
    so the high-level policy learns a delta over raw actions rather than
    normalized ones.
    """

    def __init__(self, shape: int | tuple[int, ...] | list[int], skip_inds: torch.Tensor, **kwargs) -> None:
        super().__init__(shape, **kwargs)
        self.register_buffer("_skip_inds", skip_inds)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = super().forward(x)
        result[:, self._skip_inds] = x[:, self._skip_inds]
        return result

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        if "_skip_inds" not in state_dict:
            state_dict = dict(state_dict)
            state_dict["_skip_inds"] = self._skip_inds
        super().load_state_dict(state_dict, strict=strict, **kwargs)


def freeze_if_never_updated(normalizer: nn.Module) -> bool:
    """Freeze a loaded empirical normalizer that never learned (count 0); True if frozen.

    Its policy trained behind it at mean 0 / std 1, i.e. on ``x / (1 + eps)``; learning statistics on
    resume would hand that policy a different input distribution. Covers rsl_rl ``EmpiricalNormalization``
    and the adaptive normalizer, which learns from its first batch and so is at count 0 only when loaded
    from a plain one; BatchNorm and identity normalizers are left alone. ``until`` isn't saved, so the
    freeze is re-derived from ``count == 0`` on each load.
    """
    empirical = (
        (AdaptiveEmpiricalNormalization,)
        if EmpiricalNormalization is None
        else (
            EmpiricalNormalization,
            AdaptiveEmpiricalNormalization,
        )
    )
    if not isinstance(normalizer, empirical):
        return False
    if int(normalizer.count) != 0:
        return False
    normalizer.until = 0
    return True


def freeze_unlearned_pair(
    obs_normalizer: nn.Module, critic_obs_normalizer: nn.Module, *, critic_used: bool
) -> list[str]:
    """Freeze whichever of a loaded runner's two normalizers never learned; the ones worth a warning.

    ``critic_used``: the env has a critic observation group. Without one the critic normalizer is never
    applied, so freezing it changes nothing and needs no warning.
    """
    names = []
    if freeze_if_never_updated(obs_normalizer):
        names.append("obs")
    if freeze_if_never_updated(critic_obs_normalizer) and critic_used:
        names.append("critic obs")
    return names


def make_obs_normalizer(
    num_obs: int,
    skip_inds: torch.Tensor | None,
    adaptive_min_rate: float | None,
    device,
) -> nn.Module:
    """Build the observation normalizer selected by the runner cfg and actor-critic.

    adaptive_min_rate | skip_inds | class
    ------------------|-----------|-----------------------------------------
    set               | set       | PartialAdaptiveEmpiricalNormalization
    set               | None      | AdaptiveEmpiricalNormalization
    None              | set       | PartialEmpiricalNormalization  (until=1e8)
    None              | None      | UpdatingEmpiricalNormalization (until=1e8)

    Every class learns its statistics on forward() in train mode; eval() freezes them. Shared by
    the trainer and by frozen-policy loading, so a saved state dict always loads back into the
    class that wrote it.
    """
    if UpdatingEmpiricalNormalization is None and adaptive_min_rate is None:
        raise RuntimeError("make_obs_normalizer: the non-adaptive normalizers need rsl_rl, which isn't installed")
    if adaptive_min_rate is not None:
        if skip_inds is not None:
            normalizer = PartialAdaptiveEmpiricalNormalization(
                shape=[num_obs], skip_inds=skip_inds, min_rate=adaptive_min_rate
            )
        else:
            normalizer = AdaptiveEmpiricalNormalization(shape=[num_obs], min_rate=adaptive_min_rate)
    else:
        if skip_inds is not None:
            normalizer = PartialEmpiricalNormalization(shape=[num_obs], skip_inds=skip_inds, until=1.0e8)
        else:
            normalizer = UpdatingEmpiricalNormalization(shape=[num_obs], until=1.0e8)
    return normalizer.to(device)

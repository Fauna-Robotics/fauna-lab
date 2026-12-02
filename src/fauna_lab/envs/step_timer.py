# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Wall-clock time per phase of an env step, measured around the step's own manager calls.

:class:`StepTimer` replaces the methods a step calls (``action_manager.process_action``,
``reward_manager.compute``, ...) with wrappers that synchronize the device and read the clock
around them, then runs the env's ordinary step. The step being timed is therefore the step that
trains: the timer adds device syncs, never a different order of operations.

Only the outermost wrapped call is timed, so a nested one (the reset events inside
``_reset_idx``) counts towards its caller. Outside :meth:`StepTimer.step` the wrappers call
straight through. ``sim`` is the rest of the step: physics, rendering, scene updates and the
Python between the timed calls.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import torch

SIM = "sim"


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class StepTimer:
    """Accumulates per-phase step times and prints their averages every ``interval`` steps."""

    def __init__(self, interval: int, report: Callable[[str], None] = print):
        self.interval = interval
        self.totals: dict[str, float] = {SIM: 0.0}
        self.sub_totals: dict[str, dict[str, float]] = {}
        self.count = 0
        self._report = report
        self._active = False
        self._depth = 0
        self._step_timed = 0.0

    def wrap(self, phase: str, owner: Any, method: str, label: str | None = None) -> None:
        """Time ``owner.method`` as ``phase``; ``label`` also breaks the phase down by call site."""
        fn = getattr(owner, method)
        self.totals.setdefault(phase, 0.0)
        if label is not None:
            self.sub_totals.setdefault(phase, {})[label] = 0.0

        def timed(*args, **kwargs):
            if not self._active or self._depth:
                return fn(*args, **kwargs)
            self._depth += 1
            _sync()
            t0 = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                _sync()
                dt = time.perf_counter() - t0
                self._depth -= 1
                self.totals[phase] += dt
                self._step_timed += dt
                if label is not None:
                    self.sub_totals[phase][label] += dt

        setattr(owner, method, timed)

    def step(self, step_fn: Callable[[torch.Tensor], Any], action: torch.Tensor) -> Any:
        """Run ``step_fn(action)`` with the wrappers live and add its phase times."""
        self._step_timed = 0.0
        _sync()
        t0 = time.perf_counter()
        self._active = True
        try:
            out = step_fn(action)
        finally:
            self._active = False
        _sync()
        self.totals[SIM] += time.perf_counter() - t0 - self._step_timed
        self.count += 1
        if self.count % self.interval == 0:
            self._report(self.format_report())
        return out

    def format_report(self) -> str:
        n = max(self.count, 1)
        total = sum(self.totals.values())
        lines = [f"\n=== Step Timing (avg over {self.count} steps, ms) ==="]
        for phase, t in self.totals.items():
            pct = 100 * t / total if total > 0 else 0.0
            lines.append(f"  {phase:14s} {1000 * t / n:7.2f}  ({pct:5.1f}%)")
        lines.append(f"  {'TOTAL':14s} {1000 * total / n:7.2f}")
        for phase, subs in self.sub_totals.items():
            lines.append(f"\n  {phase.capitalize()} breakdown:")
            phase_total = self.totals[phase]
            for label, t in sorted(subs.items(), key=lambda item: -item[1]):
                pct = 100 * t / phase_total if phase_total > 0 else 0.0
                lines.append(f"    {label:20s} {1000 * t / n:7.2f}  ({pct:5.1f}%)")
        return "\n".join(lines)

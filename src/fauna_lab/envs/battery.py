# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""RC2 equivalent circuit battery pack model for simulation."""

import math
from dataclasses import MISSING
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from isaaclab.utils import configclass


@configclass
class BatteryModelCfg:
    """Configuration for an RC2 equivalent circuit battery pack model.

    Pack-level parameters (resistances, capacitances, capacity) should be
    pre-scaled for the pack topology (e.g. 13s2p). The OCV CSV remains
    cell-level; n_series is applied at runtime to scale voltage.
    """

    r0: float = MISSING
    """Pack-level series resistance in ohms."""

    r1: float = MISSING
    """Pack-level fast RC branch resistance in ohms."""

    c1: float = MISSING
    """Pack-level fast RC branch capacitance in farads."""

    r2: float = MISSING
    """Pack-level slow RC branch resistance in ohms."""

    c2: float = MISSING
    """Pack-level slow RC branch capacitance in farads."""

    capacity_ah: float = MISSING
    """Pack capacity in amp-hours."""

    ocv_csv_path: str = MISSING
    """Path to cell-level OCV-SOC lookup table CSV (columns: time, OCV, SOC, disCapacity)."""

    eta: float = 1.0
    """Coulombic efficiency."""

    n_series: int = 1
    """Number of series cells. OCV table values are multiplied by this."""

    initial_soc: float = 1.0
    """Initial state of charge (0.0 to 1.0)."""

    idle_current: float = 0.0
    """Constant idle current draw in amps (e.g. compute board + peripherals)."""


class BatteryModel:
    """RC2 equivalent circuit battery pack model.

    Computes pack terminal voltage and SOC from total current draw using
    a 2-RC-branch equivalent circuit with OCV-SOC lookup table.
    """

    def __init__(self, cfg: BatteryModelCfg, num_envs: int = 1, device: str = "cpu"):
        self.cfg = cfg
        self.r0 = cfg.r0
        self.r1 = cfg.r1
        self.c1 = cfg.c1
        self.r2 = cfg.r2
        self.c2 = cfg.c2
        self.capacity_ah = cfg.capacity_ah
        self.eta = cfg.eta
        self.n_series = cfg.n_series
        self.idle_current = cfg.idle_current
        self._default_initial_soc = cfg.initial_soc
        self.num_envs = num_envs
        self.device = device

        self.tau1 = self.r1 * self.c1
        self.tau2 = self.r2 * self.c2

        ocv_csv_path = Path(cfg.ocv_csv_path)
        df = pd.read_csv(ocv_csv_path)
        # CSV stores SOC with a negative sign convention (socSign=-1); negate it.
        ocv_soc = -df["SOC"].to_numpy()
        ocv_voltage = df["OCV"].to_numpy()
        # searchsorted below requires SOC ascending.
        sort_idx = np.argsort(ocv_soc)
        # Keep the OCV table on-device so per-env state stays on the GPU.
        self._ocv_soc = torch.as_tensor(ocv_soc[sort_idx], dtype=torch.float32, device=device)
        self._ocv_voltage = torch.as_tensor(ocv_voltage[sort_idx], dtype=torch.float32, device=device)

        self.reset()

    def reset(self, initial_soc: float | None = None, env_ids=None):
        """Reset the model state of ``env_ids`` (all envs when ``None``) to a fresh pack."""
        soc = initial_soc if initial_soc is not None else self._default_initial_soc
        self._open_circuit = None
        if env_ids is None or (isinstance(env_ids, slice) and env_ids == slice(None)):
            self.soc = torch.full((self.num_envs,), soc, dtype=torch.float32, device=self.device)
            self.ir1 = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
            self.ir2 = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
            return
        self.soc[env_ids] = soc
        self.ir1[env_ids] = 0.0
        self.ir2[env_ids] = 0.0

    def _lookup_ocv(self, soc: torch.Tensor) -> torch.Tensor:
        """Interpolate cell-level OCV from per-env SOC, scaled to pack level.

        torch has no built-in interp, so do it manually against the sorted
        ``(soc, voltage)`` table: clamp to range, find the bucket per env,
        and lerp within it.
        """
        idx = torch.searchsorted(self._ocv_soc, soc.clamp(self._ocv_soc[0], self._ocv_soc[-1]))
        idx = idx.clamp(1, self._ocv_soc.numel() - 1)
        s0 = self._ocv_soc[idx - 1]
        s1 = self._ocv_soc[idx]
        v0 = self._ocv_voltage[idx - 1]
        v1 = self._ocv_voltage[idx]
        frac = torch.where(s1 > s0, (soc - s0) / (s1 - s0), torch.zeros_like(soc))
        cell_ocv = v0 + frac * (v1 - v0)
        return cell_ocv * self.n_series

    def step(self, current: torch.Tensor, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance one timestep for all envs.

        Args:
            current: Per-env total pack current in amps, shape ``[num_envs]``
                (positive = discharge).
            dt: Timestep in seconds.

        Returns:
            (terminal_voltage, soc), each shape ``[num_envs]``.
        """
        # Update SOC via Coulomb counting
        self.soc = self.soc - current * dt * self.eta / (self.capacity_ah * 3600)
        self.soc = self.soc.clamp(0.0, 1.0)

        # Update RC branch currents (exponential decay toward load current)
        fk1 = math.exp(-dt / self.tau1)
        fk2 = math.exp(-dt / self.tau2)
        self.ir1 = fk1 * self.ir1 + (1 - fk1) * current
        self.ir2 = fk2 * self.ir2 + (1 - fk2) * current

        ocv = self._lookup_ocv(self.soc)
        vc1 = self.ir1 * self.r1
        vc2 = self.ir2 * self.r2
        v_open = ocv - vc1 - vc2
        v_terminal = v_open - current * self.r0
        self._open_circuit = (self.soc, self.ir1, self.ir2, v_open)

        return v_terminal, self.soc

    def open_circuit_voltage(self) -> torch.Tensor:
        """``lookup_ocv(soc) - ir1 * r1 - ir2 * r2`` for the current state, per env.

        ``step`` computes exactly this on its way to the terminal voltage; it is reused while ``soc`` /
        ``ir1`` / ``ir2`` are still the tensors that step left (a reset or a rebinding drops it).
        """
        cached = self._open_circuit
        if cached is not None and cached[0] is self.soc and cached[1] is self.ir1 and cached[2] is self.ir2:
            return cached[3]
        return self._lookup_ocv(self.soc) - self.ir1 * self.r1 - self.ir2 * self.r2

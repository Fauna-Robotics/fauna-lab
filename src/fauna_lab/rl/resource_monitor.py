# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""System resource monitoring utilities for training diagnostics.

Provides functions to monitor GPU memory, CPU usage, and RAM consumption
and log them to TensorBoard for diagnosing memory leaks during training.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING

import psutil
import torch

if TYPE_CHECKING:
    from torch.utils.tensorboard import SummaryWriter

_GIB = 1024**3


@dataclass
class SystemResources:
    """Container for system resource measurements."""

    gpu_memory_allocated_gb: float
    gpu_memory_reserved_gb: float
    gpu_memory_max_allocated_gb: float

    cpu_percent: float

    ram_used_gb: float
    ram_available_gb: float
    ram_percent: float

    # This process's resident memory, and the GPU memory every process holds: CUDA contexts and the allocations
    # outside PyTorch's allocator (PhysX's) included.
    process_rss_gb: float = 0.0
    gpu_memory_used_gb: float = 0.0


def process_rss_gb() -> float:
    """Resident memory of this process (GiB)."""
    return psutil.Process().memory_info().rss / _GIB


def get_system_resources(device: torch.device | str) -> SystemResources:
    """Collect current system resource usage. ``device`` selects which GPU to query."""
    if torch.cuda.is_available():
        device_idx = torch.device(device).index if torch.device(device).type == "cuda" else 0
        if device_idx is None:
            device_idx = 0

        gpu_allocated = torch.cuda.memory_allocated(device_idx) / _GIB
        gpu_reserved = torch.cuda.memory_reserved(device_idx) / _GIB
        gpu_max_allocated = torch.cuda.max_memory_allocated(device_idx) / _GIB
        free, total = torch.cuda.mem_get_info(device_idx)
        gpu_used = (total - free) / _GIB
    else:
        gpu_allocated = 0.0
        gpu_reserved = 0.0
        gpu_max_allocated = 0.0
        gpu_used = 0.0

    cpu_percent = psutil.cpu_percent(interval=None)  # interval=None: non-blocking
    memory = psutil.virtual_memory()
    ram_used_gb = memory.used / _GIB
    ram_available_gb = memory.available / _GIB
    ram_percent = memory.percent

    return SystemResources(
        gpu_memory_allocated_gb=gpu_allocated,
        gpu_memory_reserved_gb=gpu_reserved,
        gpu_memory_max_allocated_gb=gpu_max_allocated,
        cpu_percent=cpu_percent,
        ram_used_gb=ram_used_gb,
        ram_available_gb=ram_available_gb,
        ram_percent=ram_percent,
        process_rss_gb=process_rss_gb(),
        gpu_memory_used_gb=gpu_used,
    )


def system_resource_scalars(resources: SystemResources) -> dict[str, float]:
    """``System/<field>`` -> value of every measurement: the scalars ``log_system_resources`` writes."""
    return {f"System/{field.name}": float(getattr(resources, field.name)) for field in dataclasses.fields(resources)}


def log_system_resources(writer: SummaryWriter, resources: SystemResources, iteration: int) -> None:
    """Log system resources to TensorBoard, using ``iteration`` as the x-axis."""
    for key, value in system_resource_scalars(resources).items():
        writer.add_scalar(key, value, iteration)


def reset_peak_memory_stats(device: torch.device | str) -> None:
    """Reset CUDA peak memory tracking stats; call at the start of a run for accurate peaks."""
    if torch.cuda.is_available():
        device_idx = torch.device(device).index if torch.device(device).type == "cuda" else 0
        if device_idx is None:
            device_idx = 0
        torch.cuda.reset_peak_memory_stats(device_idx)

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optimizer construction shared across the PPO variants.

One place so every PPO variant exposes a single ``optimizer`` config knob
(``"adam"`` / ``"adamw"``) instead of subclassing to swap the optimizer.
"""

from __future__ import annotations

from typing import TypeVar

import torch

_OPTIMIZERS = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}

_OptimizerT = TypeVar("_OptimizerT", bound=torch.optim.Optimizer)


def build_optimizer(name: str, params, lr: float, *, weight_decay: float = 0.0, fused: bool = False):
    """Build the named optimizer over ``params``; it keeps its implementation on load (``keep_implementation_on_load``).

    Args:
        name: ``"adam"`` or ``"adamw"`` (case-insensitive).
        params: Parameters to optimize.
        lr: Learning rate.
        weight_decay: ``0.0`` (default) keeps ``"adam"`` identical to before.
        fused: Use the fused single-CUDA-kernel step (collapses the per-param
            elementwise launches that dominate CPU dispatch at high env counts).

    Raises:
        ValueError: If ``name`` is not a supported optimizer.
    """
    try:
        opt_cls = _OPTIMIZERS[name.lower()]
    except KeyError:
        raise ValueError(f"Unknown optimizer '{name}' (expected one of {sorted(_OPTIMIZERS)})") from None
    return keep_implementation_on_load(opt_cls(params, lr=lr, weight_decay=weight_decay, fused=fused))


def reassert_config_hparams(optimizer: torch.optim.Optimizer) -> None:
    """Re-apply config-owned ``weight_decay`` after ``load_state_dict``.

    ``load_state_dict`` overwrites each param group's ``weight_decay`` with the
    checkpoint's value, silently reverting a changed config on resume. Re-assert
    it from ``optimizer.defaults`` (untouched by the load). ``lr`` is left alone —
    the adaptive schedule re-applies it every step.
    """
    weight_decay = optimizer.defaults.get("weight_decay", 0.0)
    for group in optimizer.param_groups:
        group["weight_decay"] = weight_decay


_IMPLEMENTATION_FLAGS = ("fused", "foreach", "capturable", "differentiable", "decoupled_weight_decay")


def _keep_implementation_flags(optimizer: torch.optim.Optimizer, state_dict: dict) -> dict | None:
    """``load_state_dict`` pre-hook: each saved param group takes the implementation flags of its live group.

    torch pairs saved and live groups by position. A pre-hook because torch places ``step`` by these flags: on the
    param device only if fused or capturable. ``decoupled_weight_decay`` is what makes an Adam an AdamW, so the
    configured optimizer wins over the saved one.
    """
    saved = state_dict["param_groups"]
    if len(saved) != len(optimizer.param_groups):
        return None  # torch's load raises its group-count error
    groups = [
        {**g, **{k: live[k] for k in _IMPLEMENTATION_FLAGS if k in live}}
        for live, g in zip(optimizer.param_groups, saved, strict=True)
    ]
    return {**state_dict, "param_groups": groups}


def _host_steps_on_cpu(optimizer: torch.optim.Optimizer) -> None:
    """``load_state_dict`` post-hook: ``step`` of a non-fused, non-capturable group moves to the CPU.

    torch creates it there, but a load leaves it where ``map_location`` put it; on CUDA, foreach and single-tensor
    Adam then read it with a host sync, once or twice per param tensor, every step.
    """
    for group in optimizer.param_groups:
        if group.get("fused") or group.get("capturable"):
            continue
        for p in group["params"]:
            step = optimizer.state.get(p, {}).get("step")
            if torch.is_tensor(step):
                optimizer.state[p]["step"] = step.cpu()


def keep_implementation_on_load(optimizer: _OptimizerT) -> _OptimizerT:
    """Make ``optimizer.load_state_dict`` keep the implementation ``optimizer`` was built with, and return it.

    torch's load takes every saved group setting, so a checkpoint written without ``fused``, or by the other of Adam
    and AdamW, would change the kernel or the weight decay that runs; and it leaves a non-fused ``step`` on the device
    the checkpoint was mapped to. Hyperparameters such as ``lr``, ``betas`` and ``weight_decay`` still load.
    """
    optimizer.register_load_state_dict_pre_hook(_keep_implementation_flags)
    optimizer.register_load_state_dict_post_hook(_host_steps_on_cpu)
    return optimizer

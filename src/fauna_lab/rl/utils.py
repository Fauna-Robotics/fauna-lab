# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Portions adapted from rsl_rl (https://github.com/leggedrobotics/rsl_rl):
# get_activation.
# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import warnings
from collections.abc import Sequence

import torch
import torch.nn as nn

# prettytable, tensorboard and fauna_lab.envs.configs.robots (Isaac Lab) are imported where used,
# because the package's tests import this module without them.

FLUSH_SECS = 10

# rsl_rl's W&B / Neptune writers take the project name as a constructor argument and
# read the run name from the log-dir basename. The project is threaded onto the runner
# cfg by TrainLauncher (experiment.wandb_project > experiment.group > runner default).
_DEFAULT_PROJECT = "isaaclab"


def _project_name(cfg_dict) -> str:
    if isinstance(cfg_dict, dict):
        return cfg_dict.get("wandb_project") or _DEFAULT_PROJECT
    return getattr(cfg_dict, "wandb_project", None) or _DEFAULT_PROJECT


def create_writer(logger_type: str, log_dir: str, cfg, env_cfg=None, alg_cfg=None, actor_critic_cfg=None):
    """Create a summary writer for logging training metrics.

    Supports tensorboard, wandb, and neptune backends.

    Args:
        logger_type: One of "tensorboard", "wandb", "neptune".
        log_dir: Directory for log files.
        cfg: Top-level runner config (passed to wandb/neptune).
        env_cfg: Environment config (logged to wandb/neptune if provided).
        alg_cfg: Algorithm config (logged to wandb/neptune if provided).
        actor_critic_cfg: Actor-critic config (logged to wandb/neptune if provided).

    Returns:
        A summary writer instance.
    """
    logger_type = logger_type.lower()

    # rsl_rl's wandb/neptune writers index cfg-shaped args as dicts (e.g. ``cfg["wandb_project"]``,
    # ``log_config(env_cfg, ...)``), but Fauna passes configclass *objects* whose only access is
    # attribute-style — they define no ``__getitem__``, so indexing raises TypeError (not the
    # KeyError the writer guards against) and crashes writer init. Convert every cfg-shaped
    # positional to a plain dict first. The on-policy runner already pre-dicts ``alg_cfg`` via
    # ``.to_dict()`` (fauna_on_policy_runner.py); other runners may not, so ``alg_cfg``
    # can arrive as a raw configclass. tensorboard needs no cfg, so this only applies to
    # wandb/neptune.
    def _as_dict(obj):
        """Coerce a configclass instance to a plain dict, passing through dicts and ``None``.

        Duck-typed on ``hasattr(obj, "to_dict")`` rather than isinstance-checked because
        rsl_rl's on-policy runner pre-dicts some args (so a plain ``dict`` may reach here)
        while other runners may not. Only intended for isaaclab-style configclass
        instances, plain ``dict``, or ``None``; anything else passes through unchanged and
        will surface as a TypeError inside the writer.
        """
        return obj.to_dict() if hasattr(obj, "to_dict") else obj

    if logger_type == "neptune":
        from rsl_rl.utils import NeptuneLogWriter  # noqa: PLC0415

        cfg_dict = _as_dict(cfg)
        writer = NeptuneLogWriter(log_dir=log_dir, project_name=_project_name(cfg_dict))
        if env_cfg is not None:
            writer.store_config(_as_dict(env_cfg), cfg_dict)
    elif logger_type == "wandb":
        import wandb  # noqa: PLC0415

        from fauna_lab.rl.wandb_writer import FaunaWandbLogWriter  # noqa: PLC0415

        cfg_dict = _as_dict(cfg)
        writer = FaunaWandbLogWriter(log_dir=log_dir, project_name=_project_name(cfg_dict))
        if env_cfg is not None:
            # Bypass rsl_rl's ``log_config`` and populate W&B's run-config panel directly.
            # ``log_config`` calls ``store_config``, which tries ``env_cfg.to_dict()`` first
            # and falls back to ``dataclasses.asdict(env_cfg)`` — a try/except designed for
            # isaaclab configclass instances or stdlib ``@dataclass`` instances. But Fauna
            # runners pre-dict some of these args (``fauna_on_policy_runner.py`` pre-dicts
            # ``alg_cfg``), so a plain ``dict`` reaches ``store_config`` and neither branch
            # of its try/except accepts one. Producing dicts ourselves and handing them
            # straight to ``wandb.config.update`` sidesteps that assumption.
            wandb.config.update(
                {
                    "env_cfg": _as_dict(env_cfg),
                    "runner_cfg": cfg_dict,
                    "alg_cfg": _as_dict(alg_cfg),
                    "policy_cfg": _as_dict(actor_critic_cfg),
                }
            )
    elif logger_type == "tensorboard":
        from torch.utils.tensorboard import SummaryWriter as TensorboardSummaryWriter

        writer = TensorboardSummaryWriter(log_dir=log_dir, flush_secs=FLUSH_SECS)
    else:
        raise AssertionError(f"logger type {logger_type} not found")
    return writer


# Number of physical CAN buses on the robot; the deployed controller reads a measured-current
# vector of this width.
NUM_CAN_BUSES = 6


def parse_can_bus_slot(bus_name: str) -> int:
    """Map a CAN bus name (e.g. "CAN1") to its 0-indexed slot in `measured_bus_currents`."""
    expected = f"'CAN1'..'CAN{NUM_CAN_BUSES}'"
    suffix = bus_name.removeprefix("CAN")
    if suffix == bus_name or not suffix.isdigit():
        raise ValueError(f"Expected CAN bus name like {expected}, got '{bus_name}'")
    slot = int(suffix) - 1
    if not 0 <= slot < NUM_CAN_BUSES:
        raise ValueError(f"CAN bus index out of range for '{bus_name}' (must be {expected})")
    return slot


def build_can_bus_joint_masks(
    can_bus_config: dict[str, tuple[list[str], float]],
    joint_names: list[str],
    *,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    """Build per-CAN-bus joint masks keyed by bus name.

    Substring-matches each joint name against the bus's joint patterns.
    Returns ``bus_name -> [num_joints] bool mask``. Buses with no matching
    joints are omitted (matches existing PolicyWrapper / bridge behavior:
    a bus with no policy-controlled joints is dropped, not registered).
    """
    masks: dict[str, torch.Tensor] = {}
    for bus_name, (joint_patterns, _current_limit) in can_bus_config.items():
        mask = torch.zeros(len(joint_names), dtype=torch.bool, device=device)
        for idx, jname in enumerate(joint_names):
            for pattern in joint_patterns:
                if pattern in jname:
                    mask[idx] = True
                    break
        if mask.any():
            masks[bus_name] = mask
    return masks


def parse_obs(available_obs: dict | list, requested_obs: dict | list):
    """Return requested observations present in available_obs, warning on each missing one."""
    parsed_obs = []
    for obs in requested_obs:
        if obs not in available_obs:
            warnings.warn(
                f"'{obs}' not found in available observations and will be ignored.",
                UserWarning,
                stacklevel=2,
            )
        else:
            parsed_obs.append(obs)
    return parsed_obs


def partition_obs(available_obs: dict | list, requested_obs: dict | list) -> tuple[list, list]:
    """Partition requested observations into (active, dropped) lists.

    Like :func:`parse_obs` but returns both lists without emitting warnings.
    """
    active = []
    dropped = []
    for obs in requested_obs:
        if obs in available_obs:
            active.append(obs)
        else:
            dropped.append(obs)
    return active, dropped


def prune_and_log_estimator_obs(
    name: str,
    cfg: object,
    obs_spec: dict,
    fields: list[tuple[str, str]],
) -> None:
    """Prune estimator config obs lists in-place and print active observations.

    For each ``(field_name, group)`` pair, partitions ``getattr(cfg, field_name)``
    against ``obs_spec[group]``, sets the field to the active list, and prints
    the active observations as a table.
    """
    active_rows: list[tuple[str, str, str]] = []

    for field_name, group in fields:
        requested = getattr(cfg, field_name)
        active, _dropped = partition_obs(obs_spec[group], requested)
        setattr(cfg, field_name, active)
        for obs_name in active:
            active_rows.append((field_name, group, obs_name))

    msg = f"[INFO] {name} observation summary:\n"
    msg += _obs_table("Active Observations", active_rows)
    print(msg, flush=True)


def _obs_table(title: str, rows: list[tuple[str, str, str]]) -> str:
    """Build a PrettyTable string for observation rows."""
    from prettytable import PrettyTable

    table = PrettyTable()
    table.title = title
    table.field_names = ["Field", "Group", "Name"]
    table.align["Field"] = "l"
    table.align["Group"] = "l"
    table.align["Name"] = "l"
    for row in rows:
        table.add_row(row)
    return table.get_string()


def get_inds(obs_spec: dict[str, int], names: list[str], n_history: int = 1):
    """Return flat indices of the named observations, tiled across n_history stacked steps."""
    names = parse_obs(obs_spec, names)
    lengths = torch.tensor(list(obs_spec.values())).view(-1)
    starts = torch.cat([torch.tensor([0]), torch.cumsum(lengths, dim=0)[:-1]])
    ends = starts + lengths
    name_to_range = {name: (start, end) for name, start, end in zip(obs_spec.keys(), starts, ends, strict=True)}
    inds = torch.cat([torch.arange(*name_to_range[name]) for name in names if name in name_to_range])
    inds = torch.cat([inds + (i * ends[-1]) for i in range(n_history)])
    return inds


def build_mlp(
    input_dim: int,
    hidden_dims: Sequence[int],
    activation_fn: nn.Module,
    output_dim: int,
    *,
    layer_norm: bool = False,
    output_init: str | float | None = None,
) -> nn.Sequential:
    """Build an MLP from the given layer dimensions and activation function: one ``Linear -> [LayerNorm] -> activation``
    block per hidden width, then the output ``Linear``.

    ``layer_norm`` puts a LayerNorm after each hidden Linear. ``output_init`` re-initializes the output layer:
    ``"zero"`` zeroes it (the output starts at exactly 0), a float scales its default-init weights by that gain and
    zeroes its bias, and None keeps PyTorch's init.
    """
    is_gain = isinstance(output_init, int | float) and not isinstance(output_init, bool)
    if output_init not in (None, "zero") and not is_gain:
        raise ValueError(f"build_mlp: output_init must be None, 'zero' or a float gain, got {output_init!r}")
    widths = [input_dim, *hidden_dims]
    layers: list[nn.Module] = []
    for width_in, width_out in zip(widths[:-1], widths[1:], strict=True):
        layers.append(nn.Linear(width_in, width_out))
        if layer_norm:
            layers.append(nn.LayerNorm(width_out))
        layers.append(activation_fn)
    out = nn.Linear(widths[-1], output_dim)
    if output_init is not None:
        with torch.no_grad():
            if output_init == "zero":
                out.weight.zero_()
            else:
                out.weight.mul_(float(output_init))
            out.bias.zero_()
    layers.append(out)
    return nn.Sequential(*layers)


def get_activation(act_name):
    if act_name == "elu":
        return nn.ELU()
    elif act_name == "selu":
        return nn.SELU()
    elif act_name == "relu":
        return nn.ReLU()
    elif act_name == "crelu":
        return nn.CReLU()
    elif act_name == "lrelu":
        return nn.LeakyReLU()
    elif act_name == "tanh":
        return nn.Tanh()
    elif act_name == "silu":
        return nn.SiLU()
    elif act_name == "gelu":
        return nn.GELU()
    elif act_name == "sigmoid":
        return nn.Sigmoid()
    else:
        print("invalid activation function!")
        return None


def format_duration(seconds: float) -> str:
    """Format a duration in seconds as a human-readable string.

    Examples:
        >>> format_duration(149909.4)
        '1d 17h 38m 29s'
        >>> format_duration(3661.5)
        '1h 1m 1s'
        >>> format_duration(45.0)
        '45s'
    """
    total = int(seconds)
    days, remainder = divmod(total, 86400)
    hours, remainder = divmod(remainder, 3600)
    minutes, secs = divmod(remainder, 60)

    parts = []
    if days:
        parts.append(f"{days}d")
    if hours:
        parts.append(f"{hours}h")
    if minutes:
        parts.append(f"{minutes}m")
    parts.append(f"{secs}s")
    return " ".join(parts)


def resolve_can_bus_config(
    per_can_bus_limits: bool | dict[str, float],
) -> dict[str, tuple[list[str], float]] | None:
    """Resolve per-CAN-bus current limit configuration.

    Args:
        per_can_bus_limits: One of:
            - ``False`` / ``None``: disable per-bus limiting (return ``None``).
            - ``True``: use the default ``SPROUT_CAN_BUS_CONFIG`` limits.
            - ``dict[str, float]``: override current limits for specific buses.
              Unspecified buses keep their ``SPROUT_CAN_BUS_CONFIG`` defaults.
              Example: ``{"CAN1": 15.0, "CAN4": 15.0}``

    Returns:
        Resolved CAN bus config dict, or ``None`` when disabled.

    Raises:
        ValueError: If an override key is not a valid bus name.
    """
    if per_can_bus_limits is False or per_can_bus_limits is None:
        return None
    from fauna_lab.envs.configs.robots import SPROUT_CAN_BUS_CONFIG

    if per_can_bus_limits is True:
        return SPROUT_CAN_BUS_CONFIG

    invalid_keys = set(per_can_bus_limits) - set(SPROUT_CAN_BUS_CONFIG)
    if invalid_keys:
        raise ValueError(
            f"Unknown CAN bus name(s) in per_can_bus_limits: {invalid_keys}. "
            f"Valid names: {list(SPROUT_CAN_BUS_CONFIG.keys())}"
        )

    config: dict[str, tuple[list[str], float]] = {}
    for bus_name, (joint_patterns, default_limit) in SPROUT_CAN_BUS_CONFIG.items():
        limit = per_can_bus_limits.get(bus_name, default_limit)
        config[bus_name] = (joint_patterns, limit)
    return config

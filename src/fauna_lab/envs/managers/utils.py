# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load configs saved as YAML (``params/env.yaml``, ``params/agent.yaml``) back into config classes."""

from __future__ import annotations

import importlib
import inspect
import warnings
from typing import Any

import yaml


class ParamsLoader(yaml.SafeLoader):
    """``yaml.SafeLoader`` plus the two Python tags Isaac Lab's ``dump_yaml`` writes: tuples and slices.

    Every other ``!!python`` tag is rejected, so a downloaded ``params/*.yaml`` cannot run code.
    """


def _construct_tuple(loader: ParamsLoader, node: yaml.Node) -> tuple:
    return tuple(loader.construct_sequence(node, deep=True))


def _construct_slice(loader: ParamsLoader, node: yaml.Node) -> slice:
    return slice(*loader.construct_sequence(node, deep=True))


ParamsLoader.add_constructor("tag:yaml.org,2002:python/tuple", _construct_tuple)
ParamsLoader.add_constructor("tag:yaml.org,2002:python/object/apply:builtins.slice", _construct_slice)


def load_params_yaml(stream) -> Any:
    """Parse a saved ``params/env.yaml`` or ``params/agent.yaml`` (see :class:`ParamsLoader`)."""
    return yaml.load(stream, Loader=ParamsLoader)  # noqa: S506 - ParamsLoader is a SafeLoader


def _load_class(path: str) -> type:
    """Import and return the class given by 'module.submodule:ClassName'.

    Tries, in order:
      1. module_path
      2. module_path + "_cfg"
      3. parent_package + ".actions_cfg"
    """
    module_path, class_name = path.split(":", 1)
    parent = ".".join(module_path.split(".")[:-1])
    for candidate in (
        module_path,
        f"{module_path}_cfg",
        f"{parent}.actions_cfg",  # Actions are different than other modules
    ):
        try:
            module = importlib.import_module(candidate)
            return getattr(module, class_name)
        except (ModuleNotFoundError, AttributeError):
            continue
    raise ImportError(f"Cannot import '{class_name}' via any of {candidate!r}")


def _instantiate(obj: Any) -> Any:
    """Recursively instantiate any dict with a 'class_type' key."""
    if isinstance(obj, dict):
        if obj.get("class_type", False):
            cfg_class = obj["class_type"] + "Cfg"
            try:
                cls = _load_class(cfg_class)
                kwargs = {k: _instantiate(v) for k, v in obj.items() if k != "class_type"}
                # A scene cfg's entities (robot, sensors, terrain, ...) are attributes
                # of its subclass, not constructor parameters of InteractiveSceneCfg,
                # so building the base class would drop every one of them. Callers
                # index the scene as ``env_cfg["scene"]["robot"]``; keep it a dict.
                from isaaclab.scene import InteractiveSceneCfg  # noqa: PLC0415

                if issubclass(cls, InteractiveSceneCfg):
                    return kwargs
                sig = inspect.signature(cls)
                valid_params = set(sig.parameters.keys())
                ignored = {k: v for k, v in kwargs.items() if k not in valid_params}
                if ignored:
                    print(f"[load_env_cfg] Ignoring unknown kwargs for {cfg_class}: {ignored}")
                filtered_kwargs = {k: v for k, v in kwargs.items() if k in valid_params}
                return cls(**filtered_kwargs)
            except ImportError:
                warnings.warn(f"Failed to import class: {cfg_class}", stacklevel=2)
                return obj
        else:
            return {k: _instantiate(v) for k, v in obj.items()}

    elif isinstance(obj, list):
        return [_instantiate(v) for v in obj]

    else:
        return obj


def load_env_cfg_from_yaml(yaml_path: str) -> dict[str, Any]:
    """
    Load the YAML at yaml_path and instantiate each entry with
    a defined class_type.
    """
    with open(yaml_path, encoding="utf-8") as f:
        data = load_params_yaml(f)
    return {name: _instantiate(cfg) for name, cfg in data.items()}

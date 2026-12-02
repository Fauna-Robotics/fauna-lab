# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Apply override key-value pairs onto a built `*Cfg` object in place.

Path-walking and type policy both live here. ``coerce`` enforces what new value
types are acceptable at an existing field (int→float widening, list→tuple
length-matched, same-type passthrough); ``apply_overrides`` walks the dotted
path and assigns through ``coerce``.
"""

from __future__ import annotations

import re
from typing import Any


class TypeMismatchError(TypeError):
    """``coerce`` cannot fit ``new`` into ``existing``'s type."""

    def __init__(self, existing: Any, new: Any, detail: str = "") -> None:
        existing_t = type(existing).__name__
        new_t = type(new).__name__
        msg = f"type mismatch: existing {existing_t}, new {new_t}"
        if detail:
            msg = f"{msg} ({detail})"
        super().__init__(msg)
        self.existing = existing
        self.new = new


def coerce(existing: Any, new: Any) -> Any:
    """Return ``new`` typed to match ``existing``'s field type, or raise ``TypeMismatchError``.

    Policy:
    - ``None`` existing values accept any new value.
    - Numeric widening: ``int`` → ``float`` allowed; ``bool`` is NOT numeric.
    - ``list`` → ``tuple`` length-checked: YAML can't express tuples, but sweep
      targets like ``pose_range`` are tuple-typed; a wrong length is a silent bug.
    """
    if existing is None:
        return new
    et = type(existing)
    nt = type(new)
    if et is nt:
        return new
    if et is float and nt is int and not isinstance(new, bool):
        return float(new)
    if et is tuple and nt is list:
        if len(new) != len(existing):
            raise TypeMismatchError(
                existing,
                new,
                detail=f"length mismatch for tuple field: existing len={len(existing)}, new len={len(new)}",
            )
        return tuple(new)
    raise TypeMismatchError(existing, new)


class ConfigOverrideError(ValueError):
    """An override path could not be applied to the cfg.

    Attributes:
        path: The full dotted path that failed.
        reason: Human-readable description.
    """

    def __init__(self, path: str, reason: str) -> None:
        super().__init__(f"override {path!r}: {reason}")
        self.path = path
        self.reason = reason


_INDEX_RE = re.compile(r"\[(\d+)\]")


def apply_overrides(cfg: Any, overrides: dict[str, Any]) -> None:
    """Mutate `cfg` in place by assigning each override at its dotted path.

    Path syntax: ``a.b.c`` traverses attributes; dict keys are addressed the same way
    (``params.range.x`` maps to ``params['range']['x']``); list indices use
    ``a[0].b``. Each assignment goes through ``coerce`` and refuses
    to create a new attribute or dict key.
    """
    for path, value in overrides.items():
        _apply_one(cfg, path, value)


def _apply_one(cfg: Any, path: str, value: Any) -> None:
    steps = _tokenize(path)
    obj = cfg
    for step in steps[:-1]:
        obj = _descend(obj, step, path)
    _assign(obj, steps[-1], value, path)


def _tokenize(path: str) -> list[str | int]:
    """Split ``a.b[2].c`` into ``["a", "b", 2, "c"]``."""
    out: list[str | int] = []
    for chunk in path.split("."):
        head, *tail = re.split(r"(\[\d+\])", chunk)
        if head:
            out.append(head)
        for piece in tail:
            m = _INDEX_RE.fullmatch(piece)
            if m:
                out.append(int(m.group(1)))
    return out


def _descend(obj: Any, step: str | int, full_path: str) -> Any:
    if isinstance(step, int):
        if not isinstance(obj, (list, tuple)):
            raise ConfigOverrideError(full_path, f"index [{step}] on non-sequence {type(obj).__name__}")
        if step >= len(obj):
            raise ConfigOverrideError(full_path, f"index [{step}] out of range (len={len(obj)})")
        return obj[step]
    if isinstance(obj, dict):
        if step not in obj:
            raise ConfigOverrideError(full_path, f"no key {step!r} in dict")
        return obj[step]
    if not hasattr(obj, step):
        raise ConfigOverrideError(full_path, f"no attribute {step!r} on {type(obj).__name__}")
    return getattr(obj, step)


def _assign(obj: Any, step: str | int, value: Any, full_path: str) -> None:
    if isinstance(step, int):
        if not isinstance(obj, list):
            raise ConfigOverrideError(full_path, f"index [{step}] on non-list {type(obj).__name__}")
        if step >= len(obj):
            raise ConfigOverrideError(full_path, f"index [{step}] out of range (len={len(obj)})")
        obj[step] = _coerce_or_error(obj[step], value, full_path)
        return
    if isinstance(obj, dict):
        if step not in obj:
            raise ConfigOverrideError(full_path, f"refusing to create new key {step!r} in dict")
        obj[step] = _coerce_or_error(obj[step], value, full_path)
        return
    if not hasattr(obj, step):
        raise ConfigOverrideError(full_path, f"refusing to create new attribute {step!r}")
    setattr(obj, step, _coerce_or_error(getattr(obj, step), value, full_path))


def _coerce_or_error(existing: Any, new: Any, full_path: str) -> Any:
    try:
        return coerce(existing, new)
    except TypeMismatchError as exc:
        raise ConfigOverrideError(full_path, str(exc)) from exc

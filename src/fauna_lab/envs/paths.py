# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve file and USD paths named in configs.

Configs name assets by local path or ``https://`` URL; both pass through unchanged. Other URI
schemes (``scheme://...``) resolve only if a handler for that scheme was registered with
:func:`register_scheme`, and raise otherwise, so a config that names storage this install cannot
reach fails at the call site instead of deep inside a reader.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

PASSTHROUGH_SCHEMES = ("http", "https")


@dataclass(frozen=True)
class SchemeHandler:
    """How to resolve one URI scheme.

    Attributes:
        file: Takes a URI, returns a local filesystem path (downloading if needed).
        usd: Takes a URI, returns a path or URL the USD stage can open.
        checkpoint: Takes a ``<log_path>/<group>`` URI, a run-name pattern and a checkpoint-name
            pattern, returns the local path of the latest matching checkpoint. None if the scheme
            holds no runs.
    """

    file: Callable[[str], str]
    usd: Callable[[str], str]
    checkpoint: Callable[[str, str, str], str] | None = None


_HANDLERS: dict[str, SchemeHandler] = {}


def register_scheme(
    scheme: str,
    file: Callable[[str], str],
    usd: Callable[[str], str],
    checkpoint: Callable[[str, str, str], str] | None = None,
) -> None:
    """Register the resolvers for ``scheme://`` paths. Re-registering a scheme replaces it."""
    _HANDLERS[scheme] = SchemeHandler(file=file, usd=usd, checkpoint=checkpoint)


def _scheme(path: str) -> str | None:
    head, sep, _ = path.partition("://")
    return head if sep and head.isidentifier() else None


def scheme_handler(path: str) -> SchemeHandler | None:
    """The registered handler for ``path``'s scheme; None for a local or ``https://`` path."""
    scheme = _scheme(path)
    if scheme is None or scheme in PASSTHROUGH_SCHEMES:
        return None
    if scheme not in _HANDLERS:
        raise ValueError(
            f"No handler registered for '{scheme}://' paths ({path!r}). Use a local path or an https:// URL, "
            f"or register one with fauna_lab.envs.paths.register_scheme."
        )
    return _HANDLERS[scheme]


def resolve_file(path: str) -> str:
    """Return a local filesystem path for ``path`` (unchanged if it is local or ``https://``)."""
    path = str(path)
    handler = scheme_handler(path)
    return path if handler is None else handler.file(path)


def resolve_usd(path: str) -> str:
    """Return a path or URL the USD stage can open for ``path`` (unchanged if local or ``https://``)."""
    handler = scheme_handler(str(path))
    return path if handler is None else handler.usd(str(path))

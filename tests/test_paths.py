# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Path resolution: passthrough for local and https paths, registered handlers for other schemes."""

from __future__ import annotations

from pathlib import Path

import pytest

from fauna_lab.envs import paths


@pytest.fixture(autouse=True)
def _isolated_handlers(monkeypatch):
    monkeypatch.setattr(paths, "_HANDLERS", {})


@pytest.mark.parametrize("path", ["/data/robot.usd", "relative/clip.h5", "https://example.com/robot.usd"])
def test_local_and_https_pass_through(path):
    assert paths.resolve_file(path) == path
    assert paths.resolve_usd(path) == path


def test_resolve_file_returns_str():
    assert paths.resolve_file(Path("/data/clip.h5")) == "/data/clip.h5"


def test_unregistered_scheme_raises():
    with pytest.raises(ValueError, match="gs://"):
        paths.resolve_file("gs://bucket/clip.h5")
    with pytest.raises(ValueError, match="gs://"):
        paths.resolve_usd("gs://bucket/robot.usd")


def test_registered_scheme_dispatches():
    paths.register_scheme("mem", file=lambda p: "/cache/" + p[len("mem://") :], usd=lambda p: "https://host/" + p[6:])
    assert paths.resolve_file("mem://a/clip.h5") == "/cache/a/clip.h5"
    assert paths.resolve_usd("mem://a/robot.usd") == "https://host/a/robot.usd"


def test_windows_style_and_plain_colons_are_local():
    assert paths.resolve_file("C:/data/clip.h5") == "C:/data/clip.h5"
    assert paths.resolve_file("a:b/clip.h5") == "a:b/clip.h5"

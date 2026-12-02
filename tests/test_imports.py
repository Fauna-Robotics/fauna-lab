# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every import in this repository resolves to the standard library or an allowed dependency.

The code here must stand alone: it may not reach into packages that are not published with it.
Imports are read from the source (including ones inside functions), so this needs no simulator.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRS = ["src", "packages", "scripts", "tests"]

ALLOWED = {
    # This repository.
    "fauna_lab",
    "sprout_motor_params",
    # Simulator.
    "isaaclab",
    "isaaclab_assets",
    "isaaclab_newton",
    "isaaclab_physx",
    "isaaclab_rl",
    "isaaclab_tasks",
    "isaaclab_visualizers",
    "isaacsim",
    "omni",
    "pxr",
    "carb",
    "warp",
    "newton",
    "mujoco",
    # Newton standalone viewer's key codes.
    "pyglet",
    # Learning and export.
    "torch",
    "rsl_rl",
    "gymnasium",
    "onnx",
    "onnxruntime",
    "onnxscript",
    "numpy",
    "h5py",
    "tensorboard",
    "wandb",
    # Terrain meshes, textures and signal processing (installed with Isaac Lab).
    "trimesh",
    "PIL",
    "scipy",
    "pandas",
    # ffmpeg for inference videos (installed with Isaac Sim).
    "imageio_ffmpeg",
    # Utilities.
    "git",
    "prettytable",
    "psutil",
    "tqdm",
    "yaml",
    # Tests.
    "pytest",
}


def _top_level_imports(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(), filename=str(path))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [(node.lineno, alias.name.split(".")[0]) for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.append((node.lineno, node.module.split(".")[0]))
    return found


def _python_files() -> list[Path]:
    files = []
    for name in SOURCE_DIRS:
        files += sorted((ROOT / name).rglob("*.py")) if (ROOT / name).is_dir() else []
    return files


@pytest.mark.parametrize("path", _python_files(), ids=lambda p: str(p.relative_to(ROOT)))
def test_imports_are_allowed(path):
    # Scripts import their sibling helper modules by name.
    siblings = {p.stem for p in path.parent.glob("*.py")} if path.parent.name == "scripts" else set()
    bad = [
        f"{path.relative_to(ROOT)}:{line}: {module}"
        for line, module in _top_level_imports(path)
        if module not in ALLOWED and module not in sys.stdlib_module_names and module not in siblings
    ]
    assert not bad, "imports outside the allowlist:\n" + "\n".join(bad)


def _package_imports(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(), filename=str(path))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [(node.lineno, alias.name) for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.append((node.lineno, node.module))
    return [(line, module) for line, module in found if module.split(".")[0] == "fauna_lab"]


@pytest.mark.parametrize("path", _python_files(), ids=lambda p: str(p.relative_to(ROOT)))
def test_package_imports_resolve(path):
    def exists(module: str) -> bool:
        base = ROOT / "src" / Path(*module.split("."))
        return base.with_suffix(".py").is_file() or (base / "__init__.py").is_file()

    rel = path.relative_to(ROOT)
    missing = [f"{rel}:{line}: {module}" for line, module in _package_imports(path) if not exists(module)]
    assert not missing, "imports of missing fauna_lab modules:\n" + "\n".join(missing)

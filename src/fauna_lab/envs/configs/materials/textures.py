# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Procedural texture generators for floor materials.

Each function returns a uint8 RGB numpy array (H, W, 3) that can be saved as PNG.
"""

from __future__ import annotations

import numpy as np

# Brand palette (float 0-1)
DEFAULT_COLORS: list[tuple[float, float, float]] = [
    (0.388, 0.643, 0.737),  # #63a4bc
    (0.243, 0.675, 0.569),  # #3eac91
    (0.855, 0.694, 0.329),  # #dab154
    (0.973, 0.941, 0.890),  # #f8f0e3
    (0.949, 0.420, 0.278),  # #f26b47
    (0.655, 0.384, 0.353),  # #a7625a
]


def checkerboard(
    width: int = 1024,
    height: int = 1024,
    colors: list[tuple[float, float, float]] | None = None,
    tiles: int = 8,
) -> np.ndarray:
    """Generate a checkerboard texture with multiple colors.

    Each tile is assigned a color from the palette. Colors cycle through the
    list so that no two adjacent tiles (horizontally or vertically) share the
    same color when the palette has at least 2 entries.

    Returns:
        uint8 RGB array of shape (height, width, 3).
    """
    if colors is None:
        colors = DEFAULT_COLORS

    palette = [(np.array(c) * 255).astype(np.uint8) for c in colors]
    n_colors = len(palette)

    tile_h = height // tiles
    tile_w = width // tiles

    img = np.zeros((height, width, 3), dtype=np.uint8)
    for ty in range(tiles):
        for tx in range(tiles):
            idx = (tx + ty * (n_colors // 2 + 1)) % n_colors
            y0, y1 = ty * tile_h, (ty + 1) * tile_h
            x0, x1 = tx * tile_w, (tx + 1) * tile_w
            img[y0:y1, x0:x1] = palette[idx]

    return img


def checkerboard_white(
    width: int = 1024,
    height: int = 1024,
    colors: list[tuple[float, float, float]] | None = None,
    white_color: tuple[float, float, float] = (0.973, 0.941, 0.890),
    tiles: int = 8,
) -> np.ndarray:
    """Generate a checkerboard where every other tile is white/cream.

    Colored tiles cycle through the palette while the remaining tiles are
    filled with ``white_color``, giving roughly 50 % white coverage.

    Returns:
        uint8 RGB array of shape (height, width, 3).
    """
    if colors is None:
        colors = [c for c in DEFAULT_COLORS if c != white_color]

    palette = [(np.array(c) * 255).astype(np.uint8) for c in colors]
    white = (np.array(white_color) * 255).astype(np.uint8)
    n_colors = len(palette)

    tile_h = height // tiles
    tile_w = width // tiles

    img = np.zeros((height, width, 3), dtype=np.uint8)
    ci = 0  # running index into palette
    for ty in range(tiles):
        for tx in range(tiles):
            y0, y1 = ty * tile_h, (ty + 1) * tile_h
            x0, x1 = tx * tile_w, (tx + 1) * tile_w
            if (tx + ty) % 2 == 0:
                img[y0:y1, x0:x1] = white
            else:
                img[y0:y1, x0:x1] = palette[ci % n_colors]
                ci += 1

    return img

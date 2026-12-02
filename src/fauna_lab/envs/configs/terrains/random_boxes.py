# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Functions and configurations to generate a room wih box obstacles."""

from __future__ import annotations

from dataclasses import MISSING

import numpy as np
import trimesh
from isaaclab.terrains.trimesh.mesh_terrains_cfg import SubTerrainBaseCfg
from isaaclab.utils import configclass


def random_boxes_terrain(difficulty: float, cfg: MeshRandomBoxesTerrainCfg) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    W, L = cfg.size
    if difficulty > 0.5:
        W -= 1
    H_wall = cfg.H_wall
    T_wall = cfg.T_wall

    meshes = []

    # Floor with configurable thickness and vertical offset.
    floor = trimesh.creation.box(
        extents=(W, L, cfg.floor_thickness),
        transform=trimesh.transformations.translation_matrix((W / 2, L / 2, cfg.floor_z_offset)),
    )
    meshes.append(floor)

    if difficulty > cfg.wall_enable_threshold:
        # Left and right walls.
        for x in (-T_wall / 2, W + T_wall / 2):
            meshes.append(
                trimesh.creation.box(
                    extents=(T_wall, L + 2 * T_wall, H_wall),
                    transform=trimesh.transformations.translation_matrix((x, L / 2, H_wall / 2)),
                )
            )
        # Front and back walls.
        for y in (-T_wall / 2, L + T_wall / 2):
            meshes.append(
                trimesh.creation.box(
                    extents=(W, T_wall, H_wall),
                    transform=trimesh.transformations.translation_matrix((W / 2, y, H_wall / 2)),
                )
            )

    rng = np.random.default_rng(cfg.seed)
    margin = T_wall + cfg.margin_offset

    centres_xy = []
    for i in range(int(difficulty * cfg.boxes_multiplier)):
        for _ in range(100):
            if i % 2 == 0:
                x = margin  # even-indexed boxes on the left side
                y = rng.uniform(margin + cfg.even_box_y_offset, L - margin - cfg.odd_box_y_upper_offset)
            else:
                x = W - margin  # odd-indexed boxes on the right side
                y_low = margin - cfg.odd_box_y_lower_offset
                y_high = L - margin - cfg.odd_box_y_upper_offset
                if y_low >= y_high:
                    continue
                y = rng.uniform(margin + cfg.even_box_y_offset, y_high)
            centres_xy.append((x, y))
            break

    for x, y in centres_xy:
        h = rng.uniform(*cfg.box_height_range)
        side = rng.uniform(*cfg.box_width_range)
        meshes.append(
            trimesh.creation.box(
                extents=(side + cfg.box_side_extra, side, h),
                transform=trimesh.transformations.translation_matrix((x, y, h / 2)),
            )
        )

    origin = np.asarray([W * 0.2, L * 0.2, 0.0])
    return meshes, origin


@configclass
class MeshRandomBoxesTerrainCfg(SubTerrainBaseCfg):
    """Configuration for a terrain with randomly placed boxes on a flat ground."""

    function = random_boxes_terrain

    H_wall = 1.0
    T_wall = 0.05
    box_height_range: tuple[float, float] = MISSING  # type: ignore
    box_width_range: tuple[float, float] = (0.15, 1)
    floor_thickness: float = 0.02
    floor_z_offset: float = -0.01  # vertical offset for the floor
    wall_enable_threshold: float = 0.3  # minimum difficulty to enable boundary walls
    boxes_multiplier: int = 10  # multiplier used to compute the number of boxes
    margin_offset: float = 0.8  # additional margin added to T_wall for box placement
    even_box_y_offset: float = 2.0  # offset added to margin for even-indexed box y-position
    odd_box_y_lower_offset: float = 0.3  # lower offset subtracted for odd-indexed box y-position
    odd_box_y_upper_offset: float = 2.0  # upper offset subtracted for odd-indexed box y-position
    box_side_extra: float = 0.2  # extra length added to the box side
    seed: int = 0


def single_box_terrain(difficulty: float, cfg: MeshSingleBoxTerrainCfg) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Generate a flat terrain with a single box obstacle placed away from the spawn origin."""
    W, L = cfg.size
    meshes = []

    # Floor
    floor = trimesh.creation.box(
        extents=(W, L, 0.02),
        transform=trimesh.transformations.translation_matrix((W / 2, L / 2, -0.01)),
    )
    meshes.append(floor)

    # Box height and width scale with difficulty
    h = cfg.box_height_range[0] + difficulty * (cfg.box_height_range[1] - cfg.box_height_range[0])
    w = cfg.box_width_range[0] + difficulty * (cfg.box_width_range[1] - cfg.box_width_range[0])

    # Place box at an offset from center, away from the spawn origin
    box_x = W / 2 + cfg.box_offset_x
    box_y = L / 2 + cfg.box_offset_y
    box = trimesh.creation.box(
        extents=(w, w, h),
        transform=trimesh.transformations.translation_matrix((box_x, box_y, h / 2)),
    )
    meshes.append(box)

    # Spawn origin near the corner, far from the box
    origin = np.asarray([W * 0.5, L * 0.5, 0.0])

    return meshes, origin


@configclass
class MeshSingleBoxTerrainCfg(SubTerrainBaseCfg):
    """Configuration for a flat terrain with a single box obstacle."""

    function = single_box_terrain

    box_height_range: tuple[float, float] = (0.2, 0.2)
    box_width_range: tuple[float, float] = (0.4, 0.6)
    box_offset_x: float = 0.0
    box_offset_y: float = 0.0

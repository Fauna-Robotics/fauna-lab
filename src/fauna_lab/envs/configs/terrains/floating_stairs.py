# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Functions and configurations to generate floating stairs."""

from __future__ import annotations

from dataclasses import MISSING

import numpy as np
import trimesh
from isaaclab.terrains.trimesh.mesh_terrains_cfg import (
    MeshPyramidStairsTerrainCfg,
)
from isaaclab.terrains.trimesh.utils import make_border
from isaaclab.utils import configclass


def pyramid_floating_stairs_terrain(
    difficulty: float, cfg: MeshPyramidFloatingStairsTerrainCfg
) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Generate a terrain with a pyramid stair pattern.

    The terrain is a pyramid stair pattern which trims to a flat platform at the center
    of the terrain.

    If :obj:`cfg.holes` is True, the terrain will have pyramid stairs of length or width
    :obj:`cfg.platform_width` (depending on the direction) with no steps in the
    remaining area. Additionally,
    no border will be added.

    .. image:: ../../_static/terrains/trimesh/pyramid_stairs_terrain.jpg
       :width: 45%

    .. image:: ../../_static/terrains/trimesh/pyramid_stairs_terrain_with_holes.jpg
       :width: 45%

    Args:
        difficulty: The difficulty of the terrain. This is a value between 0 and 1.
        cfg: The configuration for the terrain.

    Returns:
        A tuple containing the tri-mesh of the terrain and the origin of the terrain
        (in m).
    """
    # resolve the terrain configuration
    step_height = cfg.step_height_range[0] + difficulty * (cfg.step_height_range[1] - cfg.step_height_range[0])

    # compute number of steps in x and y direction
    num_steps_x = (cfg.size[0] - 2 * cfg.border_width - cfg.platform_width) // (2 * cfg.step_width) + 1
    num_steps_y = (cfg.size[1] - 2 * cfg.border_width - cfg.platform_width) // (2 * cfg.step_width) + 1
    # we take the minimum number of steps in x and y direction
    num_steps = int(min(num_steps_x, num_steps_y))

    # initialize list of meshes
    meshes_list = list()

    # generate the border if needed
    if cfg.border_width > 0.0 and not cfg.holes:
        # obtain a list of meshes for the border
        border_center = [0.5 * cfg.size[0], 0.5 * cfg.size[1], -step_height / 2]
        border_inner_size = (
            cfg.size[0] - 2 * cfg.border_width,
            cfg.size[1] - 2 * cfg.border_width,
        )
        make_borders = make_border(cfg.size, border_inner_size, step_height, border_center)
        # add the border meshes to the list of meshes
        meshes_list += make_borders

    # generate the terrain
    # -- compute the position of the center of the terrain
    terrain_center = [0.5 * cfg.size[0], 0.5 * cfg.size[1], 0.0]
    terrain_size = (
        cfg.size[0] - 2 * cfg.border_width,
        cfg.size[1] - 2 * cfg.border_width,
    )
    # -- generate the stair pattern
    for k in range(num_steps):
        # check if we need to add holes around the steps
        if cfg.holes:
            box_size = (cfg.platform_width, cfg.platform_width)
        else:
            box_size = (
                terrain_size[0] - 2 * k * cfg.step_width,
                terrain_size[1] - 2 * k * cfg.step_width,
            )
        # compute the quantities of the box
        # -- location
        box_z = terrain_center[2] + (k + 1) * step_height
        box_offset = (k + 0.5) * cfg.step_width
        # -- dimensions
        # generate the boxes
        # top/bottom
        box_dims = (box_size[0], cfg.step_width, cfg.box_height)
        # -- top
        box_pos = (
            terrain_center[0],
            terrain_center[1] + terrain_size[1] / 2.0 - box_offset,
            box_z,
        )
        box_top = trimesh.creation.box(box_dims, trimesh.transformations.translation_matrix(box_pos))
        # -- bottom
        box_pos = (
            terrain_center[0],
            terrain_center[1] - terrain_size[1] / 2.0 + box_offset,
            box_z,
        )
        box_bottom = trimesh.creation.box(box_dims, trimesh.transformations.translation_matrix(box_pos))
        # right/left
        if cfg.holes:
            box_dims = (cfg.step_width, box_size[1], cfg.box_height)
        else:
            box_dims = (
                cfg.step_width,
                box_size[1] - 2 * cfg.step_width,
                cfg.box_height,
            )
        # -- right
        box_pos = (
            terrain_center[0] + terrain_size[0] / 2.0 - box_offset,
            terrain_center[1],
            box_z,
        )
        box_right = trimesh.creation.box(box_dims, trimesh.transformations.translation_matrix(box_pos))
        # -- left
        box_pos = (
            terrain_center[0] - terrain_size[0] / 2.0 + box_offset,
            terrain_center[1],
            box_z,
        )
        box_left = trimesh.creation.box(box_dims, trimesh.transformations.translation_matrix(box_pos))
        # add the boxes to the list of meshes
        meshes_list += [box_top, box_bottom, box_right, box_left]

    # generate final box for the middle of the terrain
    box_dims = (
        terrain_size[0] - 2 * num_steps * cfg.step_width,
        terrain_size[1] - 2 * num_steps * cfg.step_width,
        (num_steps + 2) * step_height,
    )
    box_pos = (
        terrain_center[0],
        terrain_center[1],
        terrain_center[2] + num_steps * step_height / 2,
    )
    box_middle = trimesh.creation.box(box_dims, trimesh.transformations.translation_matrix(box_pos))
    meshes_list.append(box_middle)

    if cfg.floor_beneath:
        box_dims = (
            terrain_size[0],
            terrain_size[1],
            step_height,
        )
        box_pos = (
            terrain_center[0],
            terrain_center[1],
            terrain_center[2],
        )
        box_floor = trimesh.creation.box(box_dims, trimesh.transformations.translation_matrix(box_pos))
        meshes_list.append(box_floor)

    # origin of the terrain
    origin = np.array([terrain_center[0], terrain_center[1], (num_steps + 1) * step_height])

    return meshes_list, origin


def inverted_pyramid_floating_stairs_terrain(
    difficulty: float, cfg: MeshInvertedPyramidFloatingStairsTerrainCfg
) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Generate a terrain with a inverted pyramid floating stairs pattern.

    Changes the z positions and box heights to make a floating staircase."""
    # resolve the terrain configuration
    step_height = cfg.step_height_range[0] + difficulty * (cfg.step_height_range[1] - cfg.step_height_range[0])

    # compute number of steps in x and y direction
    num_steps_x = (cfg.size[0] - 2 * cfg.border_width - cfg.platform_width) // (2 * cfg.step_width) + 1
    num_steps_y = (cfg.size[1] - 2 * cfg.border_width - cfg.platform_width) // (2 * cfg.step_width) + 1
    # we take the minimum number of steps in x and y direction
    num_steps = int(min(num_steps_x, num_steps_y))
    # total height of the terrain
    total_height = (num_steps + 1) * step_height

    # initialize list of meshes
    meshes_list = list()

    # generate the border if needed
    if cfg.border_width > 0.0 and not cfg.holes:
        # obtain a list of meshes for the border
        border_center = [0.5 * cfg.size[0], 0.5 * cfg.size[1], -0.5 * step_height]
        border_inner_size = (
            cfg.size[0] - 2 * cfg.border_width,
            cfg.size[1] - 2 * cfg.border_width,
        )
        make_borders = make_border(cfg.size, border_inner_size, step_height, border_center)
        # add the border meshes to the list of meshes
        meshes_list += make_borders
    # generate the terrain
    # -- compute the position of the center of the terrain
    terrain_center = [0.5 * cfg.size[0], 0.5 * cfg.size[1], 0.0]
    terrain_size = (
        cfg.size[0] - 2 * cfg.border_width,
        cfg.size[1] - 2 * cfg.border_width,
    )
    # -- generate the stair pattern
    for k in range(num_steps):
        # check if we need to add holes around the steps
        if cfg.holes:
            box_size = (cfg.platform_width, cfg.platform_width)
        else:
            box_size = (
                terrain_size[0] - 2 * k * cfg.step_width,
                terrain_size[1] - 2 * k * cfg.step_width,
            )
        # compute the quantities of the box
        # -- location
        # Change the z positions and box heights to make a floating staircase
        box_z = terrain_center[2] - (k + 1) * step_height
        box_offset = (k + 0.5) * cfg.step_width
        # -- dimensions
        # generate the boxes
        # top/bottom
        box_dims = (box_size[0], cfg.step_width, cfg.box_height)
        # -- topz
        box_pos = (
            terrain_center[0],
            terrain_center[1] + terrain_size[1] / 2.0 - box_offset,
            box_z,
        )
        box_top = trimesh.creation.box(box_dims, trimesh.transformations.translation_matrix(box_pos))
        # -- bottom
        box_pos = (
            terrain_center[0],
            terrain_center[1] - terrain_size[1] / 2.0 + box_offset,
            box_z,
        )
        box_bottom = trimesh.creation.box(box_dims, trimesh.transformations.translation_matrix(box_pos))
        # right/left
        if cfg.holes:
            box_dims = (cfg.step_width, box_size[1], cfg.box_height)
        else:
            box_dims = (
                cfg.step_width,
                box_size[1] - 2 * cfg.step_width,
                cfg.box_height,
            )
        # -- right
        box_pos = (
            terrain_center[0] + terrain_size[0] / 2.0 - box_offset,
            terrain_center[1],
            box_z,
        )
        box_right = trimesh.creation.box(box_dims, trimesh.transformations.translation_matrix(box_pos))
        # -- left
        box_pos = (
            terrain_center[0] - terrain_size[0] / 2.0 + box_offset,
            terrain_center[1],
            box_z,
        )
        box_left = trimesh.creation.box(box_dims, trimesh.transformations.translation_matrix(box_pos))
        # add the boxes to the list of meshes
        meshes_list += [box_top, box_bottom, box_right, box_left]
    # generate final box for the middle of the terrain
    if cfg.floor_beneath:
        box_dims = (
            terrain_size[0],
            terrain_size[1],
            step_height,
        )
    else:
        box_dims = (
            terrain_size[0] - 2 * num_steps * cfg.step_width,
            terrain_size[1] - 2 * num_steps * cfg.step_width,
            step_height,
        )
    box_pos = (
        terrain_center[0],
        terrain_center[1],
        terrain_center[2] - total_height - step_height / 2,
    )
    box_middle = trimesh.creation.box(box_dims, trimesh.transformations.translation_matrix(box_pos))
    meshes_list.append(box_middle)
    # origin of the terrain
    origin = np.array([terrain_center[0], terrain_center[1], -(num_steps + 1) * step_height])
    return meshes_list, origin


@configclass
class MeshPyramidFloatingStairsTerrainCfg(MeshPyramidStairsTerrainCfg):
    """Configuration for an pyramid floating stair mesh terrain."""

    function = pyramid_floating_stairs_terrain

    box_height: float = MISSING
    """Height of the floating steps."""

    floor_beneath: bool = True
    """Whether to include a floor beneath the floating stairs."""


@configclass
class MeshInvertedPyramidFloatingStairsTerrainCfg(MeshPyramidFloatingStairsTerrainCfg):
    """Configuration for an inverted pyramid floating stair mesh terrain.

    Note:
        This is the same as :class:`MeshPyramidFloatingStairsTerrainCfg` except that
        the steps are inverted.
    """

    function = inverted_pyramid_floating_stairs_terrain

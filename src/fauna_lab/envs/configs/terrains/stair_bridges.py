# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Functions and configurations to generate stair bridges terrain.

Each tile is a continuous flat floor (top surface at z=0) with ascending stair bridges arching
upward from a central region toward the tile edges along the cardinal directions (N, S, E, W).
The floor spans the whole tile, so adjacent tiles join into a seamless ground plane with no
dropoff. When tiles are placed adjacently, opposing ascending stairs form complete arch bridges
spanning the floor between tile centers.
"""

from __future__ import annotations

import numpy as np
import trimesh
from isaaclab.terrains.trimesh.mesh_terrains_cfg import SubTerrainBaseCfg
from isaaclab.utils import configclass


def stair_bridges_terrain(
    difficulty: float, cfg: MeshStairBridgesTerrainCfg
) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Generate a continuous flat floor with narrow stair bridges arching over it.

    Each tile is a full-tile flat floor (top surface at z=0). A flat central
    region is left clear, and four stair bridges ascend from the edges of that
    region toward the tile edges along the cardinal directions (N, S, E, W),
    leveling off to a flat landing at the top. Because the floor spans the whole
    tile, the central region and the gaps beside the bridges are all backed by
    ground, so tiling adjacent copies produces a seamless floor with no dropoff
    to infinity. When tiles are placed adjacently, opposing bridges form arch-like
    connections: up from one tile center, flat at the peak, down to the next.

    The bridge width scales inversely with difficulty (wider = easier). Step
    height scales with difficulty (taller steps = harder).

    Args:
        difficulty: The difficulty of the terrain (0 to 1).
        cfg: The configuration for the terrain.

    Returns:
        A tuple containing the tri-mesh list and the origin of the terrain (in m).
    """
    # Resolve difficulty-scaled parameters
    step_height = cfg.step_height_range[0] + difficulty * (cfg.step_height_range[1] - cfg.step_height_range[0])
    # Bridge width: wider at low difficulty (easier), narrower at high difficulty (harder)
    bridge_width = cfg.bridge_width_range[1] - difficulty * (cfg.bridge_width_range[1] - cfg.bridge_width_range[0])

    cx, cy = 0.5 * cfg.size[0], 0.5 * cfg.size[1]
    half_island = cfg.island_size / 2.0

    meshes_list = []

    # --- Floor platform (top surface at z=0) ---
    # Spans the full tile so the central island and the gaps between bridges are all backed by
    # floor. Tiling adjacent copies yields a seamless ground plane with no dropoff to infinity.
    floor_dims = (cfg.size[0], cfg.size[1], cfg.island_thickness)
    floor_pos = (cx, cy, -cfg.island_thickness / 2.0)
    meshes_list.append(trimesh.creation.box(floor_dims, trimesh.transformations.translation_matrix(floor_pos)))

    # --- Bridges ---
    # Bridge length from island edge to tile edge
    bridge_length_x = (cfg.size[0] - cfg.island_size) / 2.0
    bridge_length_y = (cfg.size[1] - cfg.island_size) / 2.0

    # East / West bridges (along X axis)
    if bridge_length_x > 0:
        num_steps_x = max(1, round(bridge_length_x / cfg.step_width))
        actual_sw_x = bridge_length_x / num_steps_x
        flat_count_x = min(cfg.flat_top_steps, num_steps_x)
        ascending_x = (num_steps_x - flat_count_x + 1) // 2
        peak_x = ascending_x * step_height

        island_east = cx + half_island
        island_west = cx - half_island

        for k in range(num_steps_x):
            if k < ascending_x:
                h = (k + 1) * step_height
            elif k < ascending_x + flat_count_x:
                h = peak_x
            else:
                h = (num_steps_x - k) * step_height
            box_dims = (actual_sw_x, bridge_width, h)

            # East bridge (positive X)
            pos_e = (island_east + (k + 0.5) * actual_sw_x, cy, h / 2.0)
            meshes_list.append(trimesh.creation.box(box_dims, trimesh.transformations.translation_matrix(pos_e)))

            # West bridge (negative X)
            pos_w = (island_west - (k + 0.5) * actual_sw_x, cy, h / 2.0)
            meshes_list.append(trimesh.creation.box(box_dims, trimesh.transformations.translation_matrix(pos_w)))

    # North / South bridges (along Y axis)
    if bridge_length_y > 0:
        num_steps_y = max(1, round(bridge_length_y / cfg.step_width))
        actual_sw_y = bridge_length_y / num_steps_y
        flat_count_y = min(cfg.flat_top_steps, num_steps_y)
        ascending_y = (num_steps_y - flat_count_y + 1) // 2
        peak_y = ascending_y * step_height

        island_north = cy + half_island
        island_south = cy - half_island

        for k in range(num_steps_y):
            if k < ascending_y:
                h = (k + 1) * step_height
            elif k < ascending_y + flat_count_y:
                h = peak_y
            else:
                h = (num_steps_y - k) * step_height
            box_dims = (bridge_width, actual_sw_y, h)

            # North bridge (positive Y)
            pos_n = (cx, island_north + (k + 0.5) * actual_sw_y, h / 2.0)
            meshes_list.append(trimesh.creation.box(box_dims, trimesh.transformations.translation_matrix(pos_n)))

            # South bridge (negative Y)
            pos_s = (cx, island_south - (k + 0.5) * actual_sw_y, h / 2.0)
            meshes_list.append(trimesh.creation.box(box_dims, trimesh.transformations.translation_matrix(pos_s)))

    # Origin at the floor surface in the center of the tile
    origin = np.array([cx, cy, 0.0])

    return meshes_list, origin


@configclass
class MeshStairBridgesTerrainCfg(SubTerrainBaseCfg):
    """Configuration for a stair bridges mesh terrain.

    Each tile is a continuous full-tile flat floor with narrow ascending stair
    bridges arching upward from a clear central region toward the tile edges
    along the four cardinal directions. Because the floor spans the whole tile,
    there is no dropoff between bridges or between adjacent tiles. When tiles are
    tiled together, opposing ascending stairs form complete arch bridges spanning
    the floor between tile centers.

    The clear central region is a square of side ``island_size`` at the tile
    center; the bridge span along each axis equals ``(size - island_size) / 2``,
    where ``size`` is set on the parent ``TerrainGeneratorCfg``.
    """

    function = stair_bridges_terrain

    step_height_range: tuple[float, float] = (0.025, 0.2)
    """Min and max step height (m). Difficulty interpolates within this range."""

    step_width: float = 0.25
    """Nominal horizontal depth of each stair tread (m).

    Adjusted slightly so that the stairs exactly fill the bridge length."""

    island_size: float = 2.0
    """Side length of the square clear (flat) region at the tile center (m).

    The bridges ascend from the edges of this region toward the tile edges."""

    island_thickness: float = 0.2
    """Thickness / depth of the floor platform (m)."""

    bridge_width_range: tuple[float, float] = (0.8, 2.0)
    """Min and max bridge width (m).

    At difficulty=0 bridges are at max width (easiest);
    at difficulty=1 bridges are at min width (hardest)."""

    flat_top_steps: int = 2
    """Number of steps at the peak of each bridge that remain flat.

    Each bridge forms a complete arch (ascending, flat, descending) within the
    span from the island edge to the tile edge. This parameter controls how
    many steps at the apex stay at peak height before descending."""

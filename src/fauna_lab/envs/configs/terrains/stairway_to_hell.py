# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Descending stairs terrain generator.

A tile is a run of equal-length segments along X, each laid out as
``[top landing][flight][bottom landing]``.  Width, step height, step depth, and
step count are randomised per segment; stairs only go down.

Tiles chain along each grid column.  Row 0 starts at the column's total
descent, so the last row ends at ``z = 0``.  A tile's starting height is
replayed from the rows before it, keyed on the integer row index so Isaac Lab's
difficulty jitter cannot desync it.

A segment can get a side floor (``percentage_side_floor``): a slab level with
its bottom landing that extends ``side_floor_width`` past the steps on each
side, so the flight ends on flat ground.

A segment can also get one static obstacle (``obstacles``) and walls along its edges (``obstacles``, or
``walls`` in their place), see :mod:`~fauna_lab.envs.configs.terrains.stair_obstacles`.

The robot spawns on the first segment's bottom landing, at the foot of the
tile's first flight.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import trimesh
from isaaclab.terrains.trimesh.mesh_terrains_cfg import SubTerrainBaseCfg
from isaaclab.utils import configclass

from .stair_obstacles import (
    StairObstaclesCfg,
    StairWallsCfg,
    Tread,
    obstacle_rng,
    segment_obstacle_meshes,
    segment_wall_meshes,
    tile_lane_side,
    tile_walls,
)

# Minimum box height, so surfaces at z = 0 are slabs rather than zero-height boxes.
_MIN_COLUMN_THICKNESS = 0.1


class _Segment(NamedTuple):
    width: float
    num_steps: int
    step_depth: float
    step_height: float
    place_side_floor: bool


def _draw_tile_segments(
    row_idx: int,
    cfg: MeshDescendingStairsTerrainCfg,
    segment_length: float,
    num_segments: int,
) -> list[_Segment]:
    """Draw the parameters of every segment in one tile.

    Shared by the mesh builder and the height replay, so the two always agree.

    Args:
        row_idx: Integer row index in the terrain grid (0 to num_rows-1).
        cfg: Terrain configuration.
        segment_length: Actual segment length along X (m).
        num_segments: Number of segments in the tile.

    Returns:
        One :class:`_Segment` per segment, in order along X.
    """
    # A 2-element seed: ``variant_seed + row_idx`` would alias (variant s, row r+1) with (variant s+1, row r).
    rng = np.random.default_rng([cfg.variant_seed, row_idx])
    canonical_diff = row_idx / max(cfg.num_rows - 1, 1)
    base_step_height = cfg.step_height_range[0] + canonical_diff * (cfg.step_height_range[1] - cfg.step_height_range[0])
    flight_budget = segment_length - cfg.min_landing_length - cfg.top_landing_length

    segments: list[_Segment] = []
    for _seg_idx in range(num_segments):
        width = float(rng.uniform(cfg.width_range[0], cfg.width_range[1]))
        num_steps = int(rng.integers(cfg.steps_range[0], cfg.steps_range[1] + 1))

        # Reduce steps if minimum step depth cannot fit beside the landings
        max_step_depth = flight_budget / num_steps
        while num_steps > 1 and max_step_depth < cfg.step_depth_range[0]:
            num_steps -= 1
            max_step_depth = flight_budget / num_steps

        step_depth_hi = min(cfg.step_depth_range[1], max_step_depth)
        step_depth_lo = min(cfg.step_depth_range[0], step_depth_hi)
        step_depth = float(rng.uniform(step_depth_lo, step_depth_hi))

        # Per-segment step height: base ± X%, clipped to range
        randomization_percent = 0.05
        step_height = float(
            rng.uniform(base_step_height * (1 - randomization_percent), base_step_height * (1 + randomization_percent))
        )
        step_height = float(
            np.clip(
                step_height,
                cfg.step_height_range[0],
                cfg.step_height_range[1],
            )
        )

        # Drawn unconditionally so the probability toggles floors without reshuffling the terrain.
        place_side_floor = float(rng.random()) < cfg.percentage_side_floor

        segments.append(_Segment(width, num_steps, step_depth, step_height, place_side_floor))

    return segments


def _compute_tile_height_loss(
    row_idx: int,
    cfg: MeshDescendingStairsTerrainCfg,
    segment_length: float,
    num_segments: int,
) -> float:
    """Return one tile's total height loss without building its meshes.

    Args:
        row_idx: Integer row index in the terrain grid (0 to num_rows-1).
        cfg: Terrain configuration.
        segment_length: Actual segment length along X (m).
        num_segments: Number of segments in the tile.

    Returns:
        Total height lost (positive value) across all segments in this tile.
    """
    segments = _draw_tile_segments(row_idx, cfg, segment_length, num_segments)
    return sum(seg.num_steps * seg.step_height for seg in segments)


def _solid_column(x_center: float, x_length: float, width: float, center_y: float, top: float) -> trimesh.Trimesh:
    """Axis-aligned box from ``z = 0`` up to ``top``, at least ``_MIN_COLUMN_THICKNESS`` thick."""
    height = max(top, _MIN_COLUMN_THICKNESS)
    return trimesh.creation.box(
        (x_length, width, height),
        trimesh.transformations.translation_matrix((x_center, center_y, top - height / 2.0)),
    )


def _generate_tile_segments(
    row_idx: int,
    cfg: MeshDescendingStairsTerrainCfg,
    segment_length: float,
    num_segments: int,
    center_y: float,
    starting_height: float,
) -> tuple[list[trimesh.Trimesh], tuple[float, float, float]]:
    """Generate one tile's descending stair segment meshes.

    Args:
        row_idx: Integer row index in the terrain grid (0 to num_rows-1).
        cfg: Terrain configuration.
        segment_length: Actual segment length along X (m).
        num_segments: Number of segments in the tile.
        center_y: Tile centre-Y coordinate (m).
        starting_height: Cumulative height at the start of this tile.

    Returns:
        ``(meshes, first_landing)``, where *first_landing* is the ``(x, y, z)``
        spawn point on the first bottom landing.
    """
    meshes: list[trimesh.Trimesh] = []
    current_height = starting_height
    first_landing: tuple[float, float, float] = (0.0, center_y, starting_height)
    segments = _draw_tile_segments(row_idx, cfg, segment_length, num_segments)
    rng = obstacle_rng(cfg.variant_seed, row_idx) if cfg.obstacles is not None else None
    wall_cfg = cfg.walls if cfg.walls is not None else cfg.obstacles
    walls = None
    if wall_cfg is not None:
        walls = tile_walls(
            wall_cfg,
            cfg.variant_seed,
            row_idx,
            cfg.num_rows,
            [s.width for s in segments],
            lambda idx, seg_idx: _draw_tile_segments(idx, cfg, segment_length, num_segments)[seg_idx].width,
        )

    for seg_idx, seg in enumerate(segments):
        segment_x_start = seg_idx * segment_length
        flight_x_start = segment_x_start + cfg.top_landing_length
        flight_length = seg.num_steps * seg.step_depth
        bottom_landing_length = segment_length - cfg.top_landing_length - flight_length
        treads = [Tread(segment_x_start, flight_x_start, current_height)]

        if cfg.top_landing_length > 0.01:
            landing_center_x = segment_x_start + cfg.top_landing_length / 2.0
            meshes.append(_solid_column(landing_center_x, cfg.top_landing_length, seg.width, center_y, current_height))

        for step_idx in range(seg.num_steps):
            current_height -= seg.step_height
            step_center_x = flight_x_start + (step_idx + 0.5) * seg.step_depth
            meshes.append(_solid_column(step_center_x, seg.step_depth, seg.width, center_y, current_height))
            treads.append(
                Tread(step_center_x - seg.step_depth / 2.0, step_center_x + seg.step_depth / 2.0, current_height)
            )

        treads.append(Tread(flight_x_start + flight_length, segment_x_start + segment_length, current_height))
        if bottom_landing_length > 0.01:
            landing_center_x = flight_x_start + flight_length + bottom_landing_length / 2.0
            meshes.append(_solid_column(landing_center_x, bottom_landing_length, seg.width, center_y, current_height))
            if seg_idx == 0:
                spawn_x = landing_center_x
                if cfg.spawn_distance_to_flight is not None:
                    next_flight_x_start = segment_x_start + segment_length + cfg.top_landing_length
                    spawn_x = max(landing_center_x, next_flight_x_start - cfg.spawn_distance_to_flight)
                first_landing = (spawn_x, center_y, current_height)

        # Level with the bottom landing; at the flight top it would bury the steps.
        if seg.place_side_floor and cfg.side_floor_width > 0.0:
            floor_width = seg.width + 2.0 * cfg.side_floor_width
            floor_center_x = segment_x_start + segment_length / 2.0
            meshes.append(_solid_column(floor_center_x, segment_length, floor_width, center_y, current_height))

        if rng is not None:
            min_x = first_landing[0] + cfg.obstacles.spawn_clearance
            lane_side = None
            if cfg.obstacles.alternate_sides:
                lane_side = tile_lane_side(cfg.variant_seed, row_idx) * (-1.0) ** seg_idx
            meshes += segment_obstacle_meshes(rng, cfg.obstacles, treads, center_y, seg.width, min_x, lane_side)

        if walls is not None:
            meshes += segment_wall_meshes(wall_cfg, treads, center_y, *walls[seg_idx : seg_idx + 3])

    return meshes, first_landing


def descending_stairs_terrain(
    difficulty: float, cfg: MeshDescendingStairsTerrainCfg
) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Generate a descending-only stairs terrain tile.

    Args:
        difficulty: Terrain difficulty (0 to 1).
        cfg: Configuration for the terrain.

    Returns:
        ``(meshes, origin)``, where the origin is the spawn point on the first bottom landing.
    """
    tile_x = cfg.size[0]
    tile_y = cfg.size[1]
    center_y = tile_y / 2.0

    num_segments = max(1, round(tile_x / cfg.segment_length))
    segment_length = tile_x / num_segments

    # Isaac Lab passes difficulty = (row + uniform()) / num_rows.
    row_idx = min(int(difficulty * cfg.num_rows), cfg.num_rows - 1)

    # Row 0 starts at the column's total descent, so the last row ends at z = 0.
    total_descent = 0.0
    for r in range(cfg.num_rows):
        total_descent += _compute_tile_height_loss(r, cfg, segment_length, num_segments)

    starting_height = total_descent
    for prev_row in range(row_idx):
        starting_height -= _compute_tile_height_loss(prev_row, cfg, segment_length, num_segments)

    meshes, first_landing = _generate_tile_segments(
        row_idx,
        cfg,
        segment_length,
        num_segments,
        center_y,
        starting_height,
    )

    origin = np.array(first_landing)
    return meshes, origin


@configclass
class MeshDescendingStairsTerrainCfg(SubTerrainBaseCfg):
    """Configuration for descending stairs terrain."""

    function = descending_stairs_terrain

    num_rows: int = 10
    """Number of grid rows; must match ``TerrainGeneratorCfg.num_rows`` for the rows to chain."""

    segment_length: float = 3.0
    """Target segment length along X (m), adjusted so a whole number of segments fills the tile."""

    width_range: tuple[float, float] = (0.6, 2.0)
    """Min and max width in Y (m), drawn per segment and shared by its steps and landings."""

    step_height_range: tuple[float, float] = (0.12, 0.2)
    """Min and max step height (m).  Difficulty interpolates within this range.

    Per segment the actual step height varies by ``randomization_percent``
    around the difficulty-interpolated value, clipped to this range."""

    step_depth_range: tuple[float, float] = (0.20, 0.30)
    """Min and max horizontal depth (X extent) of each stair tread (m)."""

    steps_range: tuple[int, int] = (3, 6)
    """Min and max number of descending steps per stair segment."""

    min_landing_length: float = 0.5
    """Minimum bottom-landing length (m); a flight drops steps until it fits."""

    top_landing_length: float = 0.0
    """Length of the step-width landing at the top of each flight (m).

    At ``0`` the flight starts straight from the previous segment's bottom landing."""

    side_floor_width: float = 2.0
    """Extent of a side floor beyond the steps on each side in Y (m); ``0`` disables side floors."""

    percentage_side_floor: float = 0.0
    """Probability in ``[0, 1]`` that a segment gets a side floor.

    Changing it only toggles side floors; the rest of the terrain stays the same."""

    obstacles: StairObstaclesCfg | None = None
    """Static obstacles on the stairs; ``None`` places none. They do not change the stairs."""

    walls: StairWallsCfg | None = None
    """Walls along the stair edges, which replace those of ``obstacles``; ``None`` adds none. They do not change
    the stairs."""

    variant_seed: int = 0
    """Per-column RNG seed, combined with the row index; use a distinct value per sub-terrain.

    Not named ``seed``: ``TerrainGenerator`` overwrites a sub-terrain's ``seed`` with its own."""

    spawn_distance_to_flight: float | None = None
    """Distance (m) along X from the spawn point to the first stair edge ahead of it.

    ``None`` spawns at the centre of the first bottom landing; the spawn never moves back past that centre."""

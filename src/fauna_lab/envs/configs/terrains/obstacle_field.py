# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where the terrain's static obstacles stand, recorded while the terrain is generated.

Isaac Lab merges every sub-terrain into one collider, so after generation an obstacle is only
triangles, and no contact query tells it apart from the stairs under it. The generator here
keeps the volume of every obstacle part, and the box of every wall along the stairs, instead (see
:mod:`~fauna_lab.envs.configs.terrains.stair_obstacles`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from isaaclab.terrains import TerrainGenerator, TerrainGeneratorCfg
from isaaclab.terrains.terrain_generator_cfg import SubTerrainBaseCfg
from isaaclab.utils import configclass

from .stair_obstacles import OBSTACLE_KEY, OBSTACLE_PART_KEY, WALL_KEY, ObstaclePart, StairObstacle, StairWall


@dataclass
class ObstacleField:
    """Obstacle parts in world coordinates, bucketed by terrain tile."""

    parts: np.ndarray
    """``(num_rows, num_cols, max_parts, 5)`` :class:`ObstaclePart` rows; unused slots have radius 0."""

    tile_size: tuple[float, float]
    """Sub-terrain size (m)."""

    obstacles: np.ndarray | None = None
    """``(num_rows, num_cols, max_obstacles, 6)`` :class:`StairObstacle` rows; unused slots have radius 0."""

    walls: np.ndarray | None = None
    """``(num_rows, num_cols, max_walls, 6)`` :class:`StairWall` rows; unused slots are all zero."""

    def tile_indices(self, x, y):
        """Row and column of the tile containing each world ``(x, y)``, clamped to the grid.

        Takes NumPy arrays or Torch tensors and returns indices in the input's dtype.
        """
        num_rows, num_cols = self.parts.shape[:2]
        row = (x / self.tile_size[0] + num_rows / 2.0) // 1
        col = (y / self.tile_size[1] + num_cols / 2.0) // 1
        return row.clip(0, num_rows - 1), col.clip(0, num_cols - 1)

    def parts_near_tiles(self, pad: float) -> np.ndarray:
        """Per tile, every part whose footprint comes within ``pad`` of the tile, its own and its neighbours'.

        Returns ``(num_rows, num_cols, max_parts, 5)`` rows; unused slots have radius 0.
        """
        return self._near_tiles(self.parts, pad)

    def obstacles_near_tiles(self, pad: float) -> np.ndarray:
        """:meth:`parts_near_tiles` for whole obstacles: ``(num_rows, num_cols, max_obstacles, 6)`` rows."""
        return self._near_tiles(self._require_obstacles(), pad)

    def walls_near_tiles(self, pad: float) -> np.ndarray:
        """:meth:`parts_near_tiles` for walls: ``(num_rows, num_cols, max_walls, 6)`` rows, unused slots all zero."""
        if self.walls is None:
            raise RuntimeError("This obstacle field records no walls.")
        return self._near_tiles(self.walls, pad, boxes=True)

    def _require_obstacles(self) -> np.ndarray:
        if self.obstacles is None:
            raise RuntimeError("This obstacle field records parts only, not whole obstacles and their lanes.")
        return self.obstacles

    def _near_tiles(self, rows: np.ndarray, pad: float, boxes: bool = False) -> np.ndarray:
        """Per tile, the ``rows`` whose footprint comes within ``pad`` of the tile.

        A footprint is the disk of a row's center x, center y and radius, its first three fields, or with ``boxes``
        the rectangle of a :class:`StairWall` row's X and Y bounds.
        """
        num_rows, num_cols = rows.shape[:2]
        size_x, size_y = self.tile_size
        occupied = rows.reshape(-1, rows.shape[-1])
        if boxes:
            occupied = occupied[occupied[:, 5] > occupied[:, 4]]
            x_lo, x_hi, y_lo, y_hi = occupied[:, :4].T
            radius = 0.0
        else:
            occupied = occupied[occupied[:, 2] > 0.0]
            x_lo = x_hi = occupied[:, 0]
            y_lo = y_hi = occupied[:, 1]
            radius = occupied[:, 2]
        near = []
        for row, col in np.ndindex(num_rows, num_cols):
            x0 = size_x * (row - num_rows / 2.0)
            y0 = size_y * (col - num_cols / 2.0)
            dx = np.maximum(np.maximum(x0 - x_hi, x_lo - (x0 + size_x)), 0.0)
            dy = np.maximum(np.maximum(y0 - y_hi, y_lo - (y0 + size_y)), 0.0)
            near.append(occupied[np.hypot(dx, dy) - radius <= pad])
        out = np.zeros((num_rows * num_cols, max(max(len(n) for n in near), 1), rows.shape[-1]))
        for tile, tile_rows in enumerate(near):
            out[tile, : len(tile_rows)] = tile_rows
        return out.reshape(num_rows, num_cols, *out.shape[1:])

    def distance_grid(self, resolution: float, max_distance: float) -> tuple[np.ndarray, tuple[float, float]]:
        """Horizontal distance from each cell center of a grid over all tiles to the nearest part footprint.

        Part heights are ignored: each part counts as a full-height vertical prism over its footprint.
        Cells inside a footprint read 0, and distances are clipped at ``max_distance``.

        Returns:
            ``(num_x, num_y)`` float32 distances (m), and the world ``(x, y)`` of cell ``[0, 0]``'s center;
            cell ``[i, j]`` is centered ``(i, j) * resolution`` from it.
        """
        num_rows, num_cols = self.parts.shape[:2]
        extent = np.array([num_rows * self.tile_size[0], num_cols * self.tile_size[1]])
        shape = np.ceil(extent / resolution - 1e-6).astype(int)
        origin = 0.5 * (resolution - extent)
        grid = np.full(shape, max_distance, dtype=np.float32)
        occupied = self.parts.reshape(-1, self.parts.shape[-1])
        occupied = occupied[occupied[:, 2] > 0.0]
        centers, radii = occupied[:, :2], occupied[:, 2]
        # Each part updates only the box of cells it can bring below max_distance.
        reach = (radii + max_distance)[:, None]
        lows = np.clip(np.ceil((centers - reach - origin) / resolution), 0, shape).astype(int)
        highs = np.clip(np.floor((centers + reach - origin) / resolution) + 1, 0, shape).astype(int)
        for (center_x, center_y), radius, (i0, j0), (i1, j1) in zip(centers, radii, lows, highs, strict=True):
            x = origin[0] + resolution * np.arange(i0, i1)
            y = origin[1] + resolution * np.arange(j0, j1)
            window = grid[i0:i1, j0:j1]
            np.minimum(window, np.hypot(x[:, None] - center_x, y - center_y) - radius, out=window)
        return np.maximum(grid, 0.0, out=grid), (float(origin[0]), float(origin[1]))


class ObstacleTerrainGenerator(TerrainGenerator):
    """Terrain generator that publishes an :class:`ObstacleField` on ``cfg.obstacle_field``.

    A tile's parts come from running its terrain function again, which is pure in
    ``(difficulty, cfg)``, and reading its part meshes' metadata. The field goes on the config
    because the terrain importer keeps the config and drops the generator.
    """

    cfg: ObstacleTerrainGeneratorCfg

    def __init__(self, cfg: ObstacleTerrainGeneratorCfg, device: str = "cpu"):
        if cfg.use_cache:
            raise ValueError(
                "A cached tile mesh could hold other obstacles than the ones recorded; set use_cache=False."
            )
        # The base __init__ builds every tile, so the buffers must exist before it runs.
        self._pending_parts: list[ObstaclePart] = []
        self._pending_obstacles: list[StairObstacle] = []
        self._pending_walls: list[StairWall] = []
        self._tile_parts: dict[tuple[int, int], list[ObstaclePart]] = {}
        self._tile_obstacles: dict[tuple[int, int], list[StairObstacle]] = {}
        self._tile_walls: dict[tuple[int, int], list[StairWall]] = {}
        super().__init__(cfg, device)
        field = self._build_obstacle_field()

        def recorded_obstacle_field() -> ObstacleField:
            return field

        # A getter rather than the field, so config dumps (env.yaml, W&B) record a name, not the arrays.
        self.cfg.obstacle_field = recorded_obstacle_field

    def _get_terrain_mesh(self, difficulty: float, cfg: SubTerrainBaseCfg):
        mesh, origin = super()._get_terrain_mesh(difficulty, cfg)
        probe = cfg.copy()
        probe.difficulty = float(difficulty)
        probe.seed = self.cfg.seed
        meshes, _ = probe.function(difficulty, probe)
        self._pending_parts = [m.metadata[OBSTACLE_PART_KEY] for m in meshes if OBSTACLE_PART_KEY in m.metadata]
        self._pending_obstacles = [m.metadata[OBSTACLE_KEY] for m in meshes if OBSTACLE_KEY in m.metadata]
        self._pending_walls = [m.metadata[WALL_KEY] for m in meshes if WALL_KEY in m.metadata]
        return mesh, origin

    def _add_sub_terrain(self, mesh, origin, row: int, col: int, sub_terrain_cfg: SubTerrainBaseCfg):
        super()._add_sub_terrain(mesh, origin, row, col, sub_terrain_cfg)
        # All of Isaac Lab's sub-terrain transforms are XY translations; together they are this offset.
        offset_x = self.cfg.size[0] * (row - self.cfg.num_rows / 2.0)
        offset_y = self.cfg.size[1] * (col - self.cfg.num_cols / 2.0)
        self._tile_parts[row, col] = [
            part._replace(center_x=part.center_x + offset_x, center_y=part.center_y + offset_y)
            for part in self._pending_parts
        ]
        self._tile_obstacles[row, col] = [
            obstacle._replace(
                center_x=obstacle.center_x + offset_x,
                center_y=obstacle.center_y + offset_y,
                lane_y=obstacle.lane_y + offset_y,
            )
            for obstacle in self._pending_obstacles
        ]
        self._tile_walls[row, col] = [
            wall._replace(
                x_min=wall.x_min + offset_x,
                x_max=wall.x_max + offset_x,
                y_min=wall.y_min + offset_y,
                y_max=wall.y_max + offset_y,
            )
            for wall in self._pending_walls
        ]
        self._pending_parts = []
        self._pending_obstacles = []
        self._pending_walls = []

    def _build_obstacle_field(self) -> ObstacleField:
        max_parts = max((len(parts) for parts in self._tile_parts.values()), default=0)
        parts = np.zeros((self.cfg.num_rows, self.cfg.num_cols, max(max_parts, 1), len(ObstaclePart._fields)))
        for (row, col), tile_parts in self._tile_parts.items():
            if tile_parts:
                parts[row, col, : len(tile_parts)] = np.asarray(tile_parts)
        max_obstacles = max((len(o) for o in self._tile_obstacles.values()), default=0)
        obstacles = np.zeros((self.cfg.num_rows, self.cfg.num_cols, max(max_obstacles, 1), len(StairObstacle._fields)))
        for (row, col), tile_obstacles in self._tile_obstacles.items():
            if tile_obstacles:
                obstacles[row, col, : len(tile_obstacles)] = np.asarray(tile_obstacles)
        max_walls = max((len(w) for w in self._tile_walls.values()), default=0)
        walls = np.zeros((self.cfg.num_rows, self.cfg.num_cols, max(max_walls, 1), len(StairWall._fields)))
        for (row, col), tile_walls in self._tile_walls.items():
            if tile_walls:
                walls[row, col, : len(tile_walls)] = np.asarray(tile_walls)
        return ObstacleField(parts=parts, tile_size=tuple(self.cfg.size), obstacles=obstacles, walls=walls)


@configclass
class ObstacleTerrainGeneratorCfg(TerrainGeneratorCfg):
    """Generator config whose terrain also reports where its obstacles stand."""

    class_type: type = ObstacleTerrainGenerator

    obstacle_field: Callable[[], ObstacleField] | None = None
    """Set by the generator; returns the obstacles it placed. ``None`` until the terrain is built."""

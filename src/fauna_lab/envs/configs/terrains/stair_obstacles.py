# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Static obstacles standing on a staircase: people-shaped figures and plain cylinders.

A stair segment gets at most one obstacle, or a gate of two side by side. Obstacles stand on the
treads, inside the stair width, clear of the segment's ends and the spawn point. A single obstacle
leaves a lane at least ``min_passage_width`` wide on one side; a gate leaves the gap between its two.

An obstacle is a set of upright parts: vertical cylinders, and a sphere for a person's head.
Each part mesh stores its volume under ``mesh.metadata[OBSTACLE_PART_KEY]``, which
:class:`~fauna_lab.envs.configs.terrains.obstacle_field.ObstacleTerrainGenerator` collects.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import trimesh
from isaaclab.utils import configclass

OBSTACLE_PART_KEY = "fauna_obstacle_part"
"""Mesh metadata key holding an :class:`ObstaclePart` in the tile frame."""

OBSTACLE_KEY = "fauna_stair_obstacle"
"""Metadata key on an obstacle's first part mesh, holding the :class:`StairObstacle` it belongs to (tile frame)."""

# Third seed element: keeps the obstacle stream apart from the one that shapes the stairs.
_OBSTACLE_STREAM = 1
# A separate stream for a tile's first lane side, so alternating lanes leave the obstacle draws in place.
_LANE_SIDE_STREAM = 2

# Parts reach this far below the lowest tread under them, so no gap opens over a riser.
_EMBED_DEPTH = 0.05

_CYLINDER_SECTIONS = 16

# Person proportions: heights are fractions of the person's height, radii and offsets of the shoulder width.
_HIP_HEIGHT = 0.48
_SHOULDER_HEIGHT = 0.82
_HEAD_RADIUS = 0.06
_LEG_RADIUS = 0.16
_LEG_OFFSET = 0.2
_TORSO_RADIUS = 0.3
_NECK_RADIUS = 0.12


@configclass
class StairObstaclesCfg:
    """Static obstacles on a staircase: at most one per segment, or a gate of two."""

    probability: float = 0.75
    """Probability in ``[0, 1]`` that a segment gets an obstacle, where one fits."""

    cylinder_fraction: float = 0.25
    """Fraction of obstacles that are plain cylinders; the rest are people."""

    height_range: tuple[float, float] = (1.5, 1.9)
    """Min and max obstacle height above the tread under its center (m)."""

    shoulder_width_range: tuple[float, float] = (0.38, 0.5)
    """Min and max shoulder width of a person (m)."""

    cylinder_radius_range: tuple[float, float] = (0.15, 0.3)
    """Min and max radius of a cylinder (m)."""

    min_passage_width: float = 0.8
    """Min free width (m) between the obstacle and one side of the stairs; narrower segments get none."""

    spawn_clearance: float = 1.0
    """Min gap along X (m) from the spawn point to an obstacle; none stands behind it."""

    segment_end_clearance: float = 0.75
    """Min gap along X (m) from either end of the segment to an obstacle.

    The next or previous segment can be narrower, so the robot needs room to move between it and the lane."""

    centered: bool = False
    """Stand a single obstacle over the stair centerline wherever its lane still fits, so passing it
    takes a full lane change."""

    alternate_sides: bool = False
    """Put each segment's lane on the other side from the previous segment's, so consecutive obstacles
    make a slalom. The first segment's side is drawn per tile."""

    gate_fraction: float = 0.0
    """Fraction of obstacle segments wide enough for two obstacles side by side that get a gate: a pair
    at the same X with a gap between them. Narrower segments get a single obstacle."""

    gate_width_range: tuple[float, float] = (0.8, 1.0)
    """Min and max width (m) of the gap between a gate's two obstacles."""


class Tread(NamedTuple):
    """A flat stretch of a segment's walking surface, ``[x_start, x_end)`` along X."""

    x_start: float
    x_end: float
    height: float


class ObstaclePart(NamedTuple):
    """An upright capped cylinder; a sphere is recorded as the cylinder that bounds it."""

    center_x: float
    center_y: float
    radius: float
    bottom: float
    top: float


class StairObstacle(NamedTuple):
    """An obstacle as a whole: a disk covering all its parts, and the free lane beside it."""

    center_x: float
    center_y: float
    radius: float
    """Radius of the disk around the center that covers every part's footprint."""
    floor: float
    """Height of the tread under the center (m)."""
    lane_y: float
    """Y of the middle of the widest free gap across the stairs at the obstacle, between the sides of
    the stairs and the disks of the obstacles there."""
    lane_half_width: float


def obstacle_rng(variant_seed: int, row_idx: int) -> np.random.Generator:
    """RNG for one tile's obstacles."""
    return np.random.default_rng([variant_seed, row_idx, _OBSTACLE_STREAM])


def tile_lane_side(variant_seed: int, row_idx: int) -> float:
    """+1.0 or -1.0: the side of a tile's first lane when lanes alternate (see ``alternate_sides``)."""
    return 1.0 if np.random.default_rng([variant_seed, row_idx, _LANE_SIDE_STREAM]).random() < 0.5 else -1.0


class _Body(NamedTuple):
    """The drawn shape of one obstacle."""

    is_cylinder: bool
    height: float
    shoulder_width: float
    cylinder_radius: float
    yaw: float

    @property
    def radius(self) -> float:
        return self.cylinder_radius if self.is_cylinder else 0.5 * self.shoulder_width


def _draw_body(rng: np.random.Generator, cfg: StairObstaclesCfg) -> _Body:
    return _Body(
        is_cylinder=rng.random() < cfg.cylinder_fraction,
        height=float(rng.uniform(*cfg.height_range)),
        shoulder_width=float(rng.uniform(*cfg.shoulder_width_range)),
        cylinder_radius=float(rng.uniform(*cfg.cylinder_radius_range)),
        yaw=float(rng.uniform(-math.pi, math.pi)),
    )


def segment_obstacle_meshes(
    rng: np.random.Generator,
    cfg: StairObstaclesCfg,
    treads: list[Tread],
    center_y: float,
    width: float,
    min_x: float,
    lane_side: float | None = None,
) -> list[trimesh.Trimesh]:
    """Draw at most one obstacle, or a gate of two, for a segment and build their part meshes.

    Every call with the same ``cfg`` draws the same number of values, so toggling one segment's
    obstacle leaves the others in place.

    Args:
        rng: The tile's obstacle RNG, see :func:`obstacle_rng`.
        cfg: Obstacle configuration.
        treads: The segment's treads in order along X, covering the segment.
        center_y: Stair centre-Y (m).
        width: Stair width in Y (m).
        min_x: Lowest X (m) the obstacle may reach.
        lane_side: Side (+1 or -1) a single obstacle's lane must be on; drawn when ``None``.

    Returns:
        The obstacles' part meshes, or an empty list.
    """
    present = rng.random() < cfg.probability
    is_cylinder = rng.random() < cfg.cylinder_fraction
    height = float(rng.uniform(*cfg.height_range))
    shoulder_width = float(rng.uniform(*cfg.shoulder_width_range))
    cylinder_radius = float(rng.uniform(*cfg.cylinder_radius_range))
    lateral, longitudinal = (float(u) for u in rng.random(2))
    side = 1.0 if rng.random() < 0.5 else -1.0
    yaw = float(rng.uniform(-math.pi, math.pi))
    first = _Body(is_cylinder, height, shoulder_width, cylinder_radius, yaw)
    gate = None
    if cfg.gate_fraction > 0.0:
        use_gate = rng.random() < cfg.gate_fraction
        gap = float(rng.uniform(*cfg.gate_width_range))
        gap_lateral = float(rng.random())
        second = _draw_body(rng, cfg)
        if use_gate:
            gate = (gap, gap_lateral, second)
    if lane_side is not None:
        side = lane_side
    if not present:
        return []

    placed = None
    if gate is not None:
        placed = _place_gate(cfg, treads, center_y, width, min_x, longitudinal, first, *gate)
    if placed is None:
        placed = _place_single(cfg, treads, center_y, width, min_x, lateral, longitudinal, side, first)
    if placed is None:
        return []

    lane_width, lane_y = _widest_gap(center_y, width, [(y, body.radius) for _, y, body in placed])
    meshes = []
    for x, y, body in placed:
        radius = body.radius
        stand = _height_at(treads, x)
        bottom = min(t.height for t in treads if t.x_end > x - radius and t.x_start < x + radius) - _EMBED_DEPTH
        if body.is_cylinder:
            parts = [_cylinder(ObstaclePart(x, y, radius, bottom, stand + body.height))]
        else:
            parts = _person(x, y, body.yaw, body.shoulder_width, stand, body.height, bottom)
        parts[0].metadata[OBSTACLE_KEY] = StairObstacle(x, y, radius, stand, lane_y, 0.5 * lane_width)
        meshes += parts
    return meshes


def _x_range(cfg: StairObstaclesCfg, treads: list[Tread], min_x: float, radius: float) -> tuple[float, float]:
    return (
        max(treads[0].x_start + cfg.segment_end_clearance, min_x) + radius,
        treads[-1].x_end - cfg.segment_end_clearance - radius,
    )


_Placed = list[tuple[float, float, _Body]]


def _place_single(
    cfg: StairObstaclesCfg,
    treads: list[Tread],
    center_y: float,
    width: float,
    min_x: float,
    lateral: float,
    longitudinal: float,
    side: float,
    body: _Body,
) -> _Placed | None:
    """``[(x, y, body)]`` for one obstacle with a lane on ``side``, or ``None`` where none fits."""
    radius = body.radius
    # Offsets toward ``side`` from -max_offset (flush with the far edge) to lane_limit keep
    # the footprint on the stairs and a lane on the ``side`` half.
    max_offset = 0.5 * width - radius
    lane_limit = max_offset - cfg.min_passage_width
    x_lo, x_hi = _x_range(cfg, treads, min_x, radius)
    if lane_limit < -max_offset or x_hi < x_lo:
        return None
    lo, hi = -max_offset, lane_limit
    if cfg.centered and max(lo, -radius) <= min(hi, radius):
        lo, hi = max(lo, -radius), min(hi, radius)
    return [(x_lo + longitudinal * (x_hi - x_lo), center_y + side * (lo + lateral * (hi - lo)), body)]


def _place_gate(
    cfg: StairObstaclesCfg,
    treads: list[Tread],
    center_y: float,
    width: float,
    min_x: float,
    longitudinal: float,
    first: _Body,
    gap: float,
    gap_lateral: float,
    second: _Body,
) -> _Placed | None:
    """``[(x, y, body)]`` for two obstacles at one X with a ``gap`` between them, or ``None`` where they don't fit."""
    x_lo, x_hi = _x_range(cfg, treads, min_x, max(first.radius, second.radius))
    # The gap's middle, relative to the stair centre, keeps ``first`` on its +Y side and ``second``
    # on its -Y side inside the stair width.
    lo = -0.5 * width + 2.0 * second.radius + 0.5 * gap
    hi = 0.5 * width - 2.0 * first.radius - 0.5 * gap
    if hi < lo or x_hi < x_lo:
        return None
    x = x_lo + longitudinal * (x_hi - x_lo)
    middle = center_y + lo + gap_lateral * (hi - lo)
    return [
        (x, middle + 0.5 * gap + first.radius, first),
        (x, middle - 0.5 * gap - second.radius, second),
    ]


def _widest_gap(center_y: float, width: float, disks: list[tuple[float, float]]) -> tuple[float, float]:
    """``(width, middle Y)`` of the widest free interval across the stairs between ``(y, radius)`` disks.

    On a tie the higher-Y interval wins.
    """
    best_width, best_middle = -1.0, 0.0
    low = center_y - 0.5 * width
    for start, end in sorted((y - r, y + r) for y, r in disks):
        if start - low > best_width:
            best_width, best_middle = start - low, 0.5 * (low + start)
        low = max(low, end)
    high = center_y + 0.5 * width
    if high - low >= best_width:
        best_width, best_middle = high - low, 0.5 * (low + high)
    return best_width, best_middle


def _height_at(treads: list[Tread], x: float) -> float:
    for tread in treads:
        if x < tread.x_end:
            return tread.height
    return treads[-1].height


def _person(
    x: float, y: float, yaw: float, shoulder_width: float, stand: float, height: float, bottom: float
) -> list[trimesh.Trimesh]:
    """Two legs, a two-lobed torso, a neck and a head, facing ``yaw``."""
    across_x, across_y = -math.sin(yaw), math.cos(yaw)
    hip = stand + _HIP_HEIGHT * height
    shoulder = stand + _SHOULDER_HEIGHT * height
    head_radius = _HEAD_RADIUS * height
    head_center = stand + height - head_radius

    meshes = []
    for sign in (-1.0, 1.0):
        leg = sign * _LEG_OFFSET * shoulder_width
        torso = sign * (0.5 - _TORSO_RADIUS) * shoulder_width
        meshes.append(
            _cylinder(ObstaclePart(x + leg * across_x, y + leg * across_y, _LEG_RADIUS * shoulder_width, bottom, hip))
        )
        meshes.append(
            _cylinder(
                ObstaclePart(x + torso * across_x, y + torso * across_y, _TORSO_RADIUS * shoulder_width, hip, shoulder)
            )
        )
    meshes.append(_cylinder(ObstaclePart(x, y, _NECK_RADIUS * shoulder_width, shoulder, head_center)))
    meshes.append(_sphere(ObstaclePart(x, y, head_radius, head_center - head_radius, head_center + head_radius)))
    return meshes


def _cylinder(part: ObstaclePart) -> trimesh.Trimesh:
    mesh = trimesh.creation.cylinder(
        radius=part.radius,
        height=part.top - part.bottom,
        sections=_CYLINDER_SECTIONS,
        transform=trimesh.transformations.translation_matrix(
            (part.center_x, part.center_y, 0.5 * (part.bottom + part.top))
        ),
    )
    mesh.metadata[OBSTACLE_PART_KEY] = part
    return mesh


def _sphere(part: ObstaclePart) -> trimesh.Trimesh:
    mesh = trimesh.creation.icosphere(subdivisions=1, radius=part.radius)
    mesh.apply_translation((part.center_x, part.center_y, 0.5 * (part.bottom + part.top)))
    mesh.metadata[OBSTACLE_PART_KEY] = part
    return mesh

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Static obstacles standing on a staircase: people-shaped figures and plain cylinders, and walls along its edges.

A stair segment gets at most one obstacle, or a gate of two side by side. Obstacles stand on the
treads, inside the stair width, clear of the segment's ends and the spawn point. A single obstacle
leaves a lane at least ``min_passage_width`` wide on one side; a gate leaves the gap between its two.

An obstacle is a set of upright parts: vertical cylinders, and a sphere for a person's head.
Each part mesh stores its volume under ``mesh.metadata[OBSTACLE_PART_KEY]``, which
:class:`~fauna_lab.envs.configs.terrains.obstacle_field.ObstacleTerrainGenerator` collects.

A segment can also get a wall along either edge, each side drawn on its own. A wall's inner face is
the stair edge, so the obstacles' lanes stay as they are. The walls of :class:`StairObstaclesCfg` have
flat tops a set height above the segment's highest tread; the top of a :class:`StairWallsCfg` wall runs
a drawn height above the stair's pitch line. Each wall mesh stores the box that bounds it under
``mesh.metadata[WALL_KEY]``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import trimesh
from isaaclab.utils import configclass

OBSTACLE_PART_KEY = "fauna_obstacle_part"
"""Mesh metadata key holding an :class:`ObstaclePart` in the tile frame."""

OBSTACLE_KEY = "fauna_stair_obstacle"
"""Metadata key on an obstacle's first part mesh, holding the :class:`StairObstacle` it belongs to (tile frame)."""

WALL_KEY = "fauna_stair_wall"
"""Mesh metadata key holding a wall's :class:`StairWall` in the tile frame."""

# Third seed element: keeps the obstacle stream apart from the one that shapes the stairs.
_OBSTACLE_STREAM = 1
# A separate stream for a tile's first lane side, so alternating lanes leave the obstacle draws in place.
_LANE_SIDE_STREAM = 2
_WALL_STREAM = 3

# Parts reach this far below the lowest tread under them, so no gap opens over a riser; walls this far below the ground.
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
    """Static obstacles on a staircase: at most one per segment, or a gate of two, and walls along its edges."""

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

    wall_probability: float = 0.5
    """Probability in ``[0, 1]`` that a segment gets a wall along its left (+Y) edge; its right edge is drawn on
    its own. Changing it only toggles walls; the stairs and obstacles stay the same."""

    wall_height: float = 2.0
    """Height (m) of a wall's top above its segment's highest tread."""

    wall_thickness: float = 0.15
    """Thickness (m) of a wall across the stairs."""


@configclass
class StairWallsCfg:
    """Walls along the edges of a staircase, each side of each segment drawn on its own."""

    probability: float = 0.7
    """Probability in ``[0, 1]`` that a segment gets a wall along its left (+Y) edge; its right edge is drawn on
    its own. Changing it only toggles walls; the stairs and the other walls' heights stay the same."""

    height_range: tuple[float, float] = (1.0, 4.0)
    """Min and max height (m) of a wall's top above the stair's pitch line, drawn per wall."""

    thickness: float = 0.15
    """Thickness (m) of a wall across the stairs."""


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


class StairWall(NamedTuple):
    """An axis-aligned box: a segment's wall along one stair edge, or a transverse piece joining it to the next.

    A wall whose top follows the pitch line (:class:`StairWallsCfg`) records the box that bounds it."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    bottom: float
    top: float


class _SegmentWalls(NamedTuple):
    """A segment's stair width (m), and the heights (m) of its walls along its left (+Y) and its right edge, ``None``
    where it has none."""

    width: float
    heights: tuple[float | None, float | None]


def obstacle_rng(variant_seed: int, row_idx: int) -> np.random.Generator:
    """RNG for one tile's obstacles."""
    return np.random.default_rng([variant_seed, row_idx, _OBSTACLE_STREAM])


def tile_lane_side(variant_seed: int, row_idx: int) -> float:
    """+1.0 or -1.0: the side of a tile's first lane when lanes alternate (see ``alternate_sides``)."""
    return 1.0 if np.random.default_rng([variant_seed, row_idx, _LANE_SIDE_STREAM]).random() < 0.5 else -1.0


def _segment_walls(
    cfg: StairObstaclesCfg | StairWallsCfg, variant_seed: int, row_idx: int, seg_idx: int
) -> tuple[float | None, float | None]:
    """Heights (m) of a segment's walls along its left (+Y) and its right edge, ``None`` where it has none."""
    rng = np.random.default_rng([variant_seed, row_idx, _WALL_STREAM, seg_idx])
    if isinstance(cfg, StairWallsCfg):
        present = rng.random(2) < cfg.probability
        heights = rng.uniform(*cfg.height_range, size=2)
    else:
        present = rng.random(2) < cfg.wall_probability
        heights = (cfg.wall_height, cfg.wall_height)
    return tuple(float(h) if p else None for p, h in zip(present, heights, strict=True))


def tile_walls(
    cfg: StairObstaclesCfg | StairWallsCfg,
    variant_seed: int,
    row_idx: int,
    num_rows: int,
    widths: list[float],
    segment_width: Callable[[int, int], float],
) -> list[_SegmentWalls | None]:
    """The :class:`_SegmentWalls` of a tile's segments in order along X, between those of the previous row's last
    segment and the next row's first, which continue the stairs; ``None`` past the grid.

    ``widths`` are the stair widths of the tile's segments, and ``segment_width(idx, seg_idx)`` gives that of segment
    ``seg_idx`` in row ``idx``.
    """

    def neighbour(idx: int, seg_idx: int) -> _SegmentWalls | None:
        if not 0 <= idx < num_rows:
            return None
        return _SegmentWalls(segment_width(idx, seg_idx), _segment_walls(cfg, variant_seed, idx, seg_idx))

    own = [_SegmentWalls(width, _segment_walls(cfg, variant_seed, row_idx, i)) for i, width in enumerate(widths)]
    return [neighbour(row_idx - 1, len(widths) - 1), *own, neighbour(row_idx + 1, 0)]


def _pitch_line(treads: list[Tread]) -> tuple[np.ndarray, np.ndarray]:
    """``(x, z)`` corners of a segment's pitch line, from its first tread's start to its last tread's end.

    Along the flight it runs through the nosings; past them it is level with the landings. The flight's steps are
    equal, so the first riser and the tread above or below it set the grade.
    """
    low, high = min(t.height for t in treads), max(t.height for t in treads)
    x = [treads[0].x_start, treads[-1].x_end]
    risers = [(a, b) for a, b in zip(treads, treads[1:], strict=False) if a.height != b.height]
    if not risers:
        return np.array(x), np.full(2, high)
    a, b = risers[0]
    grade = (b.height - a.height) / (b.x_end - b.x_start)
    nosing_x, nosing_z = a.x_end, max(a.height, b.height)
    x += [nosing_x + (level - nosing_z) / grade for level in (low, high)]
    x = np.unique(np.clip(x, x[0], x[1]))
    return x, np.clip(nosing_z + grade * (x - nosing_x), low, high)


def segment_wall_meshes(
    cfg: StairObstaclesCfg | StairWallsCfg,
    treads: list[Tread],
    center_y: float,
    before: _SegmentWalls | None,
    segment: _SegmentWalls,
    after: _SegmentWalls | None,
) -> list[trimesh.Trimesh]:
    """Build a segment's walls, and the transverse pieces that join them to the walls before and after it.

    A wall's inner face is the stair edge. It reaches from just below the ground the stairs stand on, through any
    side floor, to its height above the segment's highest tread, or with a :class:`StairWallsCfg` above the
    segment's pitch line. Where the segment before or after is wider and has a wall on the same side, a piece
    across this segment's end, outside both stairs, closes the gap at the greater of the two walls' heights; where
    it is narrower, the piece is in that segment's footprint and built with its walls.

    Args:
        cfg: Obstacle or wall configuration.
        treads: The segment's treads in order along X, covering the segment.
        center_y: Stair centre-Y (m).
        before: The segment before it along the stairs, ``None`` if there is none.
        segment: The segment's width and walls.
        after: The segment after it along the stairs, ``None`` if there is none.

    Returns:
        The wall meshes, or an empty list.
    """
    width, heights = segment
    x_start, x_end = treads[0].x_start, treads[-1].x_end
    bottom = min(0.0, *(t.height for t in treads)) - _EMBED_DEPTH
    if isinstance(cfg, StairWallsCfg):
        thickness = cfg.thickness
        pitch = _pitch_line(treads)

        def wall(x_min: float, x_max: float, y_a: float, y_b: float, height: float) -> trimesh.Trimesh:
            return _pitched_wall(pitch, x_min, x_max, y_a, y_b, bottom, height)

    else:
        thickness = cfg.wall_thickness
        highest = max(t.height for t in treads)

        def wall(x_min: float, x_max: float, y_a: float, y_b: float, height: float) -> trimesh.Trimesh:
            return _wall(x_min, x_max, y_a, y_b, bottom, highest + height)

    meshes = []
    for side_idx, side in enumerate((1.0, -1.0)):
        height = heights[side_idx]
        if height is None:
            continue
        edge = center_y + side * 0.5 * width
        meshes.append(wall(x_start, x_end, edge, edge + side * thickness, height))
        for neighbour, x_lo in ((before, x_start), (after, x_end - thickness)):
            if neighbour is not None and neighbour.width > width and neighbour.heights[side_idx] is not None:
                outer = center_y + side * (0.5 * neighbour.width + thickness)
                meshes.append(wall(x_lo, x_lo + thickness, edge, outer, max(height, neighbour.heights[side_idx])))
    return meshes


def _wall(x_min: float, x_max: float, y_a: float, y_b: float, bottom: float, top: float) -> trimesh.Trimesh:
    wall = StairWall(x_min, x_max, min(y_a, y_b), max(y_a, y_b), bottom, top)
    mesh = trimesh.creation.box(
        (x_max - x_min, wall.y_max - wall.y_min, top - bottom),
        trimesh.transformations.translation_matrix(
            (0.5 * (x_min + x_max), 0.5 * (wall.y_min + wall.y_max), 0.5 * (bottom + top))
        ),
    )
    mesh.metadata[WALL_KEY] = wall
    return mesh


def _pitched_wall(
    pitch: tuple[np.ndarray, np.ndarray],
    x_min: float,
    x_max: float,
    y_a: float,
    y_b: float,
    bottom: float,
    height: float,
) -> trimesh.Trimesh:
    """Closed slab over ``[x_min, x_max]`` x ``[y_a, y_b]`` from ``bottom`` up to ``height`` above the pitch line."""
    pitch_x, pitch_z = pitch
    x = np.concatenate(([x_min], pitch_x[(pitch_x > x_min) & (pitch_x < x_max)], [x_max]))
    top = np.interp(x, pitch_x, pitch_z) + height
    y_min, y_max = min(y_a, y_b), max(y_a, y_b)
    # Each X slice is a rectangle across Y and Z; a quad between neighbouring slices covers each of its edges.
    vertices = np.empty((len(x), 4, 3))
    vertices[..., 0] = x[:, None]
    vertices[..., 1] = (y_min, y_max, y_max, y_min)
    vertices[..., 2] = np.column_stack((np.full_like(x, bottom), np.full_like(x, bottom), top, top))
    faces = []
    for i in range(len(x) - 1):
        a, b = 4 * i, 4 * (i + 1)
        for p in range(4):
            q = (p + 1) % 4
            faces += [(a + p, a + q, b + q), (a + p, b + q, b + p)]
    last = 4 * (len(x) - 1)
    faces += [(0, 2, 1), (0, 3, 2), (last, last + 1, last + 2), (last, last + 2, last + 3)]
    mesh = trimesh.Trimesh(vertices.reshape(-1, 3), np.array(faces), process=False)
    mesh.metadata[WALL_KEY] = StairWall(x_min, x_max, y_min, y_max, bottom, float(top.max()))
    return mesh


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

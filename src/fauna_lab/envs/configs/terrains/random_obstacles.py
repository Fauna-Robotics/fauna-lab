# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Random small-obstacle terrain generator: flat tiles littered with small static obstacles.

The floor is a thin slab whose top face is at exactly ``z = 0``, under every tile and
under the border, so "terrain height above 0" is exactly "obstacle". The reward side
depends on this: a downward sole ray-cast hit's ``z`` *is* the obstacle height there, and
a foot in contact with its sole above 0 is standing on an obstacle. No per-obstacle
bookkeeping is possible anyway — Isaac Lab concatenates every mesh returned here into a
single collider under ``/World/ground``.

Obstacles are tri-meshes rather than a height field because the stairs generators'
``vertical_scale=0.025`` would quantise a 2 cm obstacle away entirely.

Obstacles are sampled i.i.d. and may overlap, deliberately: overlapping primitives fuse
into compound clumps (L-shapes, ridges, plateaus) that would otherwise be authored by
hand, and a blocked path is a valid thing for the policy to solve. PhysX tolerates
interpenetrating triangles in a static mesh collider, and a ray-cast takes the nearest
hit.

Isaac Lab overwrites a sub-terrain's ``seed`` with the parent generator's seed, so
``difficulty`` is the only per-tile-varying input and the RNG is seeded from it. With
``curriculum=True`` difficulty is jittered within each row (``(row + U(0, 1)) /
num_rows``), so every tile gets a distinct layout while the density/height ladder still
increases monotonically along the rows.
"""

from __future__ import annotations

import numpy as np
import trimesh
from isaaclab.terrains.trimesh.mesh_terrains_cfg import SubTerrainBaseCfg
from isaaclab.utils import configclass

# Maps difficulty in [0, 1) to distinct, non-adjacent integer seeds.
_SEED_SCALE = 1_000_000


# Coarse on purpose: a full 10x10 grid holds ~12k obstacles, so each primitive's
# triangle count multiplies straight into the collider and the ray-cast BVH.
_CYLINDER_SECTIONS = 12


_DOME_SUBDIVISIONS = 1


def _box(footprint_x: float, footprint_y: float, height: float) -> trimesh.Trimesh:
    """Flat-topped box: sharp edges, the baseline step-over obstacle."""
    return trimesh.creation.box(
        extents=(footprint_x, footprint_y, height),
        transform=trimesh.transformations.translation_matrix((0.0, 0.0, height / 2.0)),
    )


def _post(footprint_x: float, footprint_y: float, height: float) -> trimesh.Trimesh:
    """Upright cylinder: a round footprint with no edge for a foot to align to."""
    return trimesh.creation.cylinder(
        radius=min(footprint_x, footprint_y) / 2.0,
        height=height,
        sections=_CYLINDER_SECTIONS,
        transform=trimesh.transformations.translation_matrix((0.0, 0.0, height / 2.0)),
    )


def _log(footprint_x: float, footprint_y: float, height: float) -> trimesh.Trimesh:
    """Cylinder lying along local X, ``footprint_x`` long: line contact on top, unstable to stand on.

    Radius is ``height / 2`` so the log is tangent to the floor and peaks at ``height``,
    which leaves ``footprint_y`` unused.
    """
    del footprint_y
    mesh = trimesh.creation.cylinder(
        radius=height / 2.0,
        height=footprint_x,
        sections=_CYLINDER_SECTIONS,
    )
    # trimesh builds cylinders along +Z.
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, (0.0, 1.0, 0.0)))
    mesh.apply_transform(trimesh.transformations.translation_matrix((0.0, 0.0, height / 2.0)))
    return mesh


def _wedge(footprint_x: float, footprint_y: float, height: float) -> trimesh.Trimesh:
    """Right triangular prism: a ramp climbing in +X to a vertical wall.

    Asymmetric on purpose — walkable from -X, a full-height step from +X.
    """
    half_x, half_y = footprint_x / 2.0, footprint_y / 2.0
    vertices = np.array(
        [
            [-half_x, -half_y, 0.0],  # 0 ramp toe, -Y
            [-half_x, +half_y, 0.0],  # 1 ramp toe, +Y
            [+half_x, -half_y, 0.0],  # 2 wall base, -Y
            [+half_x, +half_y, 0.0],  # 3 wall base, +Y
            [+half_x, -half_y, height],  # 4 wall top, -Y
            [+half_x, +half_y, height],  # 5 wall top, +Y
        ]
    )
    faces = np.array(
        [
            [0, 3, 2], [0, 1, 3],  # base (-Z)
            [2, 3, 5], [2, 5, 4],  # vertical wall (+X)
            [0, 5, 1], [0, 4, 5],  # ramp face
            [0, 2, 4],  # -Y side
            [1, 5, 3],  # +Y side
        ]
    )  # fmt: skip
    return trimesh.Trimesh(vertices=vertices, faces=faces)


def _dome(footprint_x: float, footprint_y: float, height: float) -> trimesh.Trimesh:
    """Spherical cap of the given height and base diameter: a smooth convex bump.

    Sized so the sphere crosses ``z = 0`` at exactly ``min(footprint) / 2``; its lower
    portion is left sticking out beneath the floor slab, which is harmless because it is
    interior to the merged terrain mesh and the sole ray-casts are top-down.
    """
    diameter = min(footprint_x, footprint_y)
    radius = (diameter * diameter / 4.0 + height * height) / (2.0 * height)
    mesh = trimesh.creation.icosphere(subdivisions=_DOME_SUBDIVISIONS, radius=radius)
    mesh.apply_transform(trimesh.transformations.translation_matrix((0.0, 0.0, height - radius)))
    return mesh


_SHAPE_BUILDERS = {
    "box": _box,
    "post": _post,
    "log": _log,
    "wedge": _wedge,
    "dome": _dome,
}


def _sample_position(
    rng: np.random.Generator,
    size_x: float,
    size_y: float,
    margin: float,
    spawn_clearance: float,
    max_attempts: int,
) -> tuple[float, float] | None:
    """Uniform position in the tile, inset by ``margin`` and outside the spawn disc.

    Redraws rather than skipping on a spawn-disc hit so the realised obstacle count tracks
    the requested density. Returns ``None`` if ``max_attempts`` is exhausted, which the
    disc's per-cent-scale area makes effectively unreachable.
    """
    keep_out = spawn_clearance + margin
    centre_x, centre_y = size_x / 2.0, size_y / 2.0
    for _ in range(max_attempts):
        x = float(rng.uniform(margin, size_x - margin))
        y = float(rng.uniform(margin, size_y - margin))
        if float(np.hypot(x - centre_x, y - centre_y)) >= keep_out:
            return x, y
    return None


def random_obstacles_terrain(
    difficulty: float, cfg: MeshRandomObstaclesTerrainCfg
) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Generate one flat tile scattered with random small obstacles.

    Args:
        difficulty: Terrain difficulty in [0, 1]. Raises both the obstacle density and
            the obstacle height ceiling.

    Returns:
        (mesh list, origin in metres), the origin being the tile centre at ``z = 0`` —
        the middle of the clear spawn pad.
    """
    unknown = set(cfg.shape_weights) - set(_SHAPE_BUILDERS)
    if unknown:
        raise ValueError(
            f"Unknown obstacle shape(s) {sorted(unknown)} in shape_weights; known shapes are {sorted(_SHAPE_BUILDERS)}."
        )
    kinds = tuple(cfg.shape_weights)
    weights = np.asarray([cfg.shape_weights[kind] for kind in kinds], dtype=float)
    if not kinds or weights.sum() <= 0.0:
        raise ValueError("shape_weights must contain at least one shape with a positive weight.")
    weights = weights / weights.sum()

    size_x, size_y = cfg.size

    # Isaac Lab clobbers cfg.seed with the parent generator seed, leaving difficulty as
    # the only per-tile-varying input.
    rng = np.random.default_rng((cfg.seed or 0) + int(difficulty * _SEED_SCALE))

    # Top face at exactly z = 0 — the downstream obstacle-vs-floor test rests on this.
    meshes = [
        trimesh.creation.box(
            extents=(size_x, size_y, cfg.floor_thickness),
            transform=trimesh.transformations.translation_matrix(
                (size_x / 2.0, size_y / 2.0, -cfg.floor_thickness / 2.0)
            ),
        )
    ]

    density_min, density_max = cfg.density_range
    density = density_min + difficulty * (density_max - density_min)
    num_obstacles = int(round(density * size_x * size_y))

    height_min, height_max = cfg.height_range
    height_ceiling = height_min + difficulty * (height_max - height_min)

    for _ in range(num_obstacles):
        kind = kinds[int(rng.choice(len(kinds), p=weights))]
        height = float(rng.uniform(height_min, height_ceiling))
        footprint_x = float(rng.uniform(*cfg.footprint_range))
        footprint_y = float(rng.uniform(*cfg.footprint_range))
        # Full circle, not [0, pi): _wedge is 2*pi-periodic, so a half turn would leave its
        # vertical wall always facing +Y and never present the hard step from -Y.
        yaw = float(rng.uniform(0.0, 2.0 * np.pi))

        # Half the footprint *diagonal*, so no yaw can push a corner into the next tile.
        margin = 0.5 * float(np.hypot(footprint_x, footprint_y))
        if margin >= min(size_x, size_y) / 2.0:
            continue  # footprint cannot fit this tile; skip rather than clamp it

        position = _sample_position(rng, size_x, size_y, margin, cfg.spawn_clearance, cfg.max_placement_attempts)
        if position is None:
            continue
        x, y = position

        mesh = _SHAPE_BUILDERS[kind](footprint_x, footprint_y, height)
        mesh.apply_transform(
            trimesh.transformations.translation_matrix((x, y, 0.0))
            @ trimesh.transformations.rotation_matrix(yaw, (0.0, 0.0, 1.0))
        )
        meshes.append(mesh)

    return meshes, np.asarray([size_x / 2.0, size_y / 2.0, 0.0])


@configclass
class MeshRandomObstaclesTerrainCfg(SubTerrainBaseCfg):
    """Configuration for a flat terrain scattered with random small obstacles."""

    function = random_obstacles_terrain

    height_range: tuple[float, float] = (0.02, 0.15)
    """Min and max obstacle height (m).

    The min applies at *every* difficulty, the max only at difficulty 1: each obstacle
    draws ``U(min, ceiling)`` where the ceiling interpolates between them, so hard tiles
    mix short and tall obstacles."""

    density_range: tuple[float, float] = (0.15, 2.0)
    """Obstacle density (obstacles per m²) at difficulty 0 and 1, so tile-size independent.

    The binding constraint is object *count*, not covered area: at 2 /m² an 8x8 m tile
    holds ~128 obstacles covering ~9% of the ground, leaving ~73% of it open to a clean
    20 cm foot placement. Doubling to 4 /m² lifts coverage only to ~17% but reads as
    undifferentiated clutter, both to the eye and in a 32x32 depth image."""

    footprint_range: tuple[float, float] = (0.10, 0.40)
    """Min and max obstacle ground extent (m), drawn independently for X and Y.

    Independent draws plus a random yaw turn one primitive into anything from a squarish
    block to a long thin plank at an arbitrary angle."""

    shape_weights: dict[str, float] = {
        "box": 0.40,
        "post": 0.20,
        "log": 0.15,
        "wedge": 0.15,
        "dome": 0.10,
    }
    """Relative sampling weight per shape in ``_SHAPE_BUILDERS`` (normalised internally).

    Drop a shape by omitting it or setting its weight to 0."""

    spawn_clearance: float = 0.5
    """Radius (m) of the obstacle-free disc at the tile centre.

    The elevation-map walk configs pin the reset XY jitter to zero, so every robot sharing
    a tile lands on exactly the origin and without a clear pad would start inside
    geometry."""

    floor_thickness: float = 0.02
    """Thickness (m) of the floor slab. Its top face sits at ``z = 0``."""

    max_placement_attempts: int = 10
    """Position redraws allowed per obstacle before giving up on placing it."""

    seed: int = 0
    """Base RNG seed. Isaac Lab reassigns it from the parent generator, so the field must exist."""

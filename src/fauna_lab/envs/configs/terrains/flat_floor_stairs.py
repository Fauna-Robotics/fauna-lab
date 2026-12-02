# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Flat-floor stairs terrain generator.

A general-purpose stairs terrain (usable for training, inference, or data
collection): each terrain tile is a single, self-contained staircase sitting on
a flat floor.  A tile is either **ascending** or **descending** (selected by the
``descending`` config flag); the generator mixes the two 50/50.

**Ascending** (``descending=False``):

    1. A flat floor slab spans the entire tile (its top surface is at ``z = 0``).
    2. The front portion of the tile (length ``pad_length``) is left clear as a
       flat spawn pad on the floor.  The robot spawns at its centre, at ``z = 0``.
    3. An ascending staircase begins at ``x = pad_length`` and climbs in **+X**.
    4. The final step's tread (the top landing) has a length randomised per tile
       from a single tread up to filling the rest of the tile.  When it fills the
       tile the staircase ends in a flat top; when it is shorter the exposed floor
       beyond it makes the top a ledge that drops straight back to the floor.

**Descending** (``descending=True``):

    1. The same flat floor slab (top at ``z = 0``).
    2. An **elevated spawn pad** at the near end (``x`` in ``[0, pad_length]``)
       whose top is at the staircase's full height ``H``.  The robot spawns at
       its centre — same ``(x, y)`` as the ascending case, but at ``z = H``.
    3. Steps **descend in +X** from the pad down to the floor (``z = 0``).

This mirrors Isaac Lab's pyramid (down) / inverted-pyramid (up) convention of
encoding the up/down direction purely in the spawn origin's ``z`` while keeping
``(x, y)`` fixed; here we keep a real flat floor at ``z = 0`` under every tile
rather than carving a below-grade pit for the ascending case.

Because the robot's default heading is +X and the visual-locomotion walk reset event
pins spawn yaw to 0, spawning on the pad makes every robot **face the stairs** —
walking forward climbs an ascending tile or walks *down* a descending one.

Unlike :mod:`stairway_to_heaven`, tiles are **independent** — each starts/ends at
``z = 0`` and there is no cross-row height chaining.  This gives "one randomized
stair block per environment", which suits depth data collection but is equally
usable for training or inference.

Ascending vs descending is selected per sub-terrain (not per tile), so the
generator pairs an ascending and a descending sub-terrain at equal proportion.
Under Isaac Lab's curriculum layout the sub-terrain *type* is assigned by column,
which places all ascending tiles on one side of the grid and all descending tiles
on the other (a clean left/right split).

Per-tile randomisation:

* **tread** (``step_depth``) and **rise** (``step_height``) are functions of the
  terrain ``difficulty`` (the curriculum axis).  As difficulty increases the
  tread gets *shallower* and the rise gets *taller* — both make the staircase
  harder to climb.  With ``curriculum=True`` Isaac Lab varies ``difficulty``
  linearly along the grid rows, so the staircase difficulty laddders from easy
  (near) to hard (far) within each column.  With ``curriculum=False`` it draws
  ``difficulty ~ U(0, 1)`` per tile instead, so the tread is equivalently drawn
  uniformly at random from ``step_depth_range``.
* **width** (Y extent) and the **number of steps** are randomised per tile,
  independent of difficulty.

The number of steps ranges up to 20, so the tile is sized along X to fit the
longest, deepest possible run without clamping (see
:func:`get_flat_floor_stairs_terrain_generator`).

.. note::

    Isaac Lab overwrites a sub-terrain's ``seed`` with the parent generator's
    seed before calling the terrain function, so the only per-tile-varying input
    available here is ``difficulty``.  We therefore derive the per-tile RNG seed
    from ``difficulty``.  With ``curriculum=True`` difficulty increases along the
    grid rows, turning tread and rise into a proper curriculum ladder; with
    ``curriculum=False`` every tile draws an independent ``difficulty`` (and hence
    an independent staircase).
"""

from __future__ import annotations

import numpy as np
import trimesh
from isaaclab.terrains.trimesh.mesh_terrains_cfg import SubTerrainBaseCfg
from isaaclab.utils import configclass

# Scales a difficulty value in [0, 1) into a large integer RNG seed so that
# distinct per-tile difficulties map to distinct (non-adjacent) seeds.
_SEED_SCALE = 1_000_000


def flat_floor_stairs_terrain(
    difficulty: float, cfg: MeshFlatFloorStairsTerrainCfg
) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Generate one flat-floor + staircase tile (ascending or descending).

    Args:
        difficulty: Terrain difficulty (0 to 1).  Controls tread and rise.
        cfg: Configuration for the terrain.

    Returns:
        A tuple of (mesh list, origin point in metres).  The origin is the
        centre of the flat spawn pad: at ``z = 0`` for an ascending tile, or at
        the staircase top height for a descending tile (same ``(x, y)`` either
        way, so forward walking leads up- or down-stairs respectively).
    """
    size_x, size_y = cfg.size
    center_y = size_y / 2.0

    # Isaac Lab clobbers cfg.seed with the parent generator seed, so difficulty
    # is the only per-tile-varying input. Seed the RNG off it for per-tile
    # variety in width / number of steps.
    rng = np.random.default_rng((cfg.seed or 0) + int(difficulty * _SEED_SCALE))

    # Tread (step depth): deepest at difficulty 0, shallowest at difficulty 1.
    tread_min, tread_max = cfg.step_depth_range
    step_depth = tread_max - difficulty * (tread_max - tread_min)

    # Rise (step height): shortest at difficulty 0, tallest at difficulty 1.
    rise_min, rise_max = cfg.step_height_range
    step_height = rise_min + difficulty * (rise_max - rise_min)

    # Width and number of steps are randomised independently of difficulty.
    width = float(rng.uniform(cfg.width_range[0], cfg.width_range[1]))
    num_steps = int(rng.integers(cfg.steps_range[0], cfg.steps_range[1] + 1))

    # Total staircase height (the elevated-pad height for descending tiles).
    total_height = num_steps * step_height

    # The full run (pad + all treads) must fit inside the tile so the last step
    # has room for its (randomised) landing rather than overrunning the tile edge
    # into the neighbouring cell. This also keeps ``avail`` (the landing's extra
    # room past one tread) non-negative below. The bundled generator sizes the
    # tile to guarantee this; this guard catches a reuse that wires this cfg into
    # a too-small TerrainGeneratorCfg (otherwise a silent cross-tile overrun).
    assert cfg.pad_length + num_steps * step_depth <= size_x, (
        f"flat_floor_stairs tile size_x={size_x:.2f}m is too small for pad_length="
        f"{cfg.pad_length}m + {num_steps} steps x {step_depth:.3f}m tread; "
        "increase the enclosing TerrainGeneratorCfg.size[0]."
    )

    meshes: list[trimesh.Trimesh] = []

    # 1. Flat floor: one slab spanning the whole tile, top surface at z = 0.
    meshes.append(
        trimesh.creation.box(
            (size_x, size_y, cfg.base_thickness),
            trimesh.transformations.translation_matrix((size_x / 2.0, center_y, -cfg.base_thickness / 2.0)),
        )
    )

    if not cfg.descending:
        # 2a. Ascending staircase, beginning after the flat spawn pad and
        # climbing +X. Each step is a solid column from z = 0 up to its top,
        # matching the convention used by the other stair terrains in this
        # package. The final step's tread (the top landing) is randomised in
        # length per tile: from a single tread up to filling the rest of the
        # tile. When it is short the exposed z = 0 floor slab beyond it turns the
        # top of the staircase into a ledge that drops straight back to the floor.
        current_height = 0.0
        for step_idx in range(num_steps):
            current_height += step_height
            is_last = step_idx == num_steps - 1
            tread_start_x = cfg.pad_length + step_idx * step_depth
            if is_last:
                # Randomise the landing between a bare tread and fill-to-edge.
                # ``avail`` is the extra room past one tread out to the tile edge;
                # it is >= 0 by the tile-size assert above, so the last tread is
                # always at least ``step_depth`` and never overruns the tile.
                avail = size_x - tread_start_x - step_depth
                tread_length = step_depth + float(rng.uniform(0.0, avail))
            else:
                tread_length = step_depth
            tread_center_x = tread_start_x + tread_length / 2.0
            meshes.append(
                trimesh.creation.box(
                    (tread_length, width, current_height),
                    trimesh.transformations.translation_matrix((tread_center_x, center_y, current_height / 2.0)),
                )
            )
        # Spawn on the flat pad, on the floor (z = 0), facing +X up the stairs.
        origin = np.array([cfg.pad_length / 2.0, center_y, 0.0])
    else:
        # 2b. Descending staircase: an elevated spawn pad at the near end (a solid
        # column from the floor up to total_height), then steps stepping DOWN in
        # +X to the floor. Step k's top sits at (num_steps - k) * step_height;
        # like the other solid-column terrains, each step is a box from z = 0 up
        # to its top. The last step lands at z = 0 (the floor slab covers it), and
        # the floor provides the flat run out to the tile edge.
        meshes.append(
            trimesh.creation.box(
                (cfg.pad_length, width, total_height),
                trimesh.transformations.translation_matrix((cfg.pad_length / 2.0, center_y, total_height / 2.0)),
            )
        )
        for step_idx in range(num_steps):
            step_top = total_height - (step_idx + 1) * step_height
            if step_top <= 0.0:
                # Final step is already at floor level; the floor slab covers it.
                # No plateau extension is needed here (unlike the ascending
                # branch): the z = 0 floor slab already provides the flat run-out
                # to the tile edge, so each descending step is a plain tread.
                continue
            tread_start_x = cfg.pad_length + step_idx * step_depth
            tread_center_x = tread_start_x + step_depth / 2.0
            meshes.append(
                trimesh.creation.box(
                    (step_depth, width, step_top),
                    trimesh.transformations.translation_matrix((tread_center_x, center_y, step_top / 2.0)),
                )
            )
        # Spawn on the elevated pad: same (x, y) as ascending, but z = top, so
        # walking +X leads DOWN the stairs.
        origin = np.array([cfg.pad_length / 2.0, center_y, total_height])

    return meshes, origin


@configclass
class MeshFlatFloorStairsTerrainCfg(SubTerrainBaseCfg):
    """Configuration for the flat-floor stairs terrain.

    A single staircase on a flat floor — ascending (``descending=False``) or
    descending (``descending=True``).  Tread and rise scale with difficulty;
    width and number of steps are randomised per tile.  Tiles are independent
    (each starts/ends at ``z = 0``).

    The enclosing :class:`TerrainGeneratorCfg` must be sized along X to fit the
    longest, deepest run (``pad_length + steps_range[1] * step_depth_range[1]``)
    so that the full step-count distribution is representable without clamping.
    """

    function = flat_floor_stairs_terrain

    descending: bool = False
    """If True, generate a descending staircase with an elevated spawn pad so
    that forward (+X) walking leads *down* the stairs.  If False (default),
    generate an ascending staircase spawned on the floor."""

    pad_length: float = 2.0
    """Length (along X) of the flat spawn pad before the first step (m).

    The robot's spawn origin is the centre of this pad.  For a descending tile
    this pad is elevated to the staircase's full height."""

    step_depth_range: tuple[float, float] = (0.25, 0.35)
    """Min and max stair tread / step depth (X extent, m).

    Realistic building-stair tread depths so the steps look like stairs rather
    than wide shelves.  Difficulty interpolates the tread between these:
    difficulty 0 uses the max (deepest, easiest), difficulty 1 uses the min
    (shallowest, hardest).  With ``curriculum=False`` difficulty is drawn
    uniformly, so the tread is effectively uniform-random over this range."""

    step_height_range: tuple[float, float] = (0.05, 0.20)
    """Min and max stair rise / step height (m).

    Difficulty interpolates the rise between these: difficulty 0 uses the min
    (shortest, easiest), difficulty 1 uses the max (tallest, hardest)."""

    width_range: tuple[float, float] = (0.8, 3.8)
    """Min and max stair width in the Y direction (m), randomised per tile.

    One width is drawn per staircase and shared by all its steps. The steps are
    centred on the tile's Y midline, so the max is kept strictly below the
    tile's Y size (4.0 m), leaving a clearance margin so steps never reach the
    boundary shared with the neighbouring column's (opposite-direction) tile."""

    steps_range: tuple[int, int] = (3, 20)
    """Min and max number of ascending steps, randomised per tile."""

    base_thickness: float = 0.5
    """Thickness of the flat floor slab below ``z = 0`` (m)."""

    seed: int = 0
    """Base RNG seed.

    Combined with the per-tile difficulty to seed the width / step-count draws.
    Isaac Lab's terrain generator reassigns this to the parent
    :class:`TerrainGeneratorCfg`'s seed before the terrain function runs, so the
    field must exist; difficulty is what actually drives per-tile variation."""

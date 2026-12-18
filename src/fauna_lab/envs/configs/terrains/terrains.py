# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable

import isaaclab.terrains as terrain_gen
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg

from fauna_lab.envs.configs.terrains.flat_floor_stairs import MeshFlatFloorStairsTerrainCfg
from fauna_lab.envs.configs.terrains.floating_stairs import (
    MeshInvertedPyramidFloatingStairsTerrainCfg,
    MeshPyramidFloatingStairsTerrainCfg,
)
from fauna_lab.envs.configs.terrains.obstacle_field import ObstacleTerrainGeneratorCfg
from fauna_lab.envs.configs.terrains.random_boxes import MeshRandomBoxesTerrainCfg, MeshSingleBoxTerrainCfg
from fauna_lab.envs.configs.terrains.random_obstacles import MeshRandomObstaclesTerrainCfg
from fauna_lab.envs.configs.terrains.stair_bridges import MeshStairBridgesTerrainCfg
from fauna_lab.envs.configs.terrains.stair_obstacles import StairObstaclesCfg, StairWallsCfg
from fauna_lab.envs.configs.terrains.stairway_to_heaven import MeshAscendingStairsTerrainCfg
from fauna_lab.envs.configs.terrains.stairway_to_hell import MeshDescendingStairsTerrainCfg


def get_flat_terrain_generator():
    return TerrainGeneratorCfg(
        size=(8.0, 8.0),
        border_width=20.0,
        num_rows=10,
        num_cols=20,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        use_cache=False,
        sub_terrains={
            "flat": terrain_gen.MeshPlaneTerrainCfg(
                proportion=1.0,
            ),
        },
    )


def get_uneven_terrain_generator():
    return TerrainGeneratorCfg(
        size=(8.0, 8.0),
        border_width=20.0,
        num_rows=10,
        num_cols=20,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        use_cache=False,
        sub_terrains={
            "flat": terrain_gen.MeshPlaneTerrainCfg(
                proportion=0.4,
            ),
            "boxes": terrain_gen.MeshRandomGridTerrainCfg(
                proportion=0.2,
                grid_width=0.45,
                grid_height_range=(0.025, 0.1),
                platform_width=2.0,
            ),
            "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
                proportion=0.2,
                noise_range=(0.01, 0.06),
                noise_step=0.01,
                border_width=0.25,
            ),
            "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
                proportion=0.1,
                slope_range=(0.0, 0.4),
                platform_width=2.0,
                border_width=0.25,
            ),
            "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
                proportion=0.1,
                slope_range=(0.0, 0.4),
                platform_width=2.0,
                border_width=0.25,
            ),
        },
    )


def get_slope_terrain_generator():
    return TerrainGeneratorCfg(
        size=(8.0, 8.0),
        border_width=20.0,
        num_rows=10,
        num_cols=20,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        use_cache=False,
        sub_terrains={
            "flat": terrain_gen.MeshPlaneTerrainCfg(
                proportion=0.4,
            ),
            "boxes": terrain_gen.MeshRandomGridTerrainCfg(
                proportion=0.2,
                grid_width=0.45,
                grid_height_range=(0.025, 0.1),
                platform_width=2.0,
            ),
            "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
                proportion=0.2,
                noise_range=(0.01, 0.06),
                noise_step=0.01,
                border_width=0.25,
            ),
            "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
                proportion=1.0,
                slope_range=(0.0, 0.4),
                platform_width=2.0,
                border_width=0.25,
            ),
            "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
                proportion=1.0,
                slope_range=(0.0, 0.4),
                platform_width=2.0,
                border_width=0.25,
            ),
        },
    )


def get_testing_terrain_generator():
    return TerrainGeneratorCfg(
        size=(8.0, 8.0),
        border_width=5.0,
        num_rows=10,
        num_cols=5,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        use_cache=False,
        sub_terrains={
            "flat": terrain_gen.MeshPlaneTerrainCfg(
                proportion=0.2,
            ),
            "boxes": terrain_gen.MeshRandomGridTerrainCfg(
                proportion=0.2,
                grid_width=0.45,
                grid_height_range=(0.025, 0.1),
                platform_width=2.0,
            ),
            "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
                proportion=0.2,
                noise_range=(0.01, 0.06),
                noise_step=0.01,
                border_width=0.25,
            ),
            "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
                proportion=0.2,
                slope_range=(0.0, 0.4),
                platform_width=2.0,
                border_width=0.25,
            ),
            "hf_pyramid_stair": terrain_gen.HfPyramidStairsTerrainCfg(
                proportion=0.2,
                step_height_range=(0.025, 0.17),
                step_width=0.24,
                platform_width=2.0,
                border_width=0.25,
            ),
        },
    )


def get_stairs_terrain_generator_stage2():
    return TerrainGeneratorCfg(
        size=(12.0, 12.0),
        border_width=5.0,
        num_rows=10,
        num_cols=10,
        horizontal_scale=0.05,
        vertical_scale=0.025,
        slope_threshold=0.75,
        use_cache=False,
        sub_terrains={
            # Stairways to heaven. Only up, with landings.
            # NOTE: use ``variant_seed`` (not ``seed``) for per-column variety —
            # Isaac Lab clobbers a sub-terrain's ``seed`` with the parent's seed.
            "stairs_a": MeshAscendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,  # Must match num_rows for the parent.
                variant_seed=0,
                percentage_side_floor=0.5,
            ),
            "stairs_b": MeshAscendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,  # Must match num_rows for the parent.
                variant_seed=1,
                percentage_side_floor=0.5,
            ),
            "stairs_c": MeshAscendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,  # Must match num_rows for the parent.
                variant_seed=2,
                percentage_side_floor=0.5,
            ),
            "stairs_d": MeshAscendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,  # Must match num_rows for the parent.
                variant_seed=3,
                percentage_side_floor=0.5,
            ),
            "stairs_e": MeshAscendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,  # Must match num_rows for the parent.
                variant_seed=4,
                percentage_side_floor=0.5,
            ),
            "flat": terrain_gen.MeshPlaneTerrainCfg(
                proportion=0.1,
            ),
        },
    )


def get_upstairs_downstairs_mixed_terrain_generator():
    return TerrainGeneratorCfg(
        size=(12.0, 12.0),
        border_width=5.0,
        num_rows=10,
        num_cols=10,
        horizontal_scale=0.05,
        vertical_scale=0.025,
        slope_threshold=0.75,
        use_cache=False,
        sub_terrains={
            # Stairways to heaven. Only up, with landings.
            # NOTE: use ``variant_seed`` (not ``seed``) for per-column variety —
            # Isaac Lab clobbers a sub-terrain's ``seed`` with the parent
            # generator's seed, so distinct ``seed`` values would be ignored and
            # every column would be identical.
            "stairs_a": MeshAscendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,  # Must match num_rows for the parent.
                variant_seed=0,
            ),
            "stairs_b": MeshAscendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,  # Must match num_rows for the parent.
                variant_seed=1,
            ),
            "stairs_c": MeshAscendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,  # Must match num_rows for the parent.
                variant_seed=2,
            ),
            # Stairway to hell, teach downstairs climbing
            "stairs_d": MeshDescendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,  # Must match num_rows for the parent.
                variant_seed=0,
            ),
            "stairs_e": MeshDescendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,  # Must match num_rows for the parent.
                variant_seed=1,
            ),
            # Flat ground
            "flat": terrain_gen.MeshPlaneTerrainCfg(
                proportion=0.1,
            ),
            # Bridges of stairs
            "stair_bridges_a": MeshStairBridgesTerrainCfg(
                proportion=0.1,
                step_height_range=(0.10, 0.2),
                step_width=0.26,
                island_size=2.0,
                bridge_width_range=(0.7, 2.0),
                flat_top_steps=6,
            ),
            "stair_bridges_b": MeshStairBridgesTerrainCfg(
                proportion=0.1,
                step_height_range=(0.10, 0.2),
                step_width=0.25,
                island_size=2.0,
                bridge_width_range=(0.7, 1.2),
                flat_top_steps=4,
            ),
            # Pyramids
            "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
                proportion=0.1,
                step_height_range=(0.10, 0.2),
                step_width=0.25,
                platform_width=3.0,
                border_width=1.0,
                holes=False,
            ),
            "pyramid_stairs_inv1": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
                proportion=0.1,
                step_height_range=(0.10, 0.2),
                step_width=0.24,
                platform_width=3.0,
                border_width=1.0,
                holes=False,
            ),
            "pyramid_stairs_inv2": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
                proportion=0.1,
                step_height_range=(0.10, 0.2),
                step_width=0.26,
                platform_width=3.0,
                border_width=1.0,
                holes=False,
            ),
        },
    )


def get_stairs_terrain_generator_stage1(ascending_step_height_range: tuple[float, float] = (0.05, 0.2)):
    return TerrainGeneratorCfg(
        size=(8.0, 8.0),
        border_width=5.0,
        num_rows=10,
        num_cols=10,
        horizontal_scale=0.05,
        vertical_scale=0.025,
        slope_threshold=0.75,
        use_cache=False,
        sub_terrains={
            "flat": terrain_gen.MeshPlaneTerrainCfg(
                proportion=0.1,
            ),
            "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
                proportion=0.1,
                step_height_range=(0.05, 0.2),
                step_width=0.25,
                platform_width=3.0,
                border_width=1.0,
                holes=False,
            ),
            "floating_pyramid_stairs": MeshPyramidFloatingStairsTerrainCfg(
                proportion=0.1,
                step_height_range=(0.05, 0.2),
                step_width=0.25,
                platform_width=3.0,
                border_width=1.0,
                holes=False,
                box_height=0.0254,
            ),
            "pyramid_stairs_inv1": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
                proportion=0.1,
                step_height_range=ascending_step_height_range,
                step_width=0.24,
                platform_width=3.0,
                border_width=1.0,
                holes=False,
            ),
            "floating_pyramid_stairs_inv1": MeshInvertedPyramidFloatingStairsTerrainCfg(
                proportion=0.1,
                step_height_range=ascending_step_height_range,
                step_width=0.24,
                platform_width=3.0,
                border_width=1.0,
                holes=False,
                box_height=0.0254,
            ),
            "pyramid_stairs_inv2": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
                proportion=0.1,
                step_height_range=ascending_step_height_range,
                step_width=0.27,
                platform_width=3.0,
                border_width=1.0,
                holes=False,
            ),
            "floating_pyramid_stairs_inv2": MeshInvertedPyramidFloatingStairsTerrainCfg(
                proportion=0.1,
                step_height_range=ascending_step_height_range,
                step_width=0.27,
                platform_width=3.0,
                border_width=1.0,
                holes=False,
                box_height=0.0254,
            ),
            "pyramid_stairs_inv3": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
                proportion=0.1,
                step_height_range=ascending_step_height_range,
                step_width=0.30,
                platform_width=3.0,
                border_width=1.0,
                holes=False,
            ),
            "floating_pyramid_stairs_inv3": MeshInvertedPyramidFloatingStairsTerrainCfg(
                proportion=0.1,
                step_height_range=ascending_step_height_range,
                step_width=0.30,
                platform_width=3.0,
                border_width=1.0,
                holes=False,
                box_height=0.0254,
            ),
            "boxes": terrain_gen.MeshRandomGridTerrainCfg(
                proportion=0.1,
                grid_width=0.45,
                grid_height_range=(0.025, 0.1),
                platform_width=2.0,
            ),
        },
    )


def get_stairs_terrain_generator_stage1_mixed():
    return TerrainGeneratorCfg(
        size=(8.0, 8.0),
        border_width=5.0,
        num_rows=10,
        num_cols=10,
        horizontal_scale=0.05,
        vertical_scale=0.025,
        slope_threshold=0.75,
        use_cache=False,
        sub_terrains={
            "stairs_down_pyramid": terrain_gen.MeshPyramidStairsTerrainCfg(
                proportion=0.1,
                step_height_range=(0.05, 0.2),
                step_width=0.25,
                platform_width=3.0,
                border_width=1.0,
                holes=False,
            ),
            "stairs_down_floating_pyramid": MeshPyramidFloatingStairsTerrainCfg(
                proportion=0.1,
                step_height_range=(0.05, 0.2),
                step_width=0.25,
                platform_width=3.0,
                border_width=1.0,
                holes=False,
                box_height=0.0254,
            ),
            "stairs_up_pyramid_1": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
                proportion=0.1,
                step_height_range=(0.05, 0.2),
                step_width=0.24,
                platform_width=3.0,
                border_width=1.0,
                holes=False,
            ),
            "stairs_up_floating_pyramid_1": MeshInvertedPyramidFloatingStairsTerrainCfg(
                proportion=0.1,
                step_height_range=(0.05, 0.2),
                step_width=0.24,
                platform_width=3.0,
                border_width=1.0,
                holes=False,
                box_height=0.0254,
            ),
            "stairs_up_pyramid_2": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
                proportion=0.1,
                step_height_range=(0.05, 0.2),
                step_width=0.27,
                platform_width=3.0,
                border_width=1.0,
                holes=False,
            ),
            "stairs_up_floating_pyramid_2": MeshInvertedPyramidFloatingStairsTerrainCfg(
                proportion=0.1,
                step_height_range=(0.05, 0.2),
                step_width=0.27,
                platform_width=3.0,
                border_width=1.0,
                holes=False,
                box_height=0.0254,
            ),
            "stairs_up_pyramid_3": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
                proportion=0.1,
                step_height_range=(0.05, 0.2),
                step_width=0.30,
                platform_width=3.0,
                border_width=1.0,
                holes=False,
            ),
            "stairs_up_floating_pyramid_3": MeshInvertedPyramidFloatingStairsTerrainCfg(
                proportion=0.1,
                step_height_range=(0.05, 0.2),
                step_width=0.30,
                platform_width=3.0,
                border_width=1.0,
                holes=False,
                box_height=0.0254,
            ),
            "stairs_boxes": terrain_gen.MeshRandomGridTerrainCfg(
                proportion=0.1,
                grid_width=0.45,
                grid_height_range=(0.025, 0.1),
                platform_width=2.0,
            ),
            "flat": terrain_gen.MeshPlaneTerrainCfg(
                proportion=0.1,
            ),
        },
    )


def get_rand_rough_terrain_generator():
    return TerrainGeneratorCfg(
        size=(8.0, 8.0),
        border_width=5.0,
        num_rows=10,
        num_cols=5,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        use_cache=False,
        sub_terrains={
            "flat": terrain_gen.MeshPlaneTerrainCfg(
                proportion=0.5,
            ),
            "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
                proportion=0.5,
                noise_range=(0.01, 0.03),
                noise_step=0.01,
                border_width=0.25,
            ),
        },
    )


def get_box_terrain_generator():
    return TerrainGeneratorCfg(
        size=(8.0, 8.0),
        border_width=20.0,
        num_rows=10,
        num_cols=20,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        use_cache=False,
        sub_terrains={
            "boxes": terrain_gen.MeshBoxTerrainCfg(
                proportion=1.0,
                box_height_range=(0.25, 0.25),
                platform_width=0.5,
            )
        },
    )


def get_random_box_terrain_generator():
    return TerrainGeneratorCfg(
        size=(5.0, 5.0),
        border_width=20.0,
        num_rows=10,
        num_cols=20,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        use_cache=False,
        sub_terrains={
            "boxes": terrain_gen.MeshBoxTerrainCfg(
                proportion=1.0,
                box_height_range=(0.25, 0.5),
                platform_width=0.5,
            )
        },
    )


def get_random_boxes_terrain_generator():
    return TerrainGeneratorCfg(
        size=(6.0, 8.0),
        border_width=20.0,
        num_rows=10,
        num_cols=20,
        curriculum=True,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        use_cache=False,
        sub_terrains={
            "random_boxes": MeshRandomBoxesTerrainCfg(
                proportion=1.0,
                box_height_range=(0.5, 0.75),
                box_width_range=(0.8, 1.5),
            ),
        },
    )


def get_random_obstacles_terrain_generator():
    """Flat ground littered with random small obstacles.

    Grid shape matches ``stairs_stage1``, making this a drop-in ``terrain_type`` swap for
    the visual-locomotion configs.

    Under ``curriculum=True`` sub-terrain type is assigned by column, so the one flat
    column in ten exists at *every* difficulty row — keeping the plain-ground gait from
    being forgotten, and every PPO batch stocked with easy high-return trajectories.

    ``horizontal_scale`` / ``vertical_scale`` are inert for tri-mesh sub-terrains; they are
    carried over for parity with the stairs generators.
    """
    return TerrainGeneratorCfg(
        size=(8.0, 8.0),
        border_width=5.0,
        num_rows=10,
        num_cols=10,
        horizontal_scale=0.05,
        vertical_scale=0.025,
        slope_threshold=0.75,
        use_cache=False,
        sub_terrains={
            "flat": terrain_gen.MeshPlaneTerrainCfg(
                proportion=0.1,
            ),
            "random_obstacles": MeshRandomObstaclesTerrainCfg(
                proportion=0.9,
            ),
        },
    )


def get_stairs_terrain_generator_descent_stage2():
    return TerrainGeneratorCfg(
        size=(12.0, 12.0),
        border_width=5.0,
        num_rows=10,
        num_cols=10,
        horizontal_scale=0.05,
        vertical_scale=0.025,
        slope_threshold=0.75,
        use_cache=False,
        sub_terrains={
            # Stairways to hell. Only down, with landings.
            # NOTE: use ``variant_seed`` (not ``seed``) for per-column variety —
            # Isaac Lab clobbers a sub-terrain's ``seed`` with the parent
            # generator's seed, so distinct ``seed`` values would be ignored and
            # every column would be identical.
            "stairs_a": MeshDescendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,  # Must match num_rows for the parent.
                variant_seed=0,
                percentage_side_floor=0.5,
            ),
            "stairs_b": MeshDescendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,  # Must match num_rows for the parent.
                variant_seed=1,
                percentage_side_floor=0.5,
            ),
            "stairs_c": MeshDescendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,  # Must match num_rows for the parent.
                variant_seed=2,
                percentage_side_floor=0.5,
            ),
            "stairs_d": MeshDescendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,  # Must match num_rows for the parent.
                variant_seed=3,
                percentage_side_floor=0.5,
            ),
            # Wide stairs
            "stairs_e": MeshDescendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,  # Must match num_rows for the parent.
                variant_seed=4,
                percentage_side_floor=0.5,
                width_range=(2.5, 3.5),
            ),
            # Flat ground
            "flat": terrain_gen.MeshPlaneTerrainCfg(
                proportion=0.1,
            ),
        },
    )


# The default pose's hands and torso reach 0.25 m to either side, so they clear both walls by 0.18 m.
_OBSTACLE_STAIR_WIDTH_RANGE = (0.85, 2.0)
_OBSTACLE_STAIR_WALLS = StairWallsCfg(probability=0.5, height_range=(2.0, 2.0), flat_top=True)


def get_stairs_terrain_generator_stage2_obstacles(make_obstacles: Callable[[], StairObstaclesCfg] = StairObstaclesCfg):
    """``stairs_stage2`` with a static obstacle (a person or a cylinder) on up to one segment in each, walls along
    some segment edges, and stairs wide enough for the robot to clear walls on both sides.

    ``make_obstacles`` builds each stair sub-terrain's obstacle configuration.
    """
    return ObstacleTerrainGeneratorCfg(
        size=(12.0, 12.0),
        border_width=5.0,
        num_rows=10,
        num_cols=10,
        horizontal_scale=0.05,
        vertical_scale=0.025,
        slope_threshold=0.75,
        use_cache=False,
        sub_terrains={
            "stairs_a": MeshAscendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,
                variant_seed=0,
                percentage_side_floor=0.5,
                width_range=_OBSTACLE_STAIR_WIDTH_RANGE,
                obstacles=make_obstacles(),
                walls=_OBSTACLE_STAIR_WALLS,
            ),
            "stairs_b": MeshAscendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,
                variant_seed=1,
                percentage_side_floor=0.5,
                width_range=_OBSTACLE_STAIR_WIDTH_RANGE,
                obstacles=make_obstacles(),
                walls=_OBSTACLE_STAIR_WALLS,
            ),
            "stairs_c": MeshAscendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,
                variant_seed=2,
                percentage_side_floor=0.5,
                width_range=_OBSTACLE_STAIR_WIDTH_RANGE,
                obstacles=make_obstacles(),
                walls=_OBSTACLE_STAIR_WALLS,
            ),
            "stairs_d": MeshAscendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,
                variant_seed=3,
                percentage_side_floor=0.5,
                width_range=_OBSTACLE_STAIR_WIDTH_RANGE,
                obstacles=make_obstacles(),
                walls=_OBSTACLE_STAIR_WALLS,
            ),
            "stairs_e": MeshAscendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,
                variant_seed=4,
                percentage_side_floor=0.5,
                width_range=_OBSTACLE_STAIR_WIDTH_RANGE,
                obstacles=make_obstacles(),
                walls=_OBSTACLE_STAIR_WALLS,
            ),
            "flat": terrain_gen.MeshPlaneTerrainCfg(
                proportion=0.1,
            ),
        },
    )


def _dense_stair_obstacles() -> StairObstaclesCfg:
    return StairObstaclesCfg(probability=1.0, centered=True, alternate_sides=True, gate_fraction=0.4)


def get_stairs_terrain_generator_stage2_dense_obstacles():
    """``stairway_to_heaven_obstacles`` with an obstacle on every segment that fits one: over the stair
    centerline with the lane alternating sides from segment to segment (a slalom), and on 40% of the
    segments wide enough a gate of two with a 0.8-1.0 m gap between them. The layouts do not depend
    on the row's difficulty."""
    return get_stairs_terrain_generator_stage2_obstacles(_dense_stair_obstacles)


def get_stairs_terrain_generator_stage2_dense_narrow_obstacles():
    """``stairway_to_heaven_dense_obstacles`` with three of its five staircases 1.2-1.6 m wide on every
    segment. There no gate fits and an obstacle can't stand over the centerline, so the slalom runs
    through one lane of 0.8 m or more beside each obstacle, on alternating sides."""
    cfg = get_stairs_terrain_generator_stage2_dense_obstacles()
    for name in ("stairs_c", "stairs_d", "stairs_e"):
        cfg.sub_terrains[name].width_range = (1.2, 1.6)
    return cfg


def get_stairs_terrain_generator_descent_stage2_obstacles(
    make_obstacles: Callable[[], StairObstaclesCfg] = StairObstaclesCfg,
):
    """``stairway_to_hell`` with a static obstacle (a person or a cylinder) on up to one segment in each, walls along
    some segment edges, and stairs wide enough for the robot to clear walls on both sides.

    ``make_obstacles`` builds each stair sub-terrain's obstacle configuration.
    """
    return ObstacleTerrainGeneratorCfg(
        size=(12.0, 12.0),
        border_width=5.0,
        num_rows=10,
        num_cols=10,
        horizontal_scale=0.05,
        vertical_scale=0.025,
        slope_threshold=0.75,
        use_cache=False,
        sub_terrains={
            "stairs_a": MeshDescendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,
                variant_seed=0,
                percentage_side_floor=0.5,
                width_range=_OBSTACLE_STAIR_WIDTH_RANGE,
                obstacles=make_obstacles(),
                walls=_OBSTACLE_STAIR_WALLS,
            ),
            "stairs_b": MeshDescendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,
                variant_seed=1,
                percentage_side_floor=0.5,
                width_range=_OBSTACLE_STAIR_WIDTH_RANGE,
                obstacles=make_obstacles(),
                walls=_OBSTACLE_STAIR_WALLS,
            ),
            "stairs_c": MeshDescendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,
                variant_seed=2,
                percentage_side_floor=0.5,
                width_range=_OBSTACLE_STAIR_WIDTH_RANGE,
                obstacles=make_obstacles(),
                walls=_OBSTACLE_STAIR_WALLS,
            ),
            "stairs_d": MeshDescendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,
                variant_seed=3,
                percentage_side_floor=0.5,
                width_range=_OBSTACLE_STAIR_WIDTH_RANGE,
                obstacles=make_obstacles(),
                walls=_OBSTACLE_STAIR_WALLS,
            ),
            # Wide stairs
            "stairs_e": MeshDescendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,
                variant_seed=4,
                percentage_side_floor=0.5,
                width_range=(2.5, 3.5),
                obstacles=make_obstacles(),
                walls=_OBSTACLE_STAIR_WALLS,
            ),
            "flat": terrain_gen.MeshPlaneTerrainCfg(
                proportion=0.1,
            ),
        },
    )


def get_stairs_terrain_generator_descent_stage2_dense_narrow_obstacles():
    """``stairway_to_hell_obstacles`` with the dense layouts of ``stairway_to_heaven_dense_obstacles`` and, as in
    ``stairway_to_heaven_dense_narrow_obstacles``, three staircases 1.2-1.6 m wide on every segment. The wide
    staircase keeps its width."""
    cfg = get_stairs_terrain_generator_descent_stage2_obstacles(_dense_stair_obstacles)
    for name in ("stairs_b", "stairs_c", "stairs_d"):
        cfg.sub_terrains[name].width_range = (1.2, 1.6)
    return cfg


def get_stairs_terrain_generator_up_down_stage2():
    """Ascending stairs a-e + descending stairs a-e + flat ground in one grid."""
    return TerrainGeneratorCfg(
        size=(12.0, 12.0),
        border_width=5.0,
        num_rows=10,
        num_cols=11,  # One column per sub-terrain; see the docstring.
        horizontal_scale=0.05,
        vertical_scale=0.025,
        slope_threshold=0.75,
        use_cache=False,
        sub_terrains={
            "stairs_up_a": MeshAscendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,
                variant_seed=0,
                percentage_side_floor=0.5,
            ),
            "stairs_up_b": MeshAscendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,
                variant_seed=1,
                percentage_side_floor=0.5,
            ),
            "stairs_up_c": MeshAscendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,
                variant_seed=2,
                percentage_side_floor=0.5,
            ),
            "stairs_up_d": MeshAscendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,
                variant_seed=3,
                percentage_side_floor=0.5,
            ),
            "stairs_up_e": MeshAscendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,
                variant_seed=4,
                percentage_side_floor=0.5,
            ),
            "stairs_down_a": MeshDescendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,
                variant_seed=0,
                percentage_side_floor=0.5,
            ),
            "stairs_down_b": MeshDescendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,
                variant_seed=1,
                percentage_side_floor=0.5,
            ),
            "stairs_down_c": MeshDescendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,
                variant_seed=2,
                percentage_side_floor=0.5,
            ),
            "stairs_down_d": MeshDescendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,
                variant_seed=3,
                percentage_side_floor=0.5,
            ),
            "stairs_down_e": MeshDescendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,
                variant_seed=4,
                percentage_side_floor=0.5,
                width_range=(2.5, 3.5),
            ),
            "flat": terrain_gen.MeshPlaneTerrainCfg(
                proportion=0.1,
            ),
        },
    )


def get_stairs_terrain_generator_up_down_stage2_walls():
    """``up_down_stairs`` with walls along the stair edges (:class:`StairWallsCfg`), and stairs at least 0.85 m wide."""
    cfg = get_stairs_terrain_generator_up_down_stage2()
    for sub in cfg.sub_terrains.values():
        if isinstance(sub, (MeshAscendingStairsTerrainCfg, MeshDescendingStairsTerrainCfg)):
            sub.walls = StairWallsCfg()
            sub.width_range = (max(sub.width_range[0], 0.85), sub.width_range[1])
    return cfg


def get_stairs_terrain_generator_descent_stage2_walls():
    """``stairway_to_hell`` with walls along the stair edges (:class:`StairWallsCfg`); stairs at least 0.85 m wide."""
    cfg = get_stairs_terrain_generator_descent_stage2()
    for sub in cfg.sub_terrains.values():
        if isinstance(sub, MeshDescendingStairsTerrainCfg):
            sub.walls = StairWallsCfg()
            sub.width_range = (max(sub.width_range[0], 0.85), sub.width_range[1])
    return cfg


def get_stairs_terrain_generator_up_down_step_to_stage2():
    """``up_down_stairs`` with the ascending step heights starting at 5 cm and the spawn 0.3 m before the first
    stair edge. At that spawn distance, the toes start ~0.25 m (one tread) short of the edge."""
    cfg = get_stairs_terrain_generator_up_down_stage2()
    cfg.vertical_scale = 0.05
    for name, sub_terrain in cfg.sub_terrains.items():
        if name.startswith("stairs_"):
            sub_terrain.spawn_distance_to_flight = 0.3
        if name.startswith("stairs_up_"):
            sub_terrain.step_height_range = (0.05, 0.2)
    return cfg


def get_stairs_terrain_generator_up_down_stage2_obstacles():
    """``up_down_stairs`` with a static obstacle (a person or a cylinder) on up to one segment in each, walls along
    some segment edges, and stairs wide enough for the robot to clear walls on both sides."""
    return ObstacleTerrainGeneratorCfg(
        size=(12.0, 12.0),
        border_width=5.0,
        num_rows=10,
        num_cols=11,
        horizontal_scale=0.05,
        vertical_scale=0.025,
        slope_threshold=0.75,
        use_cache=False,
        sub_terrains={
            "stairs_up_a": MeshAscendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,
                variant_seed=0,
                percentage_side_floor=0.5,
                width_range=_OBSTACLE_STAIR_WIDTH_RANGE,
                obstacles=StairObstaclesCfg(),
                walls=_OBSTACLE_STAIR_WALLS,
            ),
            "stairs_up_b": MeshAscendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,
                variant_seed=1,
                percentage_side_floor=0.5,
                width_range=_OBSTACLE_STAIR_WIDTH_RANGE,
                obstacles=StairObstaclesCfg(),
                walls=_OBSTACLE_STAIR_WALLS,
            ),
            "stairs_up_c": MeshAscendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,
                variant_seed=2,
                percentage_side_floor=0.5,
                width_range=_OBSTACLE_STAIR_WIDTH_RANGE,
                obstacles=StairObstaclesCfg(),
                walls=_OBSTACLE_STAIR_WALLS,
            ),
            "stairs_up_d": MeshAscendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,
                variant_seed=3,
                percentage_side_floor=0.5,
                width_range=_OBSTACLE_STAIR_WIDTH_RANGE,
                obstacles=StairObstaclesCfg(),
                walls=_OBSTACLE_STAIR_WALLS,
            ),
            "stairs_up_e": MeshAscendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,
                variant_seed=4,
                percentage_side_floor=0.5,
                width_range=_OBSTACLE_STAIR_WIDTH_RANGE,
                obstacles=StairObstaclesCfg(),
                walls=_OBSTACLE_STAIR_WALLS,
            ),
            "stairs_down_a": MeshDescendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,
                variant_seed=0,
                percentage_side_floor=0.5,
                width_range=_OBSTACLE_STAIR_WIDTH_RANGE,
                obstacles=StairObstaclesCfg(),
                walls=_OBSTACLE_STAIR_WALLS,
            ),
            "stairs_down_b": MeshDescendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,
                variant_seed=1,
                percentage_side_floor=0.5,
                width_range=_OBSTACLE_STAIR_WIDTH_RANGE,
                obstacles=StairObstaclesCfg(),
                walls=_OBSTACLE_STAIR_WALLS,
            ),
            "stairs_down_c": MeshDescendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,
                variant_seed=2,
                percentage_side_floor=0.5,
                width_range=_OBSTACLE_STAIR_WIDTH_RANGE,
                obstacles=StairObstaclesCfg(),
                walls=_OBSTACLE_STAIR_WALLS,
            ),
            "stairs_down_d": MeshDescendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,
                variant_seed=3,
                percentage_side_floor=0.5,
                width_range=_OBSTACLE_STAIR_WIDTH_RANGE,
                obstacles=StairObstaclesCfg(),
                walls=_OBSTACLE_STAIR_WALLS,
            ),
            "stairs_down_e": MeshDescendingStairsTerrainCfg(
                proportion=0.1,
                num_rows=10,
                variant_seed=4,
                percentage_side_floor=0.5,
                width_range=(2.5, 3.5),
                obstacles=StairObstaclesCfg(),
                walls=_OBSTACLE_STAIR_WALLS,
            ),
            "flat": terrain_gen.MeshPlaneTerrainCfg(
                proportion=0.1,
            ),
        },
    )


def get_stepping_stones_terrain_generator():
    return TerrainGeneratorCfg(
        size=(8.0, 8.0),
        border_width=5.0,
        num_rows=10,
        num_cols=7,
        horizontal_scale=0.05,
        vertical_scale=0.01,
        slope_threshold=0.75,
        use_cache=False,
        sub_terrains={
            "flat": terrain_gen.MeshPlaneTerrainCfg(
                proportion=0.1,
            ),
            "boxes1": terrain_gen.MeshRandomGridTerrainCfg(
                proportion=0.1,
                grid_width=0.30,
                grid_height_range=(0.025, 0.10),
                platform_width=1.0,
            ),
            "boxes2": terrain_gen.MeshRandomGridTerrainCfg(
                proportion=0.1,
                grid_width=0.45,
                grid_height_range=(0.025, 0.15),
                platform_width=1.0,
            ),
            "boxes3": terrain_gen.MeshRandomGridTerrainCfg(
                proportion=0.1,
                grid_width=0.65,
                grid_height_range=(0.025, 0.15),
                platform_width=1.0,
            ),
            "boxes4": terrain_gen.MeshRandomGridTerrainCfg(
                proportion=0.1,
                grid_width=0.95,
                grid_height_range=(0.025, 0.20),
                platform_width=1.0,
            ),
            "stepping_stones_deep": terrain_gen.HfSteppingStonesTerrainCfg(
                proportion=0.1,
                stone_height_max=0.05,
                stone_width_range=(0.5, 0.8),
                stone_distance_range=(0.05, 0.15),
                holes_depth=-1,
                platform_width=1.5,
            ),
            "stepping_stones_shallow": terrain_gen.HfSteppingStonesTerrainCfg(
                proportion=0.1,
                stone_height_max=0.05,
                stone_width_range=(0.5, 1.0),
                stone_distance_range=(0.10, 0.15),
                holes_depth=-0.2,
                platform_width=1.5,
            ),
        },
    )


def get_single_box_terrain_generator():
    return TerrainGeneratorCfg(
        size=(8.0, 8.0),
        border_width=5.0,
        num_rows=10,
        num_cols=20,
        curriculum=True,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        use_cache=False,
        sub_terrains={
            "single_box": MeshSingleBoxTerrainCfg(
                proportion=1.0,
            ),
        },
    )


def get_flat_floor_stairs_terrain_generator():
    """Flat floor + one randomized staircase per tile.

    A general-purpose stairs terrain (training / inference / data collection).
    Each tile is independent (starts/ends at z = 0): a flat floor with a flat spawn
    pad at the front, followed by a staircase running in +X. Tiles are a 50/50 mix
    of ascending and descending:

    - Ascending: robot spawns on the floor (z = 0) and the stairs climb ahead.
    - Descending: robot spawns on an elevated pad (z = top height) and the stairs
      descend ahead down to the floor.

    Either way the robot spawns facing +X (towards the stairs) at the same (x, y);
    only the spawn z differs, so forward walking leads up- or down-stairs. Tread
    and rise scale with difficulty (tread shallower / rise taller as difficulty
    increases); width and the number of steps (3-20) are randomized per tile. The
    top step's tread (the landing) is randomized per tile between a single tread
    and filling the remaining tile length, so an ascending staircase ends in
    anything from a bare top ledge (with a drop back to the floor) to a full flat
    plateau.

    Ascending and descending are separate sub-terrains at equal proportion. With
    ``curriculum=True`` Isaac Lab assigns the sub-terrain type by column, so the
    ascending tiles fill one half of the grid and the descending tiles the other
    (a clean left/right split), while difficulty ladders along the rows.

    The tile is sized along X to fit the longest, deepest possible run
    (``pad_length + max_steps * max_tread``) without clamping the step count; the
    extra margin gives even that worst case room for the randomized landing to
    extend into (up to ~2 m of flat top).
    """
    ascending_cfg = MeshFlatFloorStairsTerrainCfg(proportion=0.5, descending=False)
    descending_cfg = MeshFlatFloorStairsTerrainCfg(proportion=0.5, descending=True)
    # Fit the longest, deepest run: deepest tread occurs at difficulty 0.
    max_run_x = ascending_cfg.pad_length + ascending_cfg.steps_range[1] * ascending_cfg.step_depth_range[1]
    size_x = max_run_x + 2.0  # margin → max flat-top landing room even at max run
    size_y = 4.0
    return TerrainGeneratorCfg(
        size=(size_x, size_y),
        border_width=5.0,
        num_rows=10,
        num_cols=10,
        horizontal_scale=0.05,
        vertical_scale=0.025,
        slope_threshold=0.75,
        use_cache=False,
        sub_terrains={
            "flat_floor_stairs_up": ascending_cfg,
            "flat_floor_stairs_down": descending_cfg,
        },
    )


def get_terrain_generator(terrain_type):
    if terrain_type == "flat":
        return get_flat_terrain_generator()
    elif terrain_type == "uneven":
        return get_uneven_terrain_generator()
    elif terrain_type == "testing":
        return get_testing_terrain_generator()
    elif terrain_type == "slope":
        return get_slope_terrain_generator()
    elif terrain_type == "rand_rough":
        return get_rand_rough_terrain_generator()
    elif terrain_type == "box":
        return get_box_terrain_generator()
    elif terrain_type == "random_box":
        return get_random_box_terrain_generator()
    elif terrain_type == "random_boxes":
        return get_random_boxes_terrain_generator()
    elif terrain_type == "random_obstacles":
        return get_random_obstacles_terrain_generator()
    elif terrain_type in ("ascending_stairs", "stairway_to_heaven"):
        return get_stairs_terrain_generator_stage2()
    elif terrain_type == "stairway_to_heaven_obstacles":
        return get_stairs_terrain_generator_stage2_obstacles()
    elif terrain_type == "stairway_to_heaven_dense_obstacles":
        return get_stairs_terrain_generator_stage2_dense_obstacles()
    elif terrain_type == "stairway_to_heaven_dense_narrow_obstacles":
        return get_stairs_terrain_generator_stage2_dense_narrow_obstacles()
    elif terrain_type == "stairway_to_hell_obstacles":
        return get_stairs_terrain_generator_descent_stage2_obstacles()
    elif terrain_type == "stairway_to_hell_dense_narrow_obstacles":
        return get_stairs_terrain_generator_descent_stage2_dense_narrow_obstacles()
    elif terrain_type == "upstairs_downstairs_mixed":
        return get_upstairs_downstairs_mixed_terrain_generator()
    elif terrain_type == "stairs_stage1":
        return get_stairs_terrain_generator_stage1()
    elif terrain_type == "stairs_stage1_low_start":
        return get_stairs_terrain_generator_stage1(ascending_step_height_range=(0.01, 0.2))
    elif terrain_type == "stairs_stage1_mixed":
        return get_stairs_terrain_generator_stage1_mixed()
    elif terrain_type in ("descending_stairs", "stairway_to_hell"):
        return get_stairs_terrain_generator_descent_stage2()
    elif terrain_type == "stairway_to_hell_walls":
        return get_stairs_terrain_generator_descent_stage2_walls()
    elif terrain_type == "up_down_stairs":
        return get_stairs_terrain_generator_up_down_stage2()
    elif terrain_type == "up_down_stairs_walls":
        return get_stairs_terrain_generator_up_down_stage2_walls()
    elif terrain_type == "up_down_stairs_step_to":
        return get_stairs_terrain_generator_up_down_step_to_stage2()
    elif terrain_type == "up_down_stairs_obstacles":
        return get_stairs_terrain_generator_up_down_stage2_obstacles()
    elif terrain_type == "stepping_stones":
        return get_stepping_stones_terrain_generator()
    elif terrain_type == "single_box":
        return get_single_box_terrain_generator()
    elif terrain_type == "flat_floor_stairs":
        return get_flat_floor_stairs_terrain_generator()
    else:
        raise NotImplementedError(f"Terrain type {terrain_type} not found")

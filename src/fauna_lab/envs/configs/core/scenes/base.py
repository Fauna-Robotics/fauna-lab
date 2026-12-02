# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
from dataclasses import MISSING

import isaaclab.sim as sim_utils  # type: ignore
from isaaclab.assets import (  # type: ignore
    ArticulationCfg,
    AssetBaseCfg,
)
from isaaclab.scene import InteractiveSceneCfg  # type: ignore
from isaaclab.sensors import (  # type: ignore
    ImuCfg,
    RayCasterCfg,
    patterns,
)
from isaaclab.terrains import TerrainImporterCfg  # type: ignore
from isaaclab.utils import configclass  # type: ignore
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR  # type: ignore

from fauna_lab.envs.configs.materials import checkerboard_white_material
from fauna_lab.envs.configs.terrains.terrains import get_flat_terrain_generator
from fauna_lab.envs.patterns.tof_patterns_cfg import VL53L5CXToFArrayPatternCfg
from fauna_lab.envs.sensors.contact_sensor import FaunaContactSensorCfg
from fauna_lab.envs.sensors.link_frame_imu_cfg import LinkFrameImuCfg

# Re-exported: the deploy-side scene code imports it from here.

FOOT_CONTACT_FORCE_FILTER_PRIMS = [
    "{ENV_REGEX_NS}/Robot/pelvis",
    "{ENV_REGEX_NS}/Robot/left_hip",
    "{ENV_REGEX_NS}/Robot/right_hip",
    "{ENV_REGEX_NS}/Robot/left_femur_upper",
    "{ENV_REGEX_NS}/Robot/left_femur_lower",
    "{ENV_REGEX_NS}/Robot/right_femur_upper",
    "{ENV_REGEX_NS}/Robot/right_femur_lower",
    "{ENV_REGEX_NS}/Robot/left_tibia",
    "{ENV_REGEX_NS}/Robot/right_tibia",
]


LINK_TAG = "_link"


BASE_SIM_DT = 0.005


BASE_DECIMATION = 4


BASE_SENSOR_UPDATE_PERIOD = BASE_DECIMATION * BASE_SIM_DT  # 0.02


BASE_PHYSICS_MATERIAL = sim_utils.RigidBodyMaterialCfg(
    friction_combine_mode="multiply",
    restitution_combine_mode="multiply",
    static_friction=1.0,
    dynamic_friction=1.0,
)


BASE_TERRAIN_CFG = TerrainImporterCfg(
    prim_path="/World/ground",
    terrain_type="generator",
    terrain_generator=get_flat_terrain_generator(),
    collision_group=-1,
    physics_material=BASE_PHYSICS_MATERIAL,
    visual_material=checkerboard_white_material(texture_scale=(0.125, 0.125)),
    debug_vis=False,
)


@configclass
class BaseSceneCfg(InteractiveSceneCfg):
    """Configuration for the terrain scene with a legged robot."""

    robot: ArticulationCfg = MISSING

    terrain = copy.deepcopy(BASE_TERRAIN_CFG)

    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/pelvis",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),  # type: ignore
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
        update_period=BASE_SENSOR_UPDATE_PERIOD,
    )

    left_foot_height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/left_foot",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.001, size=[0.0005, 0.0005]),  # type: ignore
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
        update_period=BASE_SENSOR_UPDATE_PERIOD,
    )

    right_foot_height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/right_foot",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.001, size=[0.0005, 0.0005]),  # type: ignore
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
        update_period=BASE_SENSOR_UPDATE_PERIOD,
    )

    contact_forces = FaunaContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=3,
        track_air_time=True,
        force_threshold=0.0001,
        update_period=BASE_SIM_DT,
    )

    left_foot_contact_forces = FaunaContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/left_foot",
        history_length=3,
        track_air_time=True,
        force_threshold=0.0001,
        filter_prim_paths_expr=FOOT_CONTACT_FORCE_FILTER_PRIMS + ["{ENV_REGEX_NS}/Robot/right_foot"],
    )
    right_foot_contact_forces = FaunaContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/right_foot",
        history_length=3,
        track_air_time=True,
        force_threshold=0.0001,
        filter_prim_paths_expr=FOOT_CONTACT_FORCE_FILTER_PRIMS + ["{ENV_REGEX_NS}/Robot/left_foot"],
    )

    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DistantLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            color=(0.13, 0.13, 0.13),
            intensity=7500.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )

    imu = ImuCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso",
        # 90° around Z, xyzw convention.
        offset=ImuCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.7071081, 0.7071055)),
        update_period=BASE_SENSOR_UPDATE_PERIOD,
    )

    tof = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0)),
        ray_alignment="base",
        pattern_cfg=VL53L5CXToFArrayPatternCfg(),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
    )


@configclass
class SproutBaseSceneCfg(BaseSceneCfg):
    """Base scene configuration for the Sprout robot."""

    imu = LinkFrameImuCfg(prim_path="{ENV_REGEX_NS}/Robot/torso_link", update_period=BASE_SENSOR_UPDATE_PERIOD)

    def _replace_prim_paths(self, prim_paths: list[str] | str) -> list[str] | str:
        """Helper function to add _link suffix to all prim paths that need it."""
        if isinstance(prim_paths, list):
            sprout_contact_prims = prim_paths.copy()
            for i, prim in enumerate(sprout_contact_prims):
                if not prim.endswith(LINK_TAG):
                    sprout_contact_prims[i] += LINK_TAG
            return sprout_contact_prims
        elif isinstance(prim_paths, str):
            if not prim_paths.endswith(LINK_TAG):
                prim_paths += LINK_TAG
            return prim_paths
        else:
            raise ValueError("prim_paths must be a list or a string.")

    def __post_init__(self):
        super().__post_init__()

        # Replace the names of relevant prim paths and body expressions to match Sprout's convention.
        targets: list[tuple[str, tuple[str, ...]]] = [
            ("imu", ("prim_path",)),
            ("left_foot_contact_forces", ("prim_path", "filter_prim_paths_expr")),
            ("right_foot_contact_forces", ("prim_path", "filter_prim_paths_expr")),
            ("left_foot_height_scanner", ("prim_path",)),
            ("right_foot_height_scanner", ("prim_path",)),
            ("height_scanner", ("prim_path",)),
            ("front_left_tof", ("prim_path",)),
            ("front_right_tof", ("prim_path",)),
            ("back_left_tof", ("prim_path",)),
            ("back_right_tof", ("prim_path",)),
            ("tof", ("prim_path",)),
        ]

        for attr, fields in targets:
            obj = getattr(self, attr, None)
            if obj is not None:
                for field in fields:
                    setattr(obj, field, self._replace_prim_paths(getattr(obj, field)))

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import dataclasses

from isaaclab.envs import ManagerBasedRLEnvCfg  # type: ignore
from isaaclab.sim import SimulationCfg  # type: ignore
from isaaclab.utils import configclass  # type: ignore

from fauna_lab.envs.configs.core.rewards.gcr import GCRRewardGroupsCfg
from fauna_lab.envs.configs.core.scenes.base import BASE_DECIMATION, BASE_PHYSICS_MATERIAL, BASE_SIM_DT
from fauna_lab.envs.physics_backend import backend_physics


def _validate_configclass_decorators(instance: object) -> None:
    """Validate that all nested config classes have the @configclass decorator.

    Walks the instance's configclass field tree and checks that every class
    inheriting from a @configclass-decorated parent is itself decorated.
    Without the decorator, class-level field overrides in subclasses are
    silently ignored because the parent's __init__ doesn't know about them.
    """
    errors: list[str] = []
    visited: set[int] = set()

    def _walk(obj: object) -> None:
        obj_id = id(obj)
        if obj_id in visited:
            return
        visited.add(obj_id)

        cls = type(obj)

        has_configclass_parent = any(
            "__dataclass_fields__" in base.__dict__ for base in cls.__mro__[1:] if base is not object
        )
        if has_configclass_parent and "__dataclass_fields__" not in cls.__dict__:
            qualified = f"{cls.__module__}.{cls.__qualname__}"
            if qualified not in errors:
                errors.append(qualified)

        if dataclasses.is_dataclass(obj):
            for field in dataclasses.fields(obj):
                value = getattr(obj, field.name, None)
                if value is not None and dataclasses.is_dataclass(value):
                    _walk(value)

    _walk(instance)

    if errors:
        raise TypeError(
            "The following classes inherit from a @configclass-decorated parent "
            "but are missing the @configclass decorator. This causes "
            "field overrides in subclasses to be silently ignored:\n" + "\n".join(f"  - {e}" for e in errors)
        )


@configclass
class BaseEnvCfg(ManagerBasedRLEnvCfg):
    sim: SimulationCfg = SimulationCfg(
        dt=BASE_SIM_DT,
        render_interval=BASE_DECIMATION,
        physics_material=BASE_PHYSICS_MATERIAL,
        # fauna runs its own DC-motor / current-limited actuator model in
        # CurrentLimitedArticulation, so neither backend may execute the actuators
        # natively. Lab defaults this to True and rejects DelayedDCMotorCfg.
        use_newton_actuators=False,
        physics=backend_physics(),
    )
    decimation: int = BASE_DECIMATION
    episode_length_s: float = 20.0
    n_history: int = 6

    gcr_reward_groups: GCRRewardGroupsCfg | None = None
    """Task/regularizer partition of this env's reward terms, read only by GCR-PPO."""

    def _overrides_for_play(self) -> None:
        pass

    def _check_timing_consistency(self) -> None:
        """Assert that sim/sensor timing relationships are consistent."""
        policy_dt = self.decimation * self.sim.dt

        assert self.sim.render_interval == self.decimation, (
            f"render_interval ({self.sim.render_interval}) != decimation ({self.decimation})"
        )

        sensors = ["imu", "height_scanner", "left_foot_height_scanner", "right_foot_height_scanner"]
        for name in sensors:
            sensor = getattr(self.scene, name, None)
            if sensor is not None:
                assert sensor.update_period == policy_dt, (
                    f"scene.{name}.update_period ({sensor.update_period}) != decimation * dt ({policy_dt})"
                )

        if getattr(self.scene, "contact_forces", None) is not None:
            assert self.scene.contact_forces.update_period == self.sim.dt, (
                f"scene.contact_forces.update_period ({self.scene.contact_forces.update_period}) != "
                f"sim.dt ({self.sim.dt})"
            )

    def __post_init__(self):
        super().__post_init__()

        # Terrain curriculum flag depends on whether curriculum config has terrain_levels.
        # This cross-field dependency can't be expressed declaratively, so it runs here.
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.curriculum = (
                getattr(self.curriculum, "terrain_levels", None) is not None
            )

        _validate_configclass_decorators(self)
        self._check_timing_consistency()

# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fauna's ManagerBasedRLEnv with optional step timing instrumentation."""

from __future__ import annotations

import contextlib
import os
from typing import TYPE_CHECKING, Any

import torch
from isaaclab.envs.common import VecEnvStepReturn
from isaaclab.envs.manager_based_env import ManagerBasedEnv as IsaacLabManagerBasedEnv
from isaaclab.envs.manager_based_rl_env import ManagerBasedRLEnv as IsaacLabManagerBasedRLEnv
from isaaclab.utils.version import has_kit

from fauna_lab.envs._newton_compat import require_flat_mujoco_ground
from fauna_lab.envs.guide_materials import guide_materials_dropped_at_spawn
from fauna_lab.envs.headless import HEADLESS
from fauna_lab.envs.physics_backend import is_newton_physics, newton_uses_mujoco_contacts
from fauna_lab.envs.step_timer import StepTimer
from fauna_lab.envs.utils.env_ids import as_env_ids

if TYPE_CHECKING:
    from isaaclab.envs.manager_based_rl_env_cfg import ManagerBasedRLEnvCfg


_ENABLE_STEP_TIMING = bool(int(os.environ.get("FAUNA_STEP_TIMING", "0")))


_STEP_TIMING_INTERVAL = int(os.environ.get("FAUNA_STEP_TIMING_INTERVAL", "100"))

# Builds a replacement env step as ``factory(env) -> stepper | None``; code that provides one
# registers it here. A stepper's ``step(action)`` runs in place of Isaac Lab's.
STEPPER_FACTORY = None

# ``() -> bool``: whether an env keeps Newton's folded decimation loop (see
# ``ManagerBasedRLEnv._step_physics_per_substep``). Code that wants that option registers it here.
KEEP_FOLDED_PHYSICS_LOOP = None


def _kit_renders_scene() -> bool:
    """Whether Kit populates the stage into Fabric for its renderer: an app started with cameras or a GUI."""
    if not has_kit():
        return False
    import carb.settings  # noqa: PLC0415

    return bool(carb.settings.get_settings().get("/app/useFabricSceneDelegate"))


def destroy_ui_window(env: IsaacLabManagerBasedEnv) -> None:
    """Release ``env``'s UI window widgets so the window, and the env, can be collected.

    Call before ``env.close()``. The window's widget models hold its bound methods
    as callbacks from C++, and the window holds those models in
    ``ui_window_elements``. Python's garbage collector cannot see the C++ half of
    that cycle, so dropping ``env._window`` (all Isaac Lab's ``close()`` does)
    leaves the env and its GPU buffers resident for the life of the process.
    """
    window = getattr(env, "_window", None)
    if window is None:
        return
    if getattr(window, "ui_window", None) is not None:
        window.ui_window.visible = False
        window.ui_window.destroy()
        window.ui_window = None
    for attr in ("ui_window_elements", "_ui_listeners"):
        container = getattr(window, attr, None)
        if container is not None:
            container.clear()


class ManagerBasedRLEnv(IsaacLabManagerBasedRLEnv):
    """ManagerBasedRLEnv with optional step timing instrumentation.

    Enable timing by setting FAUNA_STEP_TIMING=1 environment variable.
    Configure print interval with FAUNA_STEP_TIMING_INTERVAL (default: 100).
    Timing wraps the managers the step calls (see :mod:`fauna_lab.envs.step_timer`), so a
    timed step runs the same operations as an untimed one.
    """

    def __init__(
        self,
        cfg: ManagerBasedRLEnvCfg,
        render_mode: str | None = None,
        **kwargs,
    ):
        if is_newton_physics(cfg.sim.physics) and newton_uses_mujoco_contacts():
            require_flat_mujoco_ground(getattr(cfg.scene, "terrain", None))
        with guide_materials_dropped_at_spawn(cfg.scene) if _kit_renders_scene() else contextlib.nullcontext():
            super().__init__(cfg=cfg, render_mode=render_mode, **kwargs)
        self._step_physics_per_substep()

        # None runs Isaac Lab's step.
        self._stepper = STEPPER_FACTORY(self) if STEPPER_FACTORY is not None else None

        self._step_timer: StepTimer | None = None
        if _ENABLE_STEP_TIMING:
            self._step_timer = StepTimer(_STEP_TIMING_INTERVAL)
            self._install_step_timers(self._step_timer)
            print("[FAUNA_STEP_TIMING] Step timing instrumentation enabled")

    def _step_physics_per_substep(self) -> None:
        """Have Newton step one physics substep per ``sim.step`` when it could fold the loop.

        Newton folds the decimation loop into one ``sim.step`` when every actuator is
        graph-safe. It then updates sensors once per env step
        and the scene updates once with the env step's dt, so contact histories and air
        times are sampled at the env rate instead of the physics rate. Unfolding the loop
        keeps the actuator model inside Newton's graph while sensors, scene updates and
        action application run every substep, as they do with eager actuators.
        """
        if not self._physics_handles_decimation or (
            KEEP_FOLDED_PHYSICS_LOOP is not None and KEEP_FOLDED_PHYSICS_LOOP()
        ):
            return
        self.sim.physics_manager.set_decimation(1)
        self._physics_handles_decimation = False

    def reset(
        self,
        env_ids: torch.Tensor | slice | None = slice(None),
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ):
        return super().reset(as_env_ids(env_ids, self.num_envs, self.device), seed=seed, options=options)

    def reset_to(self, state, env_ids: torch.Tensor | slice | None = slice(None), seed=None, is_relative=False):
        return super().reset_to(state, as_env_ids(env_ids, self.num_envs, self.device), seed, is_relative)

    def _reset_idx(self, env_ids: torch.Tensor | slice):
        super()._reset_idx(as_env_ids(env_ids, self.num_envs, self.device))

    def close(self):
        if not getattr(self, "_is_closed", False):
            destroy_ui_window(self)
            # A stepper can hold the scene's sensors. Kept alive, a RayCaster never runs the
            # __del__ that empties its class-level mesh cache, and the next env in the process
            # fails cfg.validate() walking into the cached warp meshes.
            self._stepper = None
        super().close()

    def _install_step_timers(self, timer: StepTimer) -> None:
        """Wrap the manager calls of a step, one timed phase each."""
        timer.wrap("action_process", self.action_manager, "process_action")
        timer.wrap("action_apply", self.action_manager, "apply_action")
        timer.wrap("termination", self.termination_manager, "compute")
        timer.wrap("reward", self.reward_manager, "compute")
        timer.wrap("reset", self, "_reset_idx")
        for name, term in self.command_manager._terms.items():
            timer.wrap("commands", term, "compute", label=name)
        timer.wrap("events", self.event_manager, "apply")
        timer.wrap("observation", self.observation_manager, "compute")
        for method in (
            "record_pre_step",
            "record_post_physics_decimation_step",
            "record_post_step",
            "record_pre_reset",
            "record_post_reset",
        ):
            timer.wrap("recorder", self.recorder_manager, method)

    def step(self, action: torch.Tensor) -> VecEnvStepReturn:
        """Isaac Lab's step, or the registered stepper's; ``FAUNA_STEP_TIMING=1`` times Isaac Lab's phases."""
        if self._stepper is not None:
            return self._stepper.step(action)
        if self._step_timer is None:
            return self._step_impl(action)
        return self._step_timer.step(self._step_impl, action)

    def _step_impl(self, action: torch.Tensor) -> VecEnvStepReturn:
        return super().step(action)

    def setup_manager_visualizers(self):
        """Creates live visualizers with meaningful series labels.

        Uses :class:`LabeledManagerLiveVisualizer` which auto-detects joint/body
        names from term configs and passes them as legend labels to the plots.

        The visualizers draw into Kit's UI, and ``omni.ui`` is absent from a
        headless Kit runtime, so there is nothing to build without a viewport.
        """
        if HEADLESS:
            self.manager_visualizers = {}
            return

        from fauna_lab.envs.ui.labeled_visualizer import LabeledManagerLiveVisualizer

        self.manager_visualizers = {
            "action_manager": LabeledManagerLiveVisualizer(manager=self.action_manager),
            "observation_manager": LabeledManagerLiveVisualizer(manager=self.observation_manager),
            "command_manager": LabeledManagerLiveVisualizer(manager=self.command_manager),
            "termination_manager": LabeledManagerLiveVisualizer(manager=self.termination_manager),
            "reward_manager": LabeledManagerLiveVisualizer(manager=self.reward_manager),
            "curriculum_manager": LabeledManagerLiveVisualizer(manager=self.curriculum_manager),
        }

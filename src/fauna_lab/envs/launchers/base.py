# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import random
import re
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path

import gymnasium as gym
import numpy as np
import omni.log  # type: ignore
import torch
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg  # type: ignore
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # type: ignore

from fauna_lab.envs import paths
from fauna_lab.envs.config_checker import check_config
from fauna_lab.envs.config_overrides import ConfigOverrideError, apply_overrides
from fauna_lab.envs.headless import HEADLESS
from fauna_lab.envs.utils.utils import (
    apply_eval_mode_edits,
    modify_env_decimation,
    modify_env_from_config,
    modify_terrain_generator,
)
from fauna_lab.envs.video import ClipRecorder, add_video_visualizer, kit_frame_source


def ensure_tasks_registered() -> None:
    """Import :mod:`fauna_lab.envs.tasks` for its ``gym.register`` side effects.

    Called at the registry-touching call sites rather than at module scope: importing the task
    module executes every env config, so a module-scope import puts the whole config tree in the
    import graph of anything that touches a launcher.
    """
    import fauna_lab.envs.tasks  # noqa: F401


def checkpoint_log_root(exp_cfg: dict) -> str:
    """Raw ``<log_path>/<group>`` root for checkpoint resolution. Kept as a string (not a
    ``Path``) so a URI scheme survives — ``Path()`` collapses ``scheme://`` to ``scheme:/``."""
    log_path = str(exp_cfg["experiment"]["log_path"]).rstrip("/")
    return f"{log_path}/{exp_cfg['experiment']['group']}"


def resolve_inference_checkpoint(log_root, run_name: str, checkpoint: str) -> str:
    """Resolve an inference checkpoint to a local ``.pt`` path.

    Shared by every inference launcher. ``log_root`` is the raw ``<log_path>/<group>`` from
    :func:`checkpoint_log_root`. A root with a registered URI scheme is resolved by that scheme's
    checkpoint resolver (see :func:`fauna_lab.envs.paths.register_scheme`); a local root reads
    off disk via ``get_checkpoint_path``. The returned path is always a real local file.
    """
    root = str(log_root)
    handler = paths.scheme_handler(root)
    if handler is not None:
        if handler.checkpoint is None:
            raise ValueError(f"No checkpoint resolver is registered for {root!r}.")
        return handler.checkpoint(root, run_name, checkpoint)
    # get_checkpoint_path only tries the alphabetically-last child dir, so one checkpoint-less dir
    # hides every run behind it. ``$``-anchored: its ``run_dir`` arg is an unanchored re.match.
    root_path = Path(root).resolve()
    candidates = sorted(p.name for p in root_path.iterdir() if p.is_dir() and re.match(run_name, p.name))
    for name in reversed(candidates):
        try:
            return get_checkpoint_path(root_path, f"{re.escape(name)}$", checkpoint)
        except ValueError:
            continue
    raise FileNotFoundError(
        f"No checkpoint matching {checkpoint!r} in any run matching {run_name!r} under {root_path}."
    )


def resolve_inference_resume_path(exp_cfg: dict, run_name: str, checkpoint_override: Path | None) -> Path:
    """Resolve, without loading, an inference run's checkpoint.

    Called before the env is built: :meth:`Launcher._run_artifact_dir` anchors on this path's run
    dir, which the video wrapper needs at ``gym.make`` time. Loading it needs the runner.
    """
    if checkpoint_override is not None:
        resume_path = Path(checkpoint_override)
    else:
        resume_path = Path(
            resolve_inference_checkpoint(checkpoint_log_root(exp_cfg), run_name, exp_cfg["inference"]["checkpoint"])
        )
    if not resume_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {resume_path}")
    return resume_path


def _apply_env_cfg_overrides(env_cfg, overrides: dict | None, training_task: str | None = None) -> list[str]:
    """Apply ``environment.env_cfg_overrides`` as training does; returns the paths applied.

    One the play env cfg refuses is skipped, with a warning, if the training task's env cfg takes it: a play task may
    drop or replace what a training override targets, such as a reward term. Any other refusal raises.
    """
    applied = []
    training_cfg = None
    for path, value in dict(overrides or {}).items():
        try:
            apply_overrides(env_cfg, {path: value})
        except ConfigOverrideError as err:
            if training_task is None:
                raise
            if training_cfg is None:
                training_cfg = load_cfg_from_registry(training_task, "env_cfg_entry_point")
            try:
                apply_overrides(training_cfg, {path: value})
            except ConfigOverrideError:
                raise err from None
            print(f"[WARN] Inference skips environment.env_cfg_overrides {path!r}: {err.reason}")
        else:
            applied.append(path)
    if applied:
        print(f"[INFO] Inference applied environment.env_cfg_overrides: {applied}")
    return applied


def build_inference_env_and_agent_cfg(exp_cfg: dict):
    """Build the env/agent configs for inference style runs (eval-mode)."""
    ensure_tasks_registered()
    env_cfg = parse_env_cfg(
        exp_cfg["inference"]["task"],
        device=exp_cfg["inference"]["device"],
        num_envs=exp_cfg["inference"]["num_envs"],
        use_fabric=not exp_cfg["inference"]["disable_fabric"],
    )

    task = exp_cfg["inference"]["task"]

    env_cfg = modify_env_from_config(exp_cfg=exp_cfg, env_cfg=env_cfg, eval_mode=True)
    if _apply_env_cfg_overrides(
        env_cfg, exp_cfg.get("environment", {}).get("env_cfg_overrides"), exp_cfg.get("training", {}).get("task")
    ):
        apply_eval_mode_edits(exp_cfg, env_cfg)

    env_cfg = modify_terrain_generator(env_cfg, exp_cfg["inference"]["terrain_generator"])
    env_cfg, decimation_multiplier = modify_env_decimation(env_cfg, exp_cfg["inference"]["logging_decimation"])

    agent_cfg = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
    return task, env_cfg, agent_cfg, decimation_multiplier


class _RecordClips(gym.Wrapper):
    """Hand every env step to a :class:`ClipRecorder`."""

    def __init__(self, env: gym.Env, recorder: ClipRecorder):
        super().__init__(env)
        self.recorder = recorder

    def step(self, action):
        result = self.env.step(action)
        self.recorder.capture()
        return result

    def close(self):
        self.recorder.close()
        return super().close()


class Launcher(ABC):
    def __init__(self, yaml_config_data: dict) -> None:
        self._exp_cfg = check_config(yaml_config_data)

        self._resume_path: str | Path | None = None

        self._load_env_agent_cfg()

        self._get_run_log_dir()

        # Seed RNG before env + model construction so both the Isaac env
        # initialization and the policy weight_init (run inside the model
        # __init__ during _create_env_and_runner) are reproducible across runs.
        self._maybe_seed_training()

        self._create_env_and_runner()

        self._validate_manager_env_compatibility()

        self._init_newton_viewer_keys()

    def _init_newton_viewer_keys(self) -> None:
        """Wire R (reset) and P (pause) into the Newton standalone viewer.

        Under ``--viz newton``, X11 keyboard focus is on the Newton GL window, not
        on Omniverse Kit, so the carb/omni.appwindow subscription used by Kit-based
        teleop classes never fires. Newton's ``ViewerGL`` exposes
        ``renderer.register_key_press`` which receives pyglet keycodes; hook the
        same R/P semantics there.
        """
        sim = getattr(self._env.unwrapped, "sim", None)
        viewers = []
        for viz in getattr(sim, "visualizers", []) or []:
            inner = getattr(viz, "_viewer", None)
            renderer = getattr(inner, "renderer", None) if inner is not None else None
            if renderer is not None and hasattr(renderer, "register_key_press"):
                viewers.append(renderer)
        if not viewers:
            return

        try:
            import pyglet.window.key as pkey
        except Exception:
            return

        if not hasattr(self._env.unwrapped, "physics_paused"):
            self._env.unwrapped.physics_paused = False

        def _on_key_press(symbol, _modifiers):
            if symbol == pkey.R:
                print("Resetting environment")
                self._env.reset()
                return
            if symbol == pkey.P:
                self._env.unwrapped.physics_paused = not self._env.unwrapped.physics_paused
                status = "PAUSED" if self._env.unwrapped.physics_paused else "RESUMED"
                print(f"Physics simulation {status}")
                return
            for term in self._iter_newton_key_handlers():
                if term.handle_newton_key(symbol, pkey):
                    return

        for renderer in viewers:
            renderer.register_key_press(_on_key_press)

    def _iter_newton_key_handlers(self):
        """Yield command terms that expose a ``handle_newton_key`` hook."""
        cm = getattr(self._env.unwrapped, "command_manager", None)
        terms = getattr(cm, "_terms", None) if cm is not None else None
        if not terms:
            return
        for term in terms.values():
            if hasattr(term, "handle_newton_key"):
                yield term

    def _maybe_seed_training(self) -> None:
        """Seed Python/NumPy/torch RNGs from ``training.seed`` for reproducibility.

        Called before env + model construction so the policy ``weight_init``
        (orthogonal init, run inside the model ``__init__``) and any env-side
        RNG draws produce the same result across runs with the same seed.
        No-op if ``training.seed`` is absent.
        """
        seed = self._exp_cfg.get("training", {}).get("seed")
        if seed is None:
            return
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        omni.log.info(f"[Launcher] Seeded training RNG with seed={seed}")

    def _validate_manager_env_compatibility(self) -> None:  # noqa: B027 - a hook, empty by default
        """Raise if the env class cannot run the env cfg. The shipped tasks need no check; subclasses add theirs."""

    def _run_artifact_dir(self) -> Path:
        """Local run dir for artifacts written outside the runner.

        Never ``<log_path>/<group>``: an artifact there sorts after a ``2026-…`` timestamp and so
        shadows every run during checkpoint resolution, and is no local path at all when
        ``log_path`` is a URI.
        """
        if self._runner_log_dir is not None:
            return Path(self._runner_log_dir)
        if self._resume_path is None:
            raise RuntimeError("No run dir for artifacts: neither a runner log dir nor a checkpoint is set.")
        return Path(self._resume_path).parent

    def _create_env_and_runner(self) -> None:
        from fauna_lab.envs import validation

        video_cfg = self._exp_cfg["inference_video"]
        record_video = video_cfg["enabled"]
        manual_capture = video_cfg.get("manual_capture", False)

        if record_video:
            self._env_cfg = add_video_visualizer(self._env_cfg, video_cfg, headless=HEADLESS)

        ensure_tasks_registered()
        self._env = gym.make(self._task, cfg=self._env_cfg)  # type: ignore

        validation.check_all_joints_have_actuators(self._env)

        if record_video and not manual_capture:
            video_folder = video_cfg.get("folder") or str(self._run_artifact_dir() / "inference_videos")
            interval = video_cfg["interval"]
            video_length = video_cfg["length"]
            if 0 < interval < video_length:
                omni.log.warn(
                    f"inference_video.interval ({interval}) < length ({video_length}); "
                    f"a clip start inside a clip still recording is skipped, so a new clip starts every "
                    f"{video_length} steps, not every {interval}."
                )
            # Clip-name prefix: explicit config value, else <run_dir>-<checkpoint_stem>
            # from the resolved checkpoint (its parent dir is the run dir for both
            # cached and local paths), else "rl-video".
            name_prefix = video_cfg.get("name_prefix")
            if not name_prefix and getattr(self, "_resume_path", None):
                ckpt = Path(self._resume_path)
                name_prefix = f"{ckpt.parent.name}-{ckpt.stem}"
            omni.log.info(f"Recording inference video to: {video_folder}")
            self._env = _RecordClips(
                self._env,
                self._clip_recorder(
                    frame_source=kit_frame_source(self._env, video_cfg),
                    folder=video_folder,
                    length=video_length,
                    interval=interval,
                    name_prefix=name_prefix or "rl-video",
                    fps=max(1, round(1.0 / self._env.unwrapped.step_dt)),
                ),
            )

        self._env = self._agent_cfg.vec_env_wrapper(self._env)
        self._runner = self._agent_cfg.runner_class(
            self._env,
            self._agent_cfg,
            log_dir=self._runner_log_dir,
            device=self._agent_cfg.device,
        )

    def _clip_recorder(self, **kwargs) -> ClipRecorder:
        """The ``inference_video`` recorder; a launcher overrides it to name clips or act on each one written."""
        return ClipRecorder(**kwargs)

    def update_log_start_time(self) -> None:
        current_time = datetime.now(timezone.utc)
        self._log_start_time = current_time.strftime("%Y-%m-%dT%H-%M-%S") + f"-{current_time.microsecond // 1000:03d}Z"

    @abstractmethod
    def _load_env_agent_cfg(self) -> None:
        pass

    def _get_run_log_dir(self) -> None:
        self._log_root_path = Path(self._exp_cfg["experiment"]["log_path"]) / self._exp_cfg["experiment"]["group"]
        omni.log.info(f"Logging experiment in directory: {self._log_root_path}")

        self._runner_log_dir = None

    @abstractmethod
    def terminate(self) -> None:
        pass

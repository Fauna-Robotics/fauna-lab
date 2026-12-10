# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import re
from datetime import datetime, timezone
from pathlib import Path

import git
import omni.log  # type: ignore
from isaaclab.utils.io import dump_yaml  # type: ignore
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg  # type: ignore
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # type: ignore

from fauna_lab.envs.config_overrides import apply_overrides
from fauna_lab.envs.launchers.base import Launcher, ensure_tasks_registered
from fauna_lab.envs.training_artifacts import (
    AGENT_PARAMS_FILE_NAME,
    ENV_PARAMS_FILE_NAME,
    PARAMS_DIRECTORY,
)
from fauna_lab.envs.utils.utils import (
    modify_env_from_config,
    save_json_data,
    size_physx_buffers,
)
from fauna_lab.envs.video import ClipRecorder

# wandb Run IDs must match ``[A-Za-z0-9_-]`` (rejects dots, spaces, ...). wandb Artifact
# names are permissive of ``.`` too, but we sanitize *both* on this stricter alphabet so a
# single ``run_name`` produces the same slug across every sink (wandb URL, artifact name,
# on-disk run dir). run_name is empty at rest in most configs (filled at submit time), so we
# don't reject it — the ``<timestamp>_`` prefix keeps the wandb run ID / on-disk identifiers
# unique. We only sanitize (below) so a non-empty name produces the same safe slug across every
# sink.
_RUN_NAME_ALPHABET = re.compile(r"[^A-Za-z0-9_-]")


def _sanitize_run_name(run_name: str) -> str:
    return _RUN_NAME_ALPHABET.sub("-", run_name)


class TrainLauncher(Launcher):
    def __init__(self, yaml_config_data: dict, env_cfg_overrides: dict | None = None) -> None:
        # Stash for _load_env_agent_cfg; sweep overrides are applied at the tail of that
        # step so the env_cfg passed to gym.make in base._create_env_and_runner already
        # reflects them. Keeping the coupling here (not on Launcher) means inference
        # launchers don't inherit a hook they never populate.
        self._env_cfg_overrides = env_cfg_overrides
        super().__init__(yaml_config_data)

        if self._exp_cfg["training"]["resume_train_params"]["resume_training"]:
            self._resume_training_from_checkpoint()

        params_dir = self._runner_log_dir / PARAMS_DIRECTORY  # type: ignore
        dump_yaml(str(params_dir / ENV_PARAMS_FILE_NAME), self._env_cfg)
        dump_yaml(str(params_dir / AGENT_PARAMS_FILE_NAME), self._agent_cfg)
        self._save_training_metadata()

    def _git_metadata(self) -> dict:
        """Branch and commit of the checkout this process runs from."""
        try:
            git_repo = git.Repo(".", search_parent_directories=True)
        except git.InvalidGitRepositoryError:
            return {"git-branch": "unknown", "git-commit": "unknown"}
        metadata = {}
        try:
            metadata["git-branch"] = str(git_repo.active_branch)
        except (TypeError, ValueError):
            metadata["git-branch"] = "detached"
        try:
            metadata["git-commit"] = str(git_repo.head.commit.hexsha)
        except ValueError:
            metadata["git-commit"] = "unknown"
        return metadata

    def _training_metadata(self) -> dict:
        return {
            "training_start_time": datetime.now(timezone.utc).isoformat(),
            "task": self._exp_cfg["training"]["task"],
            "num_envs": self._exp_cfg["training"]["num_envs"],
            "device": self._exp_cfg["training"]["device"],
            **self._git_metadata(),
        }

    def _save_training_metadata(self) -> None:
        """Save training metadata including git commit hash."""
        save_path = self._runner_log_dir / "metadata.json"  # type: ignore
        save_json_data(save_path, self._training_metadata())

    def _load_env_agent_cfg(self) -> None:
        ensure_tasks_registered()
        self._env_cfg = parse_env_cfg(
            self._exp_cfg["training"]["task"],
            device=self._exp_cfg["training"]["device"],
            num_envs=self._exp_cfg["training"]["num_envs"],
            use_fabric=not self._exp_cfg["training"]["disable_fabric"],
        )

        self._task = self._exp_cfg["training"]["task"]

        self._env_cfg = modify_env_from_config(exp_cfg=self._exp_cfg, env_cfg=self._env_cfg, eval_mode=False)
        size_physx_buffers(self._env_cfg)

        config_overrides = self._exp_cfg["environment"].get("env_cfg_overrides")
        if config_overrides:
            apply_overrides(self._env_cfg, dict(config_overrides))
        # Apply sweep overrides last so they win over modify_env_from_config defaults.
        if self._env_cfg_overrides:
            apply_overrides(self._env_cfg, self._env_cfg_overrides)

        self._agent_cfg = load_cfg_from_registry(self._exp_cfg["training"]["task"], "rsl_rl_cfg_entry_point")

        # Select the logger backend from the ``FAUNA_LOGGER`` environment variable, overriding
        # the runner-cfg class default. Where metrics go is a property of the *environment* a run
        # executes in, not of the committed experiment config — so it's env-driven.
        # Unset (or empty, as envsubst leaves it) means TensorBoard event files in the run
        # directory, so nothing leaves the machine unless ``FAUNA_LOGGER=wandb`` (or neptune)
        # asks for it.
        experiment_cfg = self._exp_cfg["experiment"]
        logger = os.getenv("FAUNA_LOGGER") or "tensorboard"
        VALID_LOGGERS = {"tensorboard", "wandb", "neptune"}
        normalized = logger.lower()
        if normalized not in VALID_LOGGERS:
            raise ValueError(f"FAUNA_LOGGER={logger!r} is invalid; must be one of {sorted(VALID_LOGGERS)}.")
        logger = normalized
        if hasattr(self._agent_cfg, "logger"):
            self._agent_cfg.logger = logger
        else:
            omni.log.warn(
                f"FAUNA_LOGGER resolved to {logger!r}, but task "
                f"{self._exp_cfg['training']['task']!r} runner cfg has no 'logger' field; ignoring."
            )
        # Always surface which backend the process will write to. W&B runs vs on-disk TB event
        # files land in different places — a single info line at launch removes the guesswork.
        # Read the field directly: every runner cfg declares ``logger`` (base.py sets the
        # default), so a missing attribute is a real contract break and should fail loudly here
        # rather than be masked by a silent fallback.
        resolved_logger = self._agent_cfg.logger
        # Fail loudly at launch when W&B is the destination but nothing can authenticate it,
        # rather than crashing deep inside ``wandb.init`` or silently producing a run with no
        # metrics.
        if resolved_logger == "wandb" and not self._wandb_can_authenticate():
            raise ValueError(
                "FAUNA_LOGGER=wandb selects Weights & Biases, but no W&B credentials were "
                "found (no WANDB_API_KEY, no ~/.netrc entry, and WANDB_MODE is not offline/"
                "disabled).\n"
                "Set WANDB_API_KEY=<your-key> (or run `wandb login`, which writes ~/.netrc), and "
                "WANDB_BASE_URL if your W&B server is not api.wandb.ai.\n"
                "To log to local TensorBoard files instead, unset FAUNA_LOGGER."
            )
        self._resolved_logger = resolved_logger
        omni.log.info(f"Training logger backend: {resolved_logger}")

        # W&B project name (only meaningful when the logger resolves to wandb).
        # Precedence: explicit experiment.wandb_project > experiment.group > runner-cfg
        # default. Defaulting to ``group`` mirrors the TensorBoard layout, where
        # ``group`` is the experiment-family bucket (log_path/group/<ts>_<run_name>),
        # so W&B runs land in a project named for the same family the run dir already
        # uses. Gated on ``logger == "wandb"`` so tensorboard runs never surface a
        # wandb-project warning the user didn't ask for.
        if resolved_logger == "wandb":
            explicit_wandb_project = experiment_cfg.get("wandb_project")
            wandb_project = (
                explicit_wandb_project if explicit_wandb_project is not None else experiment_cfg.get("group")
            )
            if wandb_project is not None:
                if hasattr(self._agent_cfg, "wandb_project"):
                    self._agent_cfg.wandb_project = wandb_project
                elif explicit_wandb_project is not None:
                    # An explicit user config being silently dropped is worse than a hard
                    # fail — ``omni.log.warn`` is easy to miss in Kit's log stream and the
                    # run lands in the writer's default project.
                    raise ValueError(
                        f"experiment.wandb_project={wandb_project!r} set, but task "
                        f"{self._exp_cfg['training']['task']!r} runner cfg has no 'wandb_project' field. "
                        "Either remove the key or add a ``wandb_project`` field to the runner cfg."
                    )
                else:
                    # Implicit group fallback: warn rather than raise. The user didn't
                    # ask for a specific project, so silently accepting the writer's
                    # default is defensible; a warn keeps the choice visible.
                    omni.log.warn(
                        f"experiment.group fallback={wandb_project!r} set, but task "
                        f"{self._exp_cfg['training']['task']!r} runner cfg has no 'wandb_project' field; ignoring."
                    )

    @staticmethod
    def _wandb_can_authenticate() -> bool:
        """True when W&B has *some* way to run without prompting for a login.

        ``wandb.init`` succeeds if any of these holds, so the launch guard must accept all of
        them rather than requiring WANDB_API_KEY specifically:

        * ``WANDB_API_KEY`` is set (the CI / cluster path), or
        * ``WANDB_MODE`` is ``offline`` or ``disabled`` — no server auth needed at all, or
        * a machine entry exists in ``~/.netrc`` for the W&B host (what ``wandb login`` writes;
          ``WANDB_BASE_URL`` selects the host, default api.wandb.ai).
        """
        import netrc
        from urllib.parse import urlparse

        if os.environ.get("WANDB_API_KEY"):
            return True
        if os.environ.get("WANDB_MODE", "").lower() in ("offline", "disabled"):
            return True
        base_url = os.environ.get("WANDB_BASE_URL", "https://api.wandb.ai")
        host = urlparse(base_url).hostname or base_url
        try:
            return netrc.netrc().authenticators(host) is not None
        except (OSError, netrc.NetrcParseError):
            # No ~/.netrc, unreadable, or malformed — treat as "no netrc credential".
            return False

    def _get_run_log_dir(self) -> None:
        super()._get_run_log_dir()

        self._log_root_path = Path(self._exp_cfg["experiment"]["log_path"]) / self._exp_cfg["experiment"]["group"]
        omni.log.info(f"Logging experiment in directory: {self._log_root_path}")

        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self._run_timestamp = timestamp
        run_name = self._exp_cfg["training"]["run_name"]
        self._runner_log_dir = self._log_root_path / f"{timestamp}_{run_name}"

        # Pin the wandb run ID to the same ``<timestamp>_<run_name>`` slug used for the local
        # run dir, so the wandb URL is human-readable
        # (``.../runs/2026-06-08_16-07-01_my-run``) and directly cross-referenceable with the
        # run's on-disk artifacts. rsl_rl's ``WandbSummaryWriter`` calls ``wandb.init`` deep
        # inside ``runner.learn()`` (the runner defers writer construction until then — see
        # ``fauna_on_policy_runner.py:learn``); ``wandb.init`` picks up ``WANDB_RUN_ID`` from
        # the environment, so setting it here is the least-invasive way to override wandb's
        # default 8-char random ID without patching rsl_rl. Skip if the caller has already
        # set ``WANDB_RUN_ID`` (they may be resuming a specific wandb run) or if the logger
        # doesn't resolve to wandb.
        if self._resolved_logger == "wandb" and not os.environ.get("WANDB_RUN_ID"):
            os.environ["WANDB_RUN_ID"] = f"{timestamp}_{_sanitize_run_name(run_name)}"

    def _create_env_and_runner(self) -> None:
        self._align_video_to_checkpoints()
        super()._create_env_and_runner()

    def _env_steps_per_iteration(self) -> int | None:
        steps = getattr(self._agent_cfg, "num_steps_per_env", None)
        return steps if isinstance(steps, int) and steps > 0 else None

    def _align_video_to_checkpoints(self) -> None:
        """Make ``inference_video.interval`` 0 record one clip per checkpoint: the runner takes
        ``num_steps_per_env`` env steps per iteration and saves every ``save_interval`` iterations.

        Exact for a fresh run. A resumed run counts env steps from its own start, resume warm-up
        steps included.
        """
        video_cfg = self._exp_cfg["inference_video"]
        if not video_cfg["enabled"] or video_cfg["interval"] != 0:
            return
        steps = self._env_steps_per_iteration()
        save_interval = getattr(self._agent_cfg, "save_interval", None)
        if steps is None or not (isinstance(save_interval, int) and save_interval > 0):
            omni.log.warn(
                "The runner cfg has no positive num_steps_per_env and save_interval to align checkpoint "
                "videos to; recording a single clip from step 0. Set inference_video.interval for a cadence."
            )
            return
        video_cfg["interval"] = save_interval * steps
        omni.log.info(f"Checkpoint video: a {video_cfg['length']}-frame clip every {video_cfg['interval']} env steps.")

    def _clip_recorder(self, **kwargs) -> ClipRecorder:
        # A clip starting in iteration i is video_<i>.mp4, after the checkpoint model_<i>.pt.
        steps = self._env_steps_per_iteration()
        if steps is not None:
            kwargs["clip_name"] = lambda step: f"video_{step // steps}"
        kwargs["on_clip"] = self._on_clip
        return super()._clip_recorder(**kwargs)

    def _on_clip(self, path: Path) -> None:
        """Log a written clip to the runner's writer, if it takes videos (W&B does)."""
        save_video = getattr(getattr(self._runner, "writer", None), "save_video", None)
        iteration = getattr(self._runner, "current_learning_iteration", None)
        if save_video is None or iteration is None:
            return
        # Logged at the iteration being collected, not the one the clip is named for: a clip ends
        # iterations after it starts, and W&B drops a step below the last one logged.
        try:
            save_video(path, iteration)
        except Exception as err:  # noqa: BLE001
            omni.log.warn(f"Logging training clip {path} failed: {err}")

    def _resume_checkpoint_source(self) -> str:
        """Configured resume checkpoint, before it is fetched."""
        params = self._exp_cfg["training"]["resume_train_params"]
        resume = params.get("resume_path", None)
        if resume is None:
            resume = get_checkpoint_path(
                self._log_root_path.resolve(),
                params["run_name"],
                params["checkpoint"],
            )
        return str(resume)

    def _fetch_resume_checkpoint(self, resume_path: str) -> str:
        """Local path of the checkpoint to resume from."""
        return resume_path

    def _resume_load_kwargs(self) -> dict:
        """Extra keyword arguments for ``runner.load`` on resume."""
        return {}

    def _resume_training_from_checkpoint(self) -> None:
        params = self._exp_cfg["training"]["resume_train_params"]
        self._resume_path = Path(self._fetch_resume_checkpoint(self._resume_checkpoint_source()))

        omni.log.info("Loading model checkpoint from: %s", str(self._resume_path))
        load_curriculum = bool(params.get("resume_curriculum", True))
        self._runner.load(str(self._resume_path), load_curriculum=load_curriculum, **self._resume_load_kwargs())

    def launch_training_session(self) -> None:
        omni.log.info("Starting training run.")
        self._runner.learn(num_learning_iterations=self._exp_cfg["training"]["num_iterations"])

    def terminate(self) -> None:
        self._env.close()
        # After env.close(), which writes the last clip. SimulationApp.close() exits through os._exit, so
        # wandb's own atexit finish never runs and the last logged step would be lost.
        stop = getattr(getattr(self._runner, "writer", None), "stop", None)
        if stop is None:
            return
        try:
            stop()
        except Exception as err:  # noqa: BLE001
            omni.log.warn(f"Stopping the training log writer failed: {err}")

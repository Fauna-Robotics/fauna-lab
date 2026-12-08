# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import MISSING
from typing import Literal

from isaaclab.utils import configclass  # type: ignore

from fauna_lab.rl.fauna_on_policy_runner import FaunaOnPolicyRunner
from fauna_lab.rl.him.him_vecenv_wrapper import HIMRslRlVecEnvWrapper

# The logger of a runner cfg built outside the training launcher. Runner cfg hierarchies reference
# this constant rather than a literal so that they cannot drift. The training launcher
# (launchers/train.py) always sets the logger from FAUNA_LOGGER, and to TensorBoard when it is unset.
DEFAULT_LOGGER = "wandb"


@configclass
class LegacyRslRlPpoAlgorithmCfg:
    """Configuration for the PPO algorithm."""

    class_name: str = "PPO"

    num_learning_epochs: int = MISSING

    num_mini_batches: int = MISSING

    learning_rate: float = MISSING

    schedule: str = MISSING
    """The learning-rate schedule."""

    gamma: float = MISSING
    """The discount factor."""

    lam: float = MISSING
    """The lambda parameter for Generalized Advantage Estimation (GAE)."""

    entropy_coef: float = MISSING

    desired_kl: float = MISSING

    max_grad_norm: float = MISSING

    value_loss_coef: float = MISSING

    use_clipped_value_loss: bool = MISSING

    clip_param: float = MISSING


@configclass
class BaseRunnerCfg:
    """Shared runner configuration fields used by all runner types."""

    runner_class: type = FaunaOnPolicyRunner

    vec_env_wrapper: type = HIMRslRlVecEnvWrapper

    seed: int = 42

    device: str = "cuda:0"

    num_steps_per_env: int = MISSING

    max_iterations: int = MISSING

    save_interval: int = MISSING

    logger: Literal["tensorboard", "neptune", "wandb"] = DEFAULT_LOGGER
    """Set per run by the training launcher from FAUNA_LOGGER (TensorBoard when it is unset)."""

    load_run: str = ".*"
    """The run directory to load. Default is ".*" (all).

    If regex expression, the latest (alphabetical order) matching run will be loaded.
    """

    load_checkpoint: str = "model_.*.pt"
    """The checkpoint file to load. Default is ``"model_.*.pt"`` (all).

    If regex expression, the latest (alphabetical order) matching file will be loaded.
    """


@configclass
class LegacyRslRlOnPolicyRunnerCfg(BaseRunnerCfg):
    """Configuration of the runner for on-policy algorithms."""

    empirical_normalization: bool = MISSING

    policy: object = MISSING

    algorithm: object = MISSING

    clip_actions: float | None = None
    """The clipping value for actions. If ``None``, then no clipping is done.

    .. note::
        This clipping is performed inside the :class:`RslRlVecEnvWrapper` wrapper.
    """

    experiment_name: str = MISSING

    run_name: str = ""
    """The run name. Default is empty string.

    The name of the run directory is typically the time-stamp at execution. If the run name is not empty,
    then it is appended to the run directory's name, i.e. the logging directory's name will become
    ``{time-stamp}_{run_name}``.
    """

    neptune_project: str = "isaaclab"

    wandb_project: str = "isaaclab"

    resume: bool = False


@configclass
class FaunaRslRlPpoAlgorithmCfg(LegacyRslRlPpoAlgorithmCfg):
    symmetry: bool = False
    """Whether or not to use symmetry regularization."""

    symmetry_beta: float = 0.5
    """Scaling factor for symmetry objectives."""

    symmetry_beta_schedule: list | None = None
    """Optional ``[iteration_threshold, beta]`` breakpoints for :attr:`symmetry_beta`.

    The effective beta is the last breakpoint whose absolute-iteration threshold ``<=``
    the current iteration; ``None`` keeps ``symmetry_beta`` fixed. Applied by the runner,
    not the PPO ctor."""

    optimizer: str = "adam"
    """PPO optimizer: ``"adam"`` (default) or ``"adamw"`` (decoupled weight decay)."""

    weight_decay: float = 0.0
    """Weight decay for the PPO optimizer (use with ``optimizer="adamw"``). ``0.0`` = off."""

    lr_decay: str | None = None
    """A decay in the runner's ``LR_DECAYS`` (``"linear"``, ...): with the ``"fixed"`` schedule, take the learning rate
    from ``learning_rate`` to ``lr_decay_final`` over ``lr_decay_iterations`` (> 0) from ``lr_decay_start_iteration``,
    then hold it."""

    lr_decay_iterations: int = 0

    lr_decay_final: float = 0.0

    lr_decay_start_iteration: int | None = None
    """Absolute iteration the decay starts at (``learning_rate`` before it). ``None`` = the run's first iteration,
    i.e. the resumed one."""


@configclass
class ActionStdCurriculumCfg:
    """Linear anneal of a *ceiling* on the policy's action-noise std, applied by
    :meth:`FaunaOnPolicyRunner.learn` as a clamp after each update."""

    start_iteration: int = MISSING
    """Absolute iteration the anneal starts at, so a resumed run continues it."""

    num_iterations: int = MISSING
    """Iterations to reach ``end_std``, held after. ``0`` clamps at once."""

    start_std: float = MISSING

    end_std: float = MISSING

    entropy_coef: float | None = 0.0
    """Forced on while active: the entropy bonus is the only term pushing the std back up,
    so the task's value would fight the falling ceiling. ``None`` keeps it."""

    cap_before_start: bool = False
    """Hold the ceiling at ``start_std`` before ``start_iteration`` instead of leaving the std
    unbounded. ``entropy_coef`` still applies only once the anneal starts."""


@configclass
class FaunaOnPolicyRunnerCfg(LegacyRslRlOnPolicyRunnerCfg):
    algorithm: FaunaRslRlPpoAlgorithmCfg = MISSING  # type: ignore

    resume_warmup_steps: int = 200
    """Number of policy-inference steps to run (without logging or learning) at
    the start of a resumed training run.  During warm-up, episode_length_buf is
    already randomized so envs with near-max values terminate naturally, filling
    delay buffers and staggering the population before real training begins.
    Set to 0 to disable.  Only takes effect on resume (``current_learning_iteration > 0``)."""

    adaptive_norm_min_rate: float | None = None
    """When set (e.g. 1e-4), uses AdaptiveEmpiricalNormalization that transitions
    from Welford warm-up to fixed-rate EMA, allowing stats to track non-stationary
    observation distributions (terrain curriculum, stage transitions).  ``None``
    preserves the original freeze-after-1e8 behaviour."""

    freeze_unlearned_obs_norm: bool = True
    """On load, keep a plain empirical normalizer whose checkpoint never learned (count 0) frozen at
    mean 0 / std 1, the input its policy trained on. False lets it start learning instead; for a frozen
    pre-trained policy (PreTrainedPolicyTermCfg.runner_cfg, also on the export path), False makes a count-0
    normalizer an error."""

    action_std_curriculum: ActionStdCurriculumCfg | None = None
    """Tightens exploration on a fine-tune. A ceiling, not an assignment, so a policy already
    below it keeps learning lower. Unusable with ``fixed_noise_std`` (see the runner)."""

    def __post_init__(self):
        self.policy = None
        self.init_at_random_ep_len = True

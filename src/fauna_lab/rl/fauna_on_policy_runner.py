#  Copyright 2021 ETH Zurich, NVIDIA CORPORATION
#  SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import inspect
import logging
import os
import statistics
import time
from collections import deque
from copy import deepcopy

import torch
from rsl_rl.env import VecEnv

from fauna_lab.envs.curriculum_state import apply_curriculum_state, capture_curriculum_state
from fauna_lab.envs.mdp.symmetry import SymmetryManager
from fauna_lab.rl.fim.fim_actor_critic import FIMActorCritic
from fauna_lab.rl.fim.fim_ppo import FIMPPO
from fauna_lab.rl.him.him_actor_critic import HIMActorCritic
from fauna_lab.rl.him.him_ppo import HIMPPO
from fauna_lab.rl.lr_sync import follow_learning_rate
from fauna_lab.rl.normalization import FREEZE_UNLEARNED_WARNING, freeze_unlearned_pair, make_obs_normalizer
from fauna_lab.rl.optimizers import reassert_config_hparams
from fauna_lab.rl.resource_monitor import get_system_resources, log_system_resources, reset_peak_memory_stats
from fauna_lab.rl.schedules import linear_ramp
from fauna_lab.rl.utils import create_writer, format_duration

logger = logging.getLogger(__name__)

# Algorithm and actor-critic classes by the ``class_name`` a runner config names. Code that adds
# algorithms registers them here. An algorithm class may declare:
#   ``observe_step_infos(infos)``: called after each rollout ``act`` with the infos returned
#       alongside the observations it acted on.
#   ``checkpoint_state()`` / ``load_checkpoint_state(loaded_dict)``: a dict of extra checkpoint
#       entries, and their restore when the optimizer state is loaded.
#   ``resolve_reward_components``: a staticmethod ``(term_names, groups, task_components, device)``
#       partitioning the reward terms; the runner then gives the critic one value head per component
#       and the env publishes per-term rewards.
#   ``init_storage(..., image_shape=...)`` and ``act(obs, critic_obs, images)``: to train an
#       actor-critic whose cfg sets ``image_group``, the observation group of the frames it reads.
#   ``learning_iteration``: set to the absolute learning iteration before each update.
PPOS = {
    "HIMPPO": HIMPPO,
    "FIMPPO": FIMPPO,
}
ACTOR_CRITICS = {
    "HIMActorCritic": HIMActorCritic,
    "FIMActorCritic": FIMActorCritic,
}

# Builds a replacement training loop as ``factory(runner) -> engine | None``; code that provides one
# registers it here. An engine runs the rollout (``collect``), ``compute_returns`` and ``update`` in
# place of the eager loop, and wraps checkpointing (``checkpoint_view``, ``on_checkpoint_loaded``).
# ``collect`` hands the algorithm no frames, so the runner refuses an engine for an image actor.
ROLLOUT_ENGINE_FACTORY = None

# Builds per-run training hooks as ``factory(runner) -> hook | None``; code that provides one registers
# it here. ``learn`` calls ``hook.on_learn_start(runner)`` once and ``hook.on_iteration_start(it)``
# before each iteration; after every rollout step past the first iteration it calls
# ``hook.on_step(runner, it, step, dones)``. Each checkpoint saves ``hook.checkpoint_metadata()``, each
# periodic one is followed by ``hook.on_save(runner, it)``, and ``load`` calls
# ``hook.on_load(runner, infos)`` with the checkpoint's metadata.
TRAINING_HOOK_FACTORY = None

# The symmetry manager built when the algorithm config sets ``symmetry``, as ``cls(env, actor_critic)``;
# code that registers flips for further observation terms installs a ``SymmetryManager`` subclass here.
SYMMETRY_MANAGER_CLASS = SymmetryManager

# Called as ``hook(runner, loaded_dict, path)`` by ``load`` right after it reads a checkpoint, before any of it
# is restored; a hook may edit ``loaded_dict`` in place. Code that adapts checkpoints to a changed model
# registers one here.
CHECKPOINT_LOAD_HOOKS: list = []

# The decays ``algorithm.lr_decay`` names, as ``decay(iteration, start_iteration, num_iterations, start_value,
# end_value)``; code that provides another schedule registers it here.
LR_DECAYS = {"linear": linear_ramp}


def _training_hook(runner):
    return TRAINING_HOOK_FACTORY(runner) if TRAINING_HOOK_FACTORY is not None else None


def _lr_decay_schedule(alg_cfg: dict):
    """Pop ``algorithm.lr_decay*`` off ``alg_cfg``: ``(decay, start iteration, iterations, final)``, or ``None``."""
    kind = alg_cfg.pop("lr_decay", None)
    iterations = alg_cfg.pop("lr_decay_iterations", 0)
    final = alg_cfg.pop("lr_decay_final", 0.0)
    start = alg_cfg.pop("lr_decay_start_iteration", None)
    if kind is None:
        if (iterations, final, start) != (0, 0.0, None):
            raise ValueError(
                "algorithm.lr_decay_iterations, lr_decay_final and lr_decay_start_iteration need algorithm.lr_decay, "
                f"got {iterations}, {final} and {start}"
            )
        return None
    if kind not in LR_DECAYS:
        raise ValueError(f"algorithm.lr_decay={kind!r}: expected one of {sorted(LR_DECAYS)} or None")
    if alg_cfg.get("schedule") != "fixed":
        raise ValueError(f"algorithm.lr_decay needs schedule 'fixed', got {alg_cfg.get('schedule')!r}")
    if iterations <= 0 or final < 0.0:
        raise ValueError(
            f"algorithm.lr_decay needs lr_decay_iterations > 0 and lr_decay_final >= 0, got {iterations} and {final}"
        )
    return LR_DECAYS[kind], start, int(iterations), float(final)


def _pad_optimizer_param_groups(saved_sd: dict, optimizer: torch.optim.Optimizer) -> dict:
    """Pad a saved optimizer state_dict so its per-group param counts match the current optimizer.

    When the model architecture grows (e.g. a newly added encoder's params), the current
    optimizer has more params per group than the saved checkpoint. This function appends
    placeholder param IDs to each saved group so that ``Optimizer.load_state_dict`` passes
    its per-group size check.

    New params start with *fresh* Adam state (step=0, zero momentum) because they have
    no entry in the saved ``state`` dict — Adam lazily initialises on the first ``.step()``
    call. This means the new params effectively fine-tune from their initial weights for
    a few iterations while the rest of the optimizer retains its full training history.

    Returns the original state_dict unmodified when sizes already match.
    """
    if len(saved_sd["param_groups"]) != len(optimizer.param_groups):
        logger.warning(
            "Optimizer param_groups count mismatch (saved=%d, current=%d); "
            "skipping state_dict migration. load_state_dict will likely fail downstream.",
            len(saved_sd["param_groups"]),
            len(optimizer.param_groups),
        )
        return saved_sd  # different group count; can't safely migrate

    needs_pad = any(
        len(cur_g["params"]) > len(saved_g["params"])
        for cur_g, saved_g in zip(optimizer.param_groups, saved_sd["param_groups"], strict=True)
    )
    if not needs_pad:
        return saved_sd

    padded = deepcopy(saved_sd)
    existing_ids = {pid for g in padded["param_groups"] for pid in g["params"]}
    next_id = (max(existing_ids) + 1) if existing_ids else 0
    for cur_g, saved_g in zip(optimizer.param_groups, padded["param_groups"], strict=True):
        for _ in range(len(cur_g["params"]) - len(saved_g["params"])):
            saved_g["params"].append(next_id)
            next_id += 1
    return padded


class FaunaOnPolicyRunner:
    """On-policy runner for training and evaluation of policies."""

    # Non-tensor types :meth:`load` may unpickle from a checkpoint (see torch.serialization.add_safe_globals).
    CHECKPOINT_SAFE_GLOBALS: tuple = ()

    def __init__(self, env: VecEnv, train_cfg, log_dir=None, device="cpu"):
        self.cfg = train_cfg
        self.alg_cfg = train_cfg.algorithm.to_dict()
        self.device = device
        self.env = env

        group_obs_term_dims = self.env.unwrapped.observation_manager.group_obs_term_dim
        group_obs_term_names = self.env.unwrapped.observation_manager.active_terms

        num_policy_obs = sum([dim[0] for dim in group_obs_term_dims["policy"]]) * self.env.n_history
        num_critic_obs = sum([dim[0] for dim in group_obs_term_dims["critic"]])

        actor_critic_class = ACTOR_CRITICS[self.cfg.actor_critic.class_name]
        if hasattr(self.cfg, "high_level_action_dim"):
            self.env.num_actions = self.cfg.high_level_action_dim

        # GCR needs the critic widened to one head per reward component, so the component
        # partition has to be resolved *before* the actor-critic is built. ``class_name``
        # is only peeked at here; it is popped below where the algorithm is instantiated.
        alg_class = PPOS[self.alg_cfg["class_name"]]
        self.reward_components = None
        if hasattr(alg_class, "resolve_reward_components"):
            self.reward_components = self._resolve_reward_components(alg_class.resolve_reward_components)
            self.cfg.actor_critic.num_value_heads = self.reward_components.num_components
            # The wrapper only publishes the per-term reward breakdown on request.
            self.env.publish_reward_terms = True

        actor_critic = actor_critic_class(
            self.cfg.actor_critic,
            group_obs_term_dims,
            group_obs_term_names,
            self.env.n_history,
            self.env.num_actions,
            num_envs=self.env.num_envs,
            device=self.env.device,
        ).to(self.env.device)

        self.alg_cfg.pop("class_name")
        symmetry_manager = SYMMETRY_MANAGER_CLASS(env, actor_critic) if self.alg_cfg.pop("symmetry") else None
        # Pop the symmetry_beta curriculum (see FaunaRslRlPpoAlgorithmCfg.symmetry_beta_schedule)
        # before the ctor splat: it is a runner-applied schedule, not a PPO ctor arg.
        symmetry_beta_schedule = self.alg_cfg.pop("symmetry_beta_schedule", None)
        # The runner-applied learning-rate decay (see FaunaRslRlPpoAlgorithmCfg.lr_decay).
        self._config_learning_rate = self.alg_cfg["learning_rate"]
        self._lr_decay = _lr_decay_schedule(self.alg_cfg)
        gcr_kwargs = {"reward_components": self.reward_components} if self.reward_components is not None else {}
        self.alg = alg_class(
            actor_critic,
            device=self.device,
            symmetry_manager=symmetry_manager,
            **gcr_kwargs,
            **self.alg_cfg,
        )
        # Iteration-keyed symmetry_beta curriculum. Kept on the runner (not the PPO ctor)
        # so non-HIM algorithms are unaffected; ascending ``[iter, beta]`` breakpoints
        # applied against the absolute learning iteration in ``learn`` via
        # ``_apply_symmetry_beta_schedule``. ``_symmetry_beta_base`` is the value used
        # before the first breakpoint (the runner-cfg ``symmetry_beta``).
        self._symmetry_beta_schedule = None
        if symmetry_beta_schedule and hasattr(self.alg, "symmetry_beta"):
            self._symmetry_beta_base = self.alg.symmetry_beta
            self._symmetry_beta_schedule = sorted(
                (int(threshold), float(beta)) for threshold, beta in symmetry_beta_schedule
            )
        # The observation group of an image actor's frames: handed to the algorithm every step, and its
        # shape to the storage.
        self.image_group = getattr(self.cfg.actor_critic, "image_group", None)
        storage_kwargs = {}
        if self.image_group is not None:
            storage_kwargs["image_shape"] = tuple(
                self.env.unwrapped.observation_manager.group_obs_dim[self.image_group]
            )
        self.num_steps_per_env = self.cfg.num_steps_per_env
        self.save_interval = self.cfg.save_interval
        self.empirical_normalization = self.cfg.empirical_normalization
        if self.empirical_normalization:
            adaptive_min_rate = getattr(self.cfg, "adaptive_norm_min_rate", None)
            skip_policy_inds = getattr(actor_critic, "low_level_policy_inds", None)
            skip_critic_inds = getattr(actor_critic, "low_level_critic_inds", None)
            self.obs_normalizer = make_obs_normalizer(num_policy_obs, skip_policy_inds, adaptive_min_rate, self.device)
            self.critic_obs_normalizer = make_obs_normalizer(
                num_critic_obs, skip_critic_inds, adaptive_min_rate, self.device
            )
        else:
            self.obs_normalizer = torch.nn.Identity()
            self.critic_obs_normalizer = torch.nn.Identity()

        params = inspect.signature(self.alg.init_storage).parameters
        missing = sorted(set(storage_kwargs) - set(params))
        if missing and not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            raise TypeError(
                f"{type(actor_critic).__name__} reads frames from observation group {self.image_group!r}, but "
                f"{type(self.alg).__name__}.init_storage takes no {', '.join(missing)}."
            )
        self.alg.init_storage(
            self.env.num_envs,
            self.num_steps_per_env,
            (num_policy_obs,),
            (num_critic_obs,),
            (self.env.num_actions,),
            **storage_kwargs,
        )

        self.log_dir = log_dir
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0

        # Per-env rolling reward/length accumulators.  These describe state of
        # the *current* in-progress episode and are NOT persisted across resume:
        # the env's physics state is reset on reload, so a restored mid-episode
        # accumulator would be mixed with reward from a different physical
        # trajectory and contaminate logged metrics on first termination.
        self.cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        self.cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        # 100-episode rolling buffers for Train/mean_reward logging.  Persisted
        # across checkpoint resume so the mean doesn't dip while a fresh buffer
        # refills.  These represent COMPLETED episodes only, so they remain
        # valid after the env is reconstructed.
        self.rewbuffer: deque = deque(maxlen=100)
        self.lenbuffer: deque = deque(maxlen=100)

        # None keeps the eager loop.
        self.rollout_engine = ROLLOUT_ENGINE_FACTORY(self) if ROLLOUT_ENGINE_FACTORY is not None else None
        if self.rollout_engine is not None and self.image_group is not None:
            raise TypeError(
                f"{type(actor_critic).__name__} reads frames from observation group {self.image_group!r}, but the "
                f"rollout engine {type(self.rollout_engine).__name__} hands the algorithm none."
            )

    def _resolve_reward_components(self, resolve_reward_components):
        """Resolve the GCR reward-component partition against this env's active terms.

        The partition itself lives on the *env* cfg, as ``gcr_reward_groups``.
        """
        env_cfg = self.env.unwrapped.cfg
        groups_cfg = getattr(env_cfg, "gcr_reward_groups", None)
        term_names = list(self.env.unwrapped.reward_manager.active_terms)
        if not hasattr(self.env, "reward_terms"):
            raise TypeError(
                f"GCR requires a vec-env wrapper that can publish per-term rewards, but "
                f"{type(self.env).__name__} has no reward_terms(). See "
                "HIMRslRlVecEnvWrapper.reward_terms."
            )
        if groups_cfg is None:
            raise ValueError(
                f"GCR is enabled but {type(env_cfg).__name__} defines no gcr_reward_groups, so there "
                "is no task/regularizer split to project with. Set gcr_reward_groups on the env cfg "
                f"covering all {len(term_names)} active reward terms."
            )
        components = resolve_reward_components(
            term_names,
            dict(groups_cfg.groups),
            list(groups_cfg.task_components),
            device=self.device,
        )
        tasks = [n for n, t in zip(components.names, components.is_task, strict=True) if t]
        regularizers = [n for n, t in zip(components.names, components.is_task, strict=True) if not t]
        print(
            f"[INFO] GCR: {components.num_components} reward components over {len(term_names)} terms.\n"
            f"       tasks:         {', '.join(tasks)}\n"
            f"       regularizers:  {', '.join(regularizers)}",
            flush=True,
        )
        return components

    def learn(self, num_learning_iterations: int):
        if self.log_dir is not None and self.writer is None:
            self.logger_type = self.cfg.logger.lower()
            self.writer = create_writer(
                self.logger_type,
                self.log_dir,
                self.cfg,
                env_cfg=self.env.cfg,
                alg_cfg=self.alg_cfg,
                actor_critic_cfg=self.cfg.actor_critic,
            )

        # Randomize episode_length_buf on (re)start to stagger terminations.
        # On resume, this ensures that envs with near-max values terminate
        # during the warm-up phase (where results are discarded), so the
        # population is naturally staggered before real training begins.
        if self.cfg.init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )
        obs, infos = self.env.get_observations()
        critic_obs = infos["observations"].get("critic", obs)
        obs, critic_obs = obs.to(self.device), critic_obs.to(self.device)
        images = self._images(infos)

        # Warm up on resume.  A fresh env has zero-filled delay buffers,
        # observation history, and last_actions.  The pre-warm-up episode_length_buf
        # randomization (above) staggers terminations so that envs with near-max
        # values terminate and reset during warm-up.  By the end, most envs have
        # naturally staggered episode progress and filled delay buffers — no
        # post-warm-up re-randomization is needed.
        warmup_steps = getattr(self.cfg, "resume_warmup_steps", 0)
        if self.current_learning_iteration > 0 and warmup_steps > 0:
            # Freeze curriculum during warm-up to prevent terrain demotions
            # from garbage episodes (delay buffers still zero-filled).
            base_env = getattr(self.env, "unwrapped", self.env)
            curriculum_mgr = getattr(base_env, "curriculum_manager", None)
            _real_curriculum_compute = None
            if curriculum_mgr is not None:
                _real_curriculum_compute = curriculum_mgr.compute
                curriculum_mgr.compute = lambda env_ids=None: {}
            self.eval_mode()
            with torch.inference_mode():
                for _ in range(warmup_steps):
                    actions = self.alg.actor_critic.act_inference(obs, *images)
                    obs, _, dones, infos = self.env.step(actions)
                    obs = self.obs_normalizer(obs)
                    images = self._images(infos)
                    if "critic" in infos["observations"]:
                        critic_obs = self.critic_obs_normalizer(infos["observations"]["critic"])
                    else:
                        critic_obs = obs
                    obs, critic_obs = obs.to(self.device), critic_obs.to(self.device)
            # observation_history was overwritten by torch.roll inside
            # inference_mode, making it an inference tensor.  Clone it so
            # subsequent in-place updates outside inference_mode are allowed.
            if hasattr(base_env, "observation_history"):
                base_env.observation_history = base_env.observation_history.clone()
            if _real_curriculum_compute is not None:
                curriculum_mgr.compute = _real_curriculum_compute
            # Reset reward accounting so warm-up episodes don't leak into
            # training metrics.  episode_length_buf is NOT reset — envs that
            # survived warm-up retain their natural episode progress.
            self.cur_reward_sum[:] = 0
            self.cur_episode_length[:] = 0
            reward_manager = getattr(base_env, "reward_manager", None)
            if reward_manager is not None:
                reward_manager._episode_sum_buf.zero_()
            obs, infos = self.env.get_observations()
            critic_obs = infos["observations"].get("critic", obs)
            obs, critic_obs = obs.to(self.device), critic_obs.to(self.device)
            images = self._images(infos)

        self.train_mode()  # switch to train mode (for dropout for example)

        # Normalize initial observations so the first act() call sees the same
        # distribution the actor was trained on.  Critical when resuming from a
        # checkpoint that already has converged normalizer statistics.
        obs = self.obs_normalizer(obs)
        critic_obs = self.critic_obs_normalizer(critic_obs)

        reset_peak_memory_stats(self.device)

        ep_infos = []
        # cur_reward_sum, cur_episode_length, rewbuffer, lenbuffer live on self
        # so they can be checkpointed; bind local aliases for hot-loop readability.
        cur_reward_sum = self.cur_reward_sum
        cur_episode_length = self.cur_episode_length
        rewbuffer = self.rewbuffer
        lenbuffer = self.lenbuffer

        hook = _training_hook(self)
        if hook is not None:
            hook.on_learn_start(self)

        start_iter = self.current_learning_iteration
        tot_iter = start_iter + num_learning_iterations

        # Checked here rather than at start_iteration, which can be thousands of iterations in.
        std_curriculum = getattr(self.cfg, "action_std_curriculum", None)
        if std_curriculum is not None:
            if hasattr(self.alg.actor_critic, "fixed_std"):
                raise ValueError(
                    "action_std_curriculum cannot be used with actor_critic.fixed_noise_std: the "
                    "policy samples from a constant std, so clamping the learnable one is a no-op."
                )
            # A negative start_iteration would pass the gate below from iteration 0, forcing
            # entropy_coef for the whole run; a std of 0 makes the policy's log-prob undefined.
            if min(std_curriculum.start_iteration, std_curriculum.num_iterations) < 0:
                raise ValueError(f"action_std_curriculum iterations must be >= 0: {std_curriculum}")
            if min(std_curriculum.start_std, std_curriculum.end_std) <= 0.0:
                raise ValueError(f"action_std_curriculum std bounds must be > 0: {std_curriculum}")
            logger.info(
                "Annealing action-noise std ceiling %.4f -> %.4f over iterations %d -> %d "
                "(entropy_coef %s, cap_before_start %s)",
                std_curriculum.start_std,
                std_curriculum.end_std,
                std_curriculum.start_iteration,
                std_curriculum.start_iteration + std_curriculum.num_iterations,
                std_curriculum.entropy_coef,
                std_curriculum.cap_before_start,
            )

        observe_step_infos = getattr(self.alg, "observe_step_infos", None)
        for it in range(start_iter, tot_iter):
            start = time.time()
            if hook is not None:
                hook.on_iteration_start(it)
            if self.rollout_engine is not None:
                with torch.inference_mode():
                    obs, critic_obs, infos = self.rollout_engine.collect(
                        obs,
                        critic_obs,
                        it=it,
                        start_iter=start_iter,
                        ep_infos=ep_infos,
                        hook=hook,
                    )
                    torch.cuda.synchronize()
                    stop = time.time()
                    collection_time = stop - start
                    start = stop
                    self.rollout_engine.compute_returns()
            else:
                with torch.inference_mode():
                    # sync-free completed-episode capture; flushed once per iteration
                    done_masks_buf: list = []
                    done_rew_buf: list = []
                    done_len_buf: list = []
                    for _ in range(self.num_steps_per_env):
                        actions = self.alg.act(obs, critic_obs, *images)
                        if observe_step_infos is not None:
                            observe_step_infos(infos)

                        obs, rewards, dones, infos = self.env.step(actions)
                        obs = self.obs_normalizer(obs)
                        images = self._images(infos)

                        if "critic" in infos["observations"]:
                            critic_obs = self.critic_obs_normalizer(infos["observations"]["critic"])
                        else:
                            critic_obs = obs

                        obs, critic_obs, rewards, dones = (
                            obs.to(self.device),
                            critic_obs.to(self.device),
                            rewards.to(self.device),
                            dones.to(self.device),
                        )
                        self.alg.process_env_step(rewards, dones, infos)

                        if self.log_dir is not None:
                            if "episode" in infos:
                                ep_infos.append(infos["episode"])
                            elif "log" in infos:
                                ep_infos.append(infos["log"])
                            cur_reward_sum += rewards
                            cur_episode_length += 1
                            # Capture completed-episode stats sync-free (fixed-size GPU
                            # tensors); flushed to the host deques once per iteration after
                            # the rollout, instead of a GPU->CPU sync every step.
                            done_mask = dones > 0
                            done_masks_buf.append(done_mask)
                            done_rew_buf.append(cur_reward_sum.clone())
                            done_len_buf.append(cur_episode_length.clone())

                            if hook is not None and it > start_iter:
                                hook.on_step(self, it, _, dones)

                            # sync-free reset of running accumulators for completed envs.
                            # Masked assignment (not ``*= ~done_mask``) so a completed env's
                            # NaN/inf reward is cleared rather than propagated (0 * NaN = NaN),
                            # which would otherwise poison rewbuffer / Train/mean_reward.
                            cur_reward_sum[done_mask] = 0.0
                            cur_episode_length[done_mask] = 0.0

                    # Flush completed-episode stats to the host deques: one GPU->host
                    # sync per iteration instead of one per rollout step.
                    if self.log_dir is not None and done_masks_buf:
                        masks = torch.stack(done_masks_buf)
                        rewbuffer.extend(torch.stack(done_rew_buf)[masks].cpu().numpy().tolist())
                        lenbuffer.extend(torch.stack(done_len_buf)[masks].cpu().numpy().tolist())

                    # Single drain per iteration so collection_time / Perf/total_fps stay honest:
                    # the rollout runs async, with no per-step syncs.
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    stop = time.time()
                    collection_time = stop - start

                    start = stop
                    self.alg.compute_returns(critic_obs)

            # Resolved before the update so the paired entropy_coef applies to it; clamped
            # after, so the optimizer step cannot undo it.
            std_cap = None
            started = std_curriculum is not None and it >= std_curriculum.start_iteration
            if started or (std_curriculum is not None and std_curriculum.cap_before_start):
                std_cap = linear_ramp(
                    it,
                    std_curriculum.start_iteration,
                    std_curriculum.num_iterations,
                    std_curriculum.start_std,
                    std_curriculum.end_std,
                )
                if started and std_curriculum.entropy_coef is not None:
                    self.alg.entropy_coef = std_curriculum.entropy_coef
            # Advance the symmetry_beta curriculum before the update so this
            # iteration's PPO loss uses the scheduled weight. ``it`` is the absolute
            # learning iteration (continues across resume), so a breakpoint keyed at
            # e.g. 40000 fires immediately on a run resumed at iteration 40000.
            self._apply_symmetry_beta_schedule(it)
            if hasattr(self.alg, "learning_iteration"):
                self.alg.learning_iteration = it
            if self._lr_decay is not None:
                decay, begin, iterations, final = self._lr_decay
                begin = start_iter if begin is None else begin
                follow_learning_rate(self.alg, decay(it, begin, iterations, self._config_learning_rate, final))

            log_dict = self.rollout_engine.update() if self.rollout_engine is not None else self.alg.update()

            if std_cap is not None:
                with torch.no_grad():
                    self.alg.actor_critic.std.clamp_(max=std_cap)
                log_dict["action_std_cap"] = std_cap

            stop = time.time()
            learn_time = stop - start
            self.current_learning_iteration = it + 1
            log_dict["collection_time"] = collection_time
            log_dict["learn_time"] = learn_time
            log_dict["ep_infos"] = ep_infos
            log_dict["it"] = it
            log_dict["start_iter"] = start_iter
            log_dict["lenbuffer"] = lenbuffer
            log_dict["rewbuffer"] = rewbuffer
            log_dict["tot_iter"] = tot_iter
            log_dict["num_learning_iterations"] = num_learning_iterations

            if self.log_dir is not None:
                self.log(log_dict)

            if it % self.save_interval == 0:
                checkpoint_metadata = hook.checkpoint_metadata() if hook is not None else {}
                self.save(os.path.join(self.log_dir, f"model_{it}.pt"), infos=checkpoint_metadata)

            if hook is not None and it % self.save_interval == 0:
                hook.on_save(self, it)

            ep_infos.clear()

        checkpoint_metadata = hook.checkpoint_metadata() if hook is not None else {}
        last_iter = self.current_learning_iteration - 1
        self.save(os.path.join(self.log_dir, f"model_{last_iter}.pt"), infos=checkpoint_metadata)

    def _images(self, infos: dict) -> tuple[torch.Tensor, ...]:
        """The image actor's frames as ``(frames,)``; ``()`` without an image group."""
        if self.image_group is None:
            return ()
        return (infos["observations"][self.image_group].to(self.device),)

    def _apply_symmetry_beta_schedule(self, iteration: int) -> None:
        """Set ``self.alg.symmetry_beta`` from the iteration-keyed curriculum, if any.

        No-op unless a schedule was configured (see
        :attr:`FaunaRslRlPpoAlgorithmCfg.symmetry_beta_schedule`). The effective beta is
        the value of the last ascending breakpoint whose threshold ``<= iteration``; before
        the first threshold the base ``symmetry_beta`` captured at construction is used.
        """
        if not self._symmetry_beta_schedule:
            return
        beta = self._symmetry_beta_base
        for threshold, value in self._symmetry_beta_schedule:
            if iteration >= threshold:
                beta = value
        self.alg.symmetry_beta = beta

    def log(self, logs: dict, width: int = 80, pad: int = 35):
        self.tot_timesteps += self.num_steps_per_env * self.env.num_envs
        self.tot_time += logs["collection_time"] + logs["learn_time"]
        iteration_time = logs["collection_time"] + logs["learn_time"]

        ep_string = ""
        if logs["ep_infos"]:
            for key in logs["ep_infos"][0]:
                # Collect values in a list first, then single torch.cat to avoid O(n^2) allocations
                values = []
                for ep_info in logs["ep_infos"]:
                    # handle scalar and zero dimensional tensor infos
                    if key not in ep_info:
                        continue
                    val = ep_info[key]
                    if not isinstance(val, torch.Tensor):
                        val = torch.tensor([val], device=self.device)
                    elif len(val.shape) == 0:
                        val = val.unsqueeze(0)
                    else:
                        val = val.to(self.device)
                    values.append(val)
                if not values:
                    continue
                infotensor = torch.cat(values)
                value = torch.mean(infotensor.float())
                if "/" in key:
                    self.writer.add_scalar(key, value, logs["it"])
                    ep_string += f"""{f"{key}:":>{pad}} {value:.4f}\n"""
                else:
                    self.writer.add_scalar("Episode/" + key, value, logs["it"])
                    ep_string += f"""{f"Mean episode {key}:":>{pad}} {value:.4f}\n"""
        actor_critic = self.alg.actor_critic
        # An actor-critic whose sampled std is not its std parameter (e.g. floored) names it as noise_std.
        if getattr(actor_critic, "noise_std", None) is not None:
            mean_std = actor_critic.noise_std.mean()
        elif hasattr(actor_critic, "fixed_std"):
            mean_std = actor_critic.fixed_std.mean()
        else:
            mean_std = actor_critic.std.mean()
        fps = int(self.num_steps_per_env * self.env.num_envs / (logs["collection_time"] + logs["learn_time"]))
        for name, item in logs.items():
            if "_loss" in name:
                title = name.replace("_", " ")
                self.writer.add_scalar(f"Loss/{title}", item, logs["it"])
            elif name.startswith("gcr/"):
                # GCR conflict/projection diagnostics; already namespaced by the algorithm.
                self.writer.add_scalar(f"GCR/{name.removeprefix('gcr/')}", item, logs["it"])
        self.writer.add_scalar("Loss/learning_rate", self.alg.learning_rate, logs["it"])
        if self._symmetry_beta_schedule and hasattr(self.alg, "symmetry_beta"):
            self.writer.add_scalar("Loss/symmetry_beta", self.alg.symmetry_beta, logs["it"])
        self.writer.add_scalar("Policy/mean_noise_std", mean_std.item(), logs["it"])
        if "action_std_cap" in logs:
            self.writer.add_scalar("Policy/action_std_cap", logs["action_std_cap"], logs["it"])
        self.writer.add_scalar("Perf/total_fps", fps, logs["it"])
        self.writer.add_scalar("Perf/collection time", logs["collection_time"], logs["it"])
        self.writer.add_scalar("Perf/learning_time", logs["learn_time"], logs["it"])
        if len(logs["rewbuffer"]) > 0:
            self.writer.add_scalar(
                "Train/mean_reward",
                statistics.mean(logs["rewbuffer"]),
                logs["it"],
            )
            self.writer.add_scalar(
                "Train/mean_episode_length",
                statistics.mean(logs["lenbuffer"]),
                logs["it"],
            )
            if self.logger_type != "wandb":  # wandb does not support non-integer x-axis logging
                self.writer.add_scalar(
                    "Train/mean_reward/time",
                    statistics.mean(logs["rewbuffer"]),
                    self.tot_time,
                )
                self.writer.add_scalar(
                    "Train/mean_episode_length/time",
                    statistics.mean(logs["lenbuffer"]),
                    self.tot_time,
                )

        self._log_terrain_level_distribution(logs["it"])

        # System resources (GPU memory, CPU, RAM) for memory-leak diagnosis.
        resources = get_system_resources(self.device)
        log_system_resources(self.writer, resources, logs["it"])

        self.print_msg(logs, width, pad, iteration_time, ep_string, mean_std, fps)

    def _log_terrain_level_distribution(self, it: int) -> None:
        """Emit a ``Curriculum/terrain_level_dist`` histogram of per-env terrain levels.

        Complements the ``Curriculum/terrain_levels`` scalar (the mean) by showing
        the distribution's shape. Safe no-op when the backend is not tensorboard
        (wandb/neptune writers may lack ``add_histogram``) or the env has no
        terrain-level curriculum (e.g. flat/plane terrains).
        """
        # add_histogram is tensorboard-only; wandb/neptune writers may lack it.
        if self.logger_type != "tensorboard":
            return

        terrain = getattr(getattr(self.env.unwrapped, "scene", None), "terrain", None)
        terrain_levels = getattr(terrain, "terrain_levels", None)
        if terrain_levels is None:
            # Flat/plane terrains have no curriculum levels — nothing to plot.
            return

        try:
            # One bin per integer level so each bar is the count of envs at that
            # level. ``max_terrain_level`` (== terrain generator ``num_rows``) is
            # set alongside ``terrain_levels``; fall back to the observed max.
            num_levels = int(getattr(terrain, "max_terrain_level", 0)) or int(terrain_levels.max().item()) + 1
            num_levels = max(num_levels, 1)
            bin_edges = [level - 0.5 for level in range(num_levels + 1)]
            self.writer.add_histogram(
                "Curriculum/terrain_level_dist",
                terrain_levels.detach().flatten().float(),
                it,
                bins=bin_edges,
            )
        except Exception:
            # Instrumentation must never take down a training run.
            logger.exception("Failed to log terrain level distribution histogram")

    def print_msg(self, logs, width, pad, iteration_time, ep_string, mean_std, fps):
        it_str = f" \033[1m Learning iteration {logs['it']}/{logs['tot_iter']} \033[0m "

        if len(logs["rewbuffer"]) > 0:
            log_string = f"""
{"#" * width}
{it_str.center(width, " ")}\n
{"Computation:":>{pad}} {fps:.0f} steps/s (collection: {logs["collection_time"]:.3f}s, learning {logs["learn_time"]:.3f}s)
{"Mean action noise std:":>{pad}} {mean_std.item():.2f}
{"Mean reward:":>{pad}} {statistics.mean(logs["rewbuffer"]):.2f}
{"Mean episode length:":>{pad}} {statistics.mean(logs["lenbuffer"]):.2f}
"""  # noqa: E501
        else:
            log_string = f"""
{"#" * width}
{it_str.center(width, " ")}\n
{"Computation:":>{pad}} {fps:.0f} steps/s (collection: {logs["collection_time"]:.3f}s, learning {logs["learn_time"]:.3f}s)
{"Mean action noise std:":>{pad}} {mean_std.item():.2f}
"""  # noqa: E501

        for name, item in logs.items():
            if "_loss" in name:
                title = name.replace("_", " ")
                log_string += f"""{(title):>{pad}}: {item:.4f}\n"""

        log_string += ep_string
        log_string += (
            f"""{"-" * width}\n"""
            f"""{"Total timesteps:":>{pad}} {self.tot_timesteps}\n"""
            f"""{"Iteration time:":>{pad}} {iteration_time:.2f}s\n"""
            f"""{"Total time:":>{pad}} {format_duration(self.tot_time)}\n"""
            f"""{"ETA:":>{pad}} {format_duration(self.tot_time / (logs["it"] - logs["start_iter"] + 1) * (logs["tot_iter"] - logs["it"]))}\n"""  # noqa: E501
        )
        print(log_string)

    def _collect_submodule_optimizer_states(self) -> dict[str, dict]:
        """Collect optimizer state dicts from submodules of actor_critic.

        Submodules (e.g. HIMEstimator, InverseEstimator) each
        maintain their own Adam optimizer whose state is *not* part of the main
        PPO optimizer.  This helper discovers them dynamically so that save/load
        can persist and restore them, preventing momentum/variance resets on
        checkpoint resume.
        """
        states: dict[str, dict] = {}
        for name, module in self.alg.actor_critic.named_modules():
            if name and hasattr(module, "optimizer") and isinstance(module.optimizer, torch.optim.Optimizer):
                states[name] = module.optimizer.state_dict()
        return states

    def _restore_submodule_optimizer_states(self, states: dict[str, dict]) -> None:
        """Restore optimizer state dicts into submodules of actor_critic."""
        for name, module in self.alg.actor_critic.named_modules():
            if name and hasattr(module, "optimizer") and isinstance(module.optimizer, torch.optim.Optimizer):
                if name in states:
                    module.optimizer.load_state_dict(states[name])
                else:
                    print(f"[WARNING] No saved optimizer state for submodule '{name}'; using fresh optimizer state.")

    def _capture_episode_state(self) -> dict:
        """Capture rolling episode-reward history for seamless checkpoint resume.

        Only the rolling buffers of *completed* episodes are persisted — they
        describe finished trajectories and remain valid after env reconstruction.
        Mid-episode state (episode_length_buf, cur_reward_sum, _episode_sums) is
        deliberately NOT captured: the env's physics state is reset on reload,
        so restoring those would mix old reward with reward from a different
        physical trajectory.  See the comment in learn() on init_at_random_ep_len.
        """
        return {
            "rewbuffer": list(self.rewbuffer),
            "lenbuffer": list(self.lenbuffer),
        }

    def _restore_episode_state(self, state: dict) -> None:
        """Restore rolling episode-reward history captured by _capture_episode_state()."""
        rewbuffer = state.get("rewbuffer")
        if isinstance(rewbuffer, list):
            self.rewbuffer.clear()
            self.rewbuffer.extend(rewbuffer)
        lenbuffer = state.get("lenbuffer")
        if isinstance(lenbuffer, list):
            self.lenbuffer.clear()
            self.lenbuffer.extend(lenbuffer)

    def save(self, path, infos=None):
        if self.rollout_engine is not None:
            with self.rollout_engine.checkpoint_view():
                return self._save(path, infos)
        return self._save(path, infos)

    def _save(self, path, infos=None):
        merged_infos = {} if infos is None else dict(infos)
        merged_infos["curriculum_state"] = capture_curriculum_state(self.env)

        saved_dict = {
            "model_state_dict": self.alg.actor_critic.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "iter": self.current_learning_iteration,
            "infos": merged_infos,
            "learning_rate": self.alg.learning_rate,
            "episode_state": self._capture_episode_state(),
        }
        submodule_optim_states = self._collect_submodule_optimizer_states()
        if submodule_optim_states:
            saved_dict["submodule_optimizer_state_dicts"] = submodule_optim_states
        if hasattr(self.alg, "checkpoint_state"):
            saved_dict.update(self.alg.checkpoint_state())
        if self.empirical_normalization:
            saved_dict["obs_norm_state_dict"] = self.obs_normalizer.state_dict()
            saved_dict["critic_obs_norm_state_dict"] = self.critic_obs_normalizer.state_dict()
        # Save PyTorch RNG state so domain randomization is reproducible on resume.
        saved_dict["torch_rng_state"] = torch.get_rng_state()
        if "cuda" in str(self.device):
            saved_dict["torch_cuda_rng_state"] = torch.cuda.get_rng_state(self.device)
        torch.save(saved_dict, path)

        if self.logger_type in ["neptune", "wandb"]:
            self.writer.save_model(path, self.current_learning_iteration)

    def load(self, path, load_optimizer=True, load_curriculum=False, allow_missing_obs_norm=False):
        # weights_only: a checkpoint holds tensors, containers and numbers, so unpickling anything else
        # (code included) is refused. A subclass that saves other types lists them in CHECKPOINT_SAFE_GLOBALS.
        with torch.serialization.safe_globals(list(self.CHECKPOINT_SAFE_GLOBALS)):
            loaded_dict = torch.load(path, map_location=self.device, weights_only=True)
        for hook in CHECKPOINT_LOAD_HOOKS:
            hook(self, loaded_dict, path)
        self.alg.actor_critic.load_state_dict(
            loaded_dict["model_state_dict"],
        )
        if self.empirical_normalization:
            has_obs = "obs_norm_state_dict" in loaded_dict
            has_critic = "critic_obs_norm_state_dict" in loaded_dict
            if has_obs and has_critic:
                self.obs_normalizer.load_state_dict(loaded_dict["obs_norm_state_dict"])
                self.critic_obs_normalizer.load_state_dict(loaded_dict["critic_obs_norm_state_dict"])
                # The runner requires a critic group (__init__ reads its dims), so both normalizers are used.
                if self.cfg.freeze_unlearned_obs_norm:
                    for name in freeze_unlearned_pair(
                        self.obs_normalizer, self.critic_obs_normalizer, critic_used=True
                    ):
                        logger.warning(FREEZE_UNLEARNED_WARNING, name, path)
            elif not has_obs and not has_critic:
                if not allow_missing_obs_norm:
                    raise KeyError(
                        f"Checkpoint {path!r} has no obs_norm_state_dict but empirical_normalization=True. "
                        "Starting the normalizer from scratch on a resumed/residual policy will feed the actor "
                        "a wildly different input distribution. Pass allow_missing_obs_norm=True to opt in."
                    )
                print("WARNING: checkpoint has no obs_norm_state_dict. Obs normalizer will start from scratch.")
            else:
                # Asymmetric: one present, one missing. Always an error — the checkpoint is malformed.
                raise KeyError(
                    f"Checkpoint {path!r} has obs_norm_state_dict={has_obs} but "
                    f"critic_obs_norm_state_dict={has_critic}. Both must be present or both absent."
                )
        if self.rollout_engine is not None:
            self.rollout_engine.on_checkpoint_loaded()
        if load_optimizer:
            opt_sd = _pad_optimizer_param_groups(loaded_dict["optimizer_state_dict"], self.alg.optimizer)
            self.alg.optimizer.load_state_dict(opt_sd)
            # Keep the config's weight_decay authoritative over the checkpoint's.
            reassert_config_hparams(self.alg.optimizer)
            # Restore submodule optimizer states (backwards-compatible with older checkpoints).
            submodule_optim_states = loaded_dict.get("submodule_optimizer_state_dicts")
            if submodule_optim_states is None:
                # Fall back to old key for backwards compatibility.
                submodule_optim_states = loaded_dict.get("estimator_optimizer_state_dicts")
            if submodule_optim_states is not None:
                self._restore_submodule_optimizer_states(submodule_optim_states)
            else:
                print(
                    "[WARNING] Checkpoint does not contain submodule optimizer states. "
                    "Submodule optimizers will start with fresh state."
                )
            # Restore adaptive learning rate (backwards-compatible with older checkpoints).
            saved_lr = loaded_dict.get("learning_rate")
            if saved_lr is not None:
                self.alg.learning_rate = saved_lr
            else:
                print(
                    "[WARNING] Checkpoint does not contain learning_rate. "
                    "Adaptive learning rate will reset to initial config value."
                )
            if hasattr(self.alg, "load_checkpoint_state"):
                self.alg.load_checkpoint_state(loaded_dict)
        self.current_learning_iteration = loaded_dict["iter"]
        infos = loaded_dict.get("infos")
        # Only restore curriculum during training to avoid mutating inference runs.
        if load_curriculum:
            curriculum_state = infos.get("curriculum_state") if isinstance(infos, dict) else None
            if curriculum_state is None:
                approx_steps = self.current_learning_iteration * self.num_steps_per_env
                curriculum_state = {"common_step_counter": approx_steps}
            apply_curriculum_state(self.env, curriculum_state)

            hook = _training_hook(self)
            if hook is not None and isinstance(infos, dict):
                hook.on_load(self, infos)

            # Restore per-env episode state so partial episodes continue to
            # accumulate reward rather than logging truncated values on resume.
            episode_state = loaded_dict.get("episode_state")
            if isinstance(episode_state, dict):
                self._restore_episode_state(episode_state)
            else:
                print(
                    "[WARNING] Checkpoint does not contain episode_state. "
                    "Train/mean_reward will dip briefly while the 100-episode "
                    "rolling buffer refills."
                )

            # Restore PyTorch RNG state so domain randomization picks up where
            # it left off (backwards-compatible with older checkpoints).
            saved_cpu_rng = loaded_dict.get("torch_rng_state")
            if saved_cpu_rng is not None:
                torch.set_rng_state(saved_cpu_rng.cpu())
            else:
                print(
                    "[WARNING] Checkpoint does not contain torch_rng_state. "
                    "CPU RNG will not be restored; domain randomization may diverge."
                )
            if "cuda" in str(self.device):
                saved_cuda_rng = loaded_dict.get("torch_cuda_rng_state")
                if saved_cuda_rng is not None:
                    torch.cuda.set_rng_state(saved_cuda_rng.cpu(), self.device)
                else:
                    print(
                        "[WARNING] Checkpoint does not contain torch_cuda_rng_state. "
                        "CUDA RNG will not be restored; domain randomization may diverge."
                    )
        return infos

    def get_inference_policy(self, device=None):
        self.eval_mode()  # switch to evaluation mode (dropout for example)
        if device is not None:
            self.alg.actor_critic.to(device)
        policy = self.alg.actor_critic.act_inference
        if self.cfg.empirical_normalization:
            if device is not None:
                self.obs_normalizer.to(device)
            policy = lambda x, *images: self.alg.actor_critic.act_inference(  # noqa: E731
                self.obs_normalizer(x), *images
            )
        return policy

    def train_mode(self):
        self.alg.actor_critic.train()
        if self.empirical_normalization:
            self.obs_normalizer.train()
            self.critic_obs_normalizer.train()

    def eval_mode(self):
        self.alg.actor_critic.eval()
        if self.empirical_normalization:
            self.obs_normalizer.eval()
            self.critic_obs_normalizer.eval()

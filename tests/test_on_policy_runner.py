# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""``FaunaOnPolicyRunner``'s image actor hand-off, learning-rate decay and rollout-engine check, on a stand-in env with
a stand-in actor-critic and algorithm registered in its tables."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

runner_module = pytest.importorskip("fauna_lab.rl.fauna_on_policy_runner", reason="needs rsl_rl and isaaclab")
runner_cfgs = pytest.importorskip("fauna_lab.envs.configs.runners.base", reason="needs isaaclab")

NUM_ENVS, NUM_ACTIONS, OBS_DIM, CRITIC_DIM = 2, 3, 4, 5
FRAME = (6, 8, 3)
STEPS = 3
LR = 1.0e-3


class _Env:
    """The VecEnv surface the runner reads. Every frame of step t holds t."""

    num_envs, num_actions, n_history, device, max_episode_length, cfg = NUM_ENVS, NUM_ACTIONS, 1, "cpu", 100, None

    def __init__(self):
        self.t = 0
        self.episode_length_buf = torch.zeros(NUM_ENVS, dtype=torch.long)
        self.observation_manager = SimpleNamespace(
            group_obs_term_dim={"policy": [(OBS_DIM,)], "critic": [(CRITIC_DIM,)], "camera": [FRAME]},
            active_terms={"policy": ["obs"], "critic": ["obs"], "camera": ["rgb"]},
            group_obs_dim={"policy": (OBS_DIM,), "critic": (CRITIC_DIM,), "camera": FRAME},
        )

    @property
    def unwrapped(self):
        return self

    def _infos(self):
        frames = torch.full((NUM_ENVS, *FRAME), self.t, dtype=torch.uint8)
        return {"observations": {"critic": torch.randn(NUM_ENVS, CRITIC_DIM), "camera": frames}}

    def get_observations(self):
        return torch.randn(NUM_ENVS, OBS_DIM), self._infos()

    def step(self, actions):
        self.t += 1
        return torch.randn(NUM_ENVS, OBS_DIM), torch.zeros(NUM_ENVS), torch.zeros(NUM_ENVS), self._infos()


class _ActorCritic(nn.Module):
    def __init__(self, cfg, group_obs_term_dims, group_obs_term_names, n_history, num_actions, **kwargs):
        super().__init__()
        self.std = nn.Parameter(torch.ones(num_actions))
        self.inference_frames = []

    def act_inference(self, obs, *images):
        self.inference_frames.append(images)
        return torch.zeros(obs.shape[0], NUM_ACTIONS)


class _Algorithm:
    """Acts with zeros; records the frames each step hands it and each update's learning rate."""

    def __init__(self, actor_critic, device="cpu", symmetry_manager=None, learning_rate=LR, **kwargs):
        self.actor_critic = actor_critic
        self.learning_rate = learning_rate
        self.optimizer = torch.optim.SGD(actor_critic.parameters(), lr=learning_rate)
        self.frames, self.update_lrs = [], []

    def init_storage(self, num_envs, num_transitions, obs_shape, critic_obs_shape, action_shape, image_shape=None):
        self.image_shape = image_shape

    def act(self, obs, critic_obs, *images):
        self.frames.append(images)
        return torch.zeros(obs.shape[0], NUM_ACTIONS)

    def process_env_step(self, rewards, dones, infos):
        pass

    def compute_returns(self, critic_obs):
        pass

    def update(self):
        self.update_lrs.append(self.optimizer.param_groups[0]["lr"])
        return {}


class _NoImageAlgorithm(_Algorithm):
    def init_storage(self, num_envs, num_transitions, obs_shape, critic_obs_shape, action_shape):
        pass


class _AnyKeywordAlgorithm(_Algorithm):
    def init_storage(self, *args, **kwargs):
        self.image_shape = kwargs.get("image_shape")


class _Writer:
    def add_scalar(self, *args, **kwargs):
        pass


def _algorithm_cfg(class_name="_Algorithm", **knobs):
    fields = {
        "class_name": class_name,
        "num_learning_epochs": 1,
        "num_mini_batches": 1,
        "learning_rate": LR,
        "schedule": "fixed",
        "gamma": 0.99,
        "lam": 0.95,
        "entropy_coef": 0.0,
        "desired_kl": 0.01,
        "max_grad_norm": 1.0,
        "value_loss_coef": 1.0,
        "use_clipped_value_loss": True,
        "clip_param": 0.2,
    }
    return runner_cfgs.FaunaRslRlPpoAlgorithmCfg(**{**fields, **knobs})


@pytest.fixture
def make_runner(monkeypatch, tmp_path):
    for cls in (_Algorithm, _NoImageAlgorithm, _AnyKeywordAlgorithm):
        monkeypatch.setitem(runner_module.PPOS, cls.__name__, cls)
    monkeypatch.setitem(runner_module.ACTOR_CRITICS, "_ActorCritic", _ActorCritic)

    def make(image_group="camera", empirical_normalization=False, **algorithm):
        cfg = runner_cfgs.FaunaOnPolicyRunnerCfg(
            num_steps_per_env=STEPS,
            max_iterations=10,
            save_interval=1000,
            empirical_normalization=empirical_normalization,
            experiment_name="test",
            resume_warmup_steps=2,
            algorithm=_algorithm_cfg(**algorithm),
        )
        cfg.actor_critic = SimpleNamespace(class_name="_ActorCritic", image_group=image_group)
        runner = runner_module.FaunaOnPolicyRunner(_Env(), cfg, log_dir=str(tmp_path), device="cpu")
        runner.writer, runner.logger_type = _Writer(), "tensorboard"
        return runner

    return make


def _steps(frames):
    """The step each frame batch comes from, after checking it is uint8 and holds only that step."""
    steps = []
    for (batch,) in frames:
        step = int(batch.flatten()[0])
        assert batch.dtype == torch.uint8 and batch.shape == (NUM_ENVS, *FRAME)
        assert torch.equal(batch, torch.full_like(batch, step))
        steps.append(step)
    return steps


def test_an_image_actor_acts_on_each_steps_frames(make_runner):
    runner = make_runner()
    runner.learn(1)
    assert runner.alg.image_shape == FRAME
    assert _steps(runner.alg.frames) == list(range(STEPS))


def test_an_actor_without_an_image_group_gets_no_frames(make_runner):
    runner = make_runner(image_group=None)
    runner.learn(1)
    assert runner.alg.image_shape is None and runner.alg.frames == [()] * STEPS


def test_the_resume_warm_up_acts_on_each_steps_frames(make_runner):
    runner = make_runner()
    runner.current_learning_iteration = 1
    runner.learn(1)
    assert _steps(runner.alg.actor_critic.inference_frames) == [0, 1]
    assert _steps(runner.alg.frames) == [2, 3, 4]


def test_the_normalized_inference_policy_hands_the_frames_on(make_runner):
    runner = make_runner(empirical_normalization=True)
    frames = torch.zeros(NUM_ENVS, *FRAME, dtype=torch.uint8)
    runner.get_inference_policy()(torch.randn(NUM_ENVS, OBS_DIM), frames)
    assert runner.alg.actor_critic.inference_frames[-1][0] is frames


def test_an_init_storage_without_image_shape_is_refused_and_one_with_kwargs_is_not(make_runner):
    with pytest.raises(TypeError, match="takes no image_shape"):
        make_runner(class_name="_NoImageAlgorithm")
    assert make_runner(class_name="_AnyKeywordAlgorithm").alg.image_shape == FRAME


def test_a_rollout_engine_is_refused_for_an_image_actor(make_runner, monkeypatch):
    monkeypatch.setattr(runner_module, "ROLLOUT_ENGINE_FACTORY", lambda runner: SimpleNamespace())
    with pytest.raises(TypeError, match="hands the algorithm none"):
        make_runner()
    assert make_runner(image_group=None).rollout_engine is not None


def test_lr_decay_runs_from_the_first_iteration_then_holds(make_runner):
    runner = make_runner(lr_decay="linear", lr_decay_iterations=2, lr_decay_final=1.0e-4)
    runner.current_learning_iteration = 10
    runner.learn(4)
    assert runner.alg.update_lrs == pytest.approx([1.0e-3, 5.5e-4, 1.0e-4, 1.0e-4])
    assert runner.alg.learning_rate == pytest.approx(1.0e-4)


def test_lr_decay_start_iteration_anchors_the_schedule(make_runner):
    runner = make_runner(lr_decay="linear", lr_decay_iterations=2, lr_decay_final=1.0e-4, lr_decay_start_iteration=9)
    runner.current_learning_iteration = 10
    runner.learn(2)
    assert runner.alg.update_lrs == pytest.approx([5.5e-4, 1.0e-4])


def test_lr_decay_is_off_by_default_and_never_reaches_the_algorithm():
    alg_cfg = _algorithm_cfg().to_dict()
    assert runner_module._lr_decay_schedule(alg_cfg) is None
    assert not [key for key in alg_cfg if key.startswith("lr_decay")]


@pytest.mark.parametrize(
    ("knobs", "match"),
    [
        ({"lr_decay": "cosine", "lr_decay_iterations": 2}, "expected one of"),
        ({"lr_decay": "linear", "lr_decay_iterations": 2, "schedule": "adaptive"}, "needs schedule 'fixed'"),
        ({"lr_decay": "linear"}, "lr_decay_iterations > 0"),
        ({"lr_decay": "linear", "lr_decay_iterations": 2, "lr_decay_final": -1.0}, "lr_decay_final >= 0"),
        ({"lr_decay_iterations": 2}, "need algorithm.lr_decay"),
        ({"lr_decay_final": 1.0e-4}, "need algorithm.lr_decay"),
        ({"lr_decay_start_iteration": 0}, "need algorithm.lr_decay"),
    ],
)
def test_an_invalid_lr_decay_is_refused(knobs, match):
    with pytest.raises(ValueError, match=match):
        runner_module._lr_decay_schedule(_algorithm_cfg(**knobs).to_dict())

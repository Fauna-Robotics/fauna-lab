# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Schema and defaults for the YAML experiment config.

``DEFAULT_CONFIG`` maps each top-level section to its keys and default values. A config may only
use keys listed here; :func:`check_config` fills in every key the config leaves out. Code that
adds config sections or keys registers them by adding them to these dicts before any config is
checked.
"""

ENVIRONMENT_CONFIG_KEYS = {
    "robot": {"root_pos": None, "root_orient": None, "usd_path": None},
    "n_history": 6,
    "seed": 42,
    "custom_actuators": False,
    "actuator_overrides": None,  # Per-joint overrides for effort/saturation/velocity limits
    # EnvCfg attributes to set, by dotted path (e.g. "sim.physics.gpu_heap_capacity"), as train.py --override
    # does; --override wins over these. Inference applies them too, and skips one only its play env cfg refuses.
    "env_cfg_overrides": None,
    "disable_events": None,  # Event term names to drop from env_cfg.events (ablations)
    "terrain_type": None,
    "terrain_curriculum": None,
}
EXPERIMENT_CONFIG_KEYS = {
    "log_path": "/tmp/sim-experiments",
    "group": None,
    # W&B project name (used only when the logger resolves to wandb — see the FAUNA_LOGGER
    # environment variable). None = fall back to experiment.group; the runner-cfg default
    # (wandb_project, e.g. "isaaclab") is only used when experiment.group is also unset.
    "wandb_project": None,
    # NOTE: the metrics logger (tensorboard/wandb) is NOT a config key — where metrics go is a
    # property of the *environment* a run executes in, not of the committed experiment. It is
    # selected by the ``FAUNA_LOGGER`` environment variable (see TrainLauncher), so the same config
    # runs with tensorboard locally and W&B elsewhere with no edit.
}

TRAINING_CONFIG_KEYS = {
    "task": None,
    "seed": 42,
    "num_iterations": 10000,
    "device": "cuda:0",
    "disable_fabric": False,
    "num_envs": 4096,
    "run_name": None,
    "resume_train_params": {
        "resume_training": False,
        "run_name": "",  # Selects the last run
        "checkpoint": "model_*",  # Selects the last checkpoint
        "resume_path": None,
        # Restore the checkpoint's curriculum state (per-env terrain assignment, step counters,
        # command ranges, sampler and episode state). Disable when resuming into a different env
        # or terrain, whose per-env state the checkpoint's does not describe.
        "resume_curriculum": True,
    },
}

INFERENCE_CONFIG_KEYS = {
    "task": None,
    "num_envs": 1,
    "episode_length": 1000,
    "device": "cuda:0",
    "run_name": "",
    "checkpoint": "model_*",
    "checkpoint_path": None,  # Direct path to checkpoint (overrides run_name/checkpoint)
    "disable_fabric": False,
    "action_alpha": 0.0,
    "time_lag": 0.0,
    "logging_decimation": 4,
    "max_total_current": 40.0,
    "per_can_bus_limits": False,
    "warn_max_current": False,
    "phase_start_offset": 0.0,
    "phase_completion_threshold": 1.0,
    "joint_action_bias": {
        "joint_names": [],
        "bias_limit": 0.0,
        "bias_stiffness": 0.0,
        # Bias only envs whose compliance command exceeds this; None biases unconditionally.
        "compliance_threshold": None,
    },
    "num_period_timesteps": 1.0,
    "terrain_generator": {
        "num_rows": None,
        "num_cols": None,
        "curriculum": None,
        "difficulty_range": None,  # [lower, upper]
        "ground_lowest_row": None,  # anchor lowest rendered ascending-stairs row at z=0
    },
}

EXPORT_CONFIG_KEYS = {
    "export_path": None,
    "log_commit_hash": True,
    "use_onnx": True,
    "onnx_optimize": True,
    # Record in settings.json that the deploy runtime should build a TensorRT
    # engine from the exported ONNX (vs. the plain ONNX Runtime path). Opt-in;
    # the flag is consumed by the deploy runtime, not by the export itself.
    "use_tensorrt": False,
    "command_ranges": {
        "vx_range": [-0.5, 1.0],
        "vy_range": [-0.5, 0.5],
        "wz_range": [-1.0, 1.0],
        "root_height_range": [0.2, 0.6],
        "root_pitch_range": [-0.1, 0.75],
        "root_roll_range": [-0.3, 0.3],
        "root_yaw_range": [-0.3, 0.3],
        "compliance_range": [0.0, 1.0],
    },
    # Joint overrides for exported policy (action and observation values)
    "joint_overrides": None,
}

INFERENCE_VIDEO_CONFIG_KEYS = {
    "enabled": False,
    "folder": None,  # None = auto-derive as {log_root_path}/inference_videos
    "interval": 0,  # 0 = single video from step 0; >0 = start a new video every N steps
    "length": 500,  # max frames per video
    "name_prefix": None,  # None = <run_dir>-<checkpoint_stem> of the resolved checkpoint, else "rl-video"
    # 3rd-person camera following a scene asset of env 0 (side-rear view at torso
    # height). Override to reframe without a code edit.
    "camera_asset": "robot",
    "camera_eye": [2.5, -2.5, 1.5],
    "camera_lookat": [0.0, 0.0, 0.0],
    "resolution": [1280, 720],  # [width, height] in pixels
    # When True, add the video camera but no recorder: the caller captures frames
    # itself, e.g. through fauna_lab.envs.video.kit_frame_source.
    "manual_capture": False,
}

DEFAULT_CONFIG = {
    "environment": ENVIRONMENT_CONFIG_KEYS,
    "training": TRAINING_CONFIG_KEYS,
    "experiment": EXPERIMENT_CONFIG_KEYS,
    "inference": INFERENCE_CONFIG_KEYS,
    "exporting": EXPORT_CONFIG_KEYS,
    # Inference-time video recording (fauna_lab.envs.video.VideoRecorder, driven by the Launcher).
    "inference_video": INFERENCE_VIDEO_CONFIG_KEYS,
}

# ``{(section, key): message}`` for retired keys. A config that sets one fails with that message rather
# than the generic unknown-key error.
REMOVED_KEYS: dict[tuple[str, str], str] = {}


def check_config(config) -> dict:
    assert isinstance(config, dict), "Config is not a dictionary"

    for base_key in config:
        assert base_key in DEFAULT_CONFIG, (
            f"Base key: '{base_key}' not found in default config. Add new base key to default config."
        )

        # Skip validation for list-type configs or configs where default is None (no schema to
        # validate against)
        default_value = DEFAULT_CONFIG[base_key]
        if default_value is None or isinstance(config[base_key], list):
            continue

        for key in config[base_key]:
            if (base_key, key) in REMOVED_KEYS:
                raise AssertionError(REMOVED_KEYS[(base_key, key)])
            assert key in DEFAULT_CONFIG[base_key], (
                f"Key: '{key}' is not permissible. Add new key-value pair to default {base_key}."
            )

    for base_key in DEFAULT_CONFIG:
        if base_key not in config:
            print(f"Base key: '{base_key}' not found in config. Assigning default values.")
            config[base_key] = DEFAULT_CONFIG[base_key]
            continue

        default_value = DEFAULT_CONFIG[base_key]
        if default_value is None or isinstance(config[base_key], list):
            continue

        for key in DEFAULT_CONFIG[base_key]:
            if key not in config[base_key]:
                print(f"Key ['{base_key}']['{key}'] not found in config. Assigning default value.")
                config[base_key][key] = DEFAULT_CONFIG[base_key][key]

    return config

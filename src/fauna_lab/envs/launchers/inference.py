# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.metadata
from pathlib import Path

import carb
import carb.input  # Sim 6.0: submodule isn't auto-imported by `import carb`
import git

from fauna_lab.envs.headless import HEADLESS

if not HEADLESS:
    import omni.appwindow  # type: ignore

import omni.log  # type: ignore
import torch

from fauna_lab import deploy
from fauna_lab.envs import deploy_params, validation
from fauna_lab.envs.configs.robots import SPROUT_CAN_BUS_CONFIG
from fauna_lab.envs.launchers.base import (
    Launcher,
    build_inference_env_and_agent_cfg,
    resolve_inference_resume_path,
)
from fauna_lab.envs.launchers.manual_reset import ManualReset
from fauna_lab.envs.utils.utils import (
    get_teleop_joint_names,
    save_json_data,
)
from fauna_lab.rl.bridge import SimEnvInferenceBridge
from fauna_lab.rl.inference.policy_wrapper import PolicyWrapper

POLICY_METADATA_FILE_NAME = "metadata.json"
POLICY_SETTINGS_FILE_NAME = "settings.json"
ONNX_POLICY_FILE_NAME = "policy.onnx"
ONNX_POLICY_DATA_FILE_NAME = "policy.onnx.data"
TORCH_POLICY_FILE_NAME = "policy.pt"


class InferenceLauncher(Launcher):
    # Exporter classes (``agent_cfg.exporter``) this launcher can drive.
    EXPORTER_TYPES: tuple[type, ...] = (PolicyWrapper,)
    # Raise when the exported bundle breaks the deploy contract; when False, print the problems instead.
    STRICT_BUNDLE_VALIDATION = True

    def __init__(self, yaml_config_data: dict, *, checkpoint_path: str | None = None) -> None:
        # Explicit checkpoint override (e.g. play.py --load-model). When set, it is loaded
        # verbatim and the config's log_path/run_name/checkpoint are NOT consulted, so a full
        # path anywhere works, not just a run under the config's own log_path.
        self._checkpoint_override = Path(checkpoint_path).expanduser() if checkpoint_path else None
        super().__init__(yaml_config_data)

        self.update_log_start_time()

        self._before_checkpoint_load()

        self._load_inference_checkpoint()

        self._after_checkpoint_load()

        self._load_exported_policy()

        self._after_policy_load()

        self._init_empty_carry()

        self._init_pause_controller()
        self._manual_reset = ManualReset(self._env)

    def _before_checkpoint_load(self) -> None:
        """Runs once the env exists, before the checkpoint is loaded."""

    def _after_checkpoint_load(self) -> None:
        """Runs once the checkpoint is loaded, before the exported policy is built."""

    def _after_policy_load(self) -> None:
        """Runs once the exported policy is built, before its carry is initialized."""

    def _init_pause_controller(self) -> None:
        """Initialize keyboard controller for pausing physics simulation.

        The pause state is stored on the environment's unwrapped object so it can be
        shared with command classes (e.g., ControllableWalkCommand) that also handle
        keyboard events. If the environment already has the pause state initialized
        (by a command class), the launcher skips keyboard subscription to avoid
        double-toggling.
        """
        # A command class already handling keyboard events owns the pause state; don't
        # subscribe again (would double-toggle).
        if hasattr(self._env.unwrapped, "physics_paused"):
            return

        self._env.unwrapped.physics_paused = False

        # Fallback keyboard subscription for envs without controllable commands. May fail
        # in headless environments (e.g. CI) where input interfaces aren't available.
        try:
            self._input = carb.input.acquire_input_interface()
            self._appwindow = omni.appwindow.get_default_app_window()
            self._keyboard = self._appwindow.get_keyboard()
            self._sub_keyboard = self._input.subscribe_to_keyboard_events(self._keyboard, self._on_keyboard_event)
        except RuntimeError:
            pass

    def _on_keyboard_event(self, event) -> None:
        """Toggle physics pause on 'P'.

        Only active for envs that don't use controllable command classes that handle
        'P' themselves.
        """
        if not hasattr(event.input, "name"):
            return
        if event.input.name == "P" and event.type == carb.input.KeyboardEventType.KEY_PRESS:
            self._env.unwrapped.physics_paused = not self._env.unwrapped.physics_paused
            status = "PAUSED" if self._env.unwrapped.physics_paused else "RESUMED"
            print(f"Physics simulation {status}")

    @property
    def physics_paused(self) -> bool:
        """Whether physics simulation is currently paused."""
        return getattr(self._env.unwrapped, "physics_paused", False)

    def render_only(self) -> None:
        """Render the scene without stepping physics.

        Use this when physics is paused to keep the UI responsive.
        """
        self._env.unwrapped.sim.render()

    @property
    def num_inference_steps(self) -> int:
        return self._exp_cfg["inference"]["episode_length"] * self.decimation_multiplier

    @property
    def warn_max_current(self) -> bool:
        """Whether to warn when max_total_current is exceeded during inference.

        When enabled (True):
            - Automatic gain scaling for current limiting in PolicyWrapper is disabled
            - Instead, warnings are printed when the computed current exceeds max_total_current
            - Use check_and_warn_current_limit() to perform the check and print warnings

        When disabled (False, default):
            - PolicyWrapper automatically scales down stiffness and damping gains
              to keep the total current within max_total_current
            - No warnings are printed
        """
        return self._exp_cfg["inference"].get("warn_max_current", False)

    def _load_env_agent_cfg(self) -> None:
        self._task, self._env_cfg, self._agent_cfg, self.decimation_multiplier = build_inference_env_and_agent_cfg(
            self._exp_cfg
        )

    def _get_run_log_dir(self) -> None:
        super()._get_run_log_dir()

        self._log_root_path = Path(self._exp_cfg["experiment"]["log_path"]) / self._exp_cfg["experiment"]["group"]
        omni.log.info(f"Logging experiment in directory: {self._log_root_path}")

        self._run_name = self._exp_cfg["inference"]["run_name"]
        if self._run_name == "":
            self._run_name = self._agent_cfg.load_run

        self._resume_path = str(resolve_inference_resume_path(self._exp_cfg, self._run_name, self._checkpoint_override))

    def _bridge_class(self) -> type[SimEnvInferenceBridge]:
        return SimEnvInferenceBridge

    def _bridge_kwargs(self) -> dict:
        """Extra keyword arguments for the bridge constructor."""
        return {}

    def _load_exported_policy(self) -> None:
        self._termination_checks = self._env_cfg.terminations.check_keys()

        exporter_cls = self._agent_cfg.exporter
        if not issubclass(exporter_cls, self.EXPORTER_TYPES):
            names = " or ".join(t.__name__ for t in self.EXPORTER_TYPES)
            raise ValueError(f"Inference requires {names} exporters; got {exporter_cls}.")

        self._exported_policy = self._bridge_class()(
            actor_critic=self._runner.alg.actor_critic,
            policy_wrapper=exporter_cls,
            env=self._env,
            obs_normalizer=self._runner.obs_normalizer,
            exp_cfg=self._exp_cfg,
            resume_path=self._resume_path,
            **self._bridge_kwargs(),
        )

    def _checkpoint_load_kwargs(self) -> dict:
        """Extra keyword arguments for ``runner.load``."""
        return {}

    def _load_inference_checkpoint(self) -> None:
        omni.log.info(f"Loading model checkpoint from: {self._resume_path}")
        self._runner.load(
            self._resume_path, load_optimizer=False, load_curriculum=False, **self._checkpoint_load_kwargs()
        )
        print("Loading model:", self._resume_path)

    def _init_empty_carry(self) -> None:
        self._outputs, self._carry = {}, {}
        for key, shape in self._exported_policy.carry_items.items():
            self._carry[key] = torch.zeros(shape, device=self._env.device)  # type: ignore

    def reset_carry(self, mask: torch.Tensor) -> None:
        # Carry tensors are produced under torch.inference_mode() in run_inference(), so
        # in-place mutation must happen in the same mode.
        if not mask.any():
            return
        with torch.inference_mode():
            for key in self._carry:
                self._carry[key][mask] = 0.0
            self._exported_policy.reset(mask)

    def reset_carry_on_done(self) -> None:
        # step() increments episode_length_buf before resetting, so 0 right after a step means reset.
        self.reset_carry(self._env.unwrapped.episode_length_buf == 0)  # type: ignore

    def get_measurements(self) -> dict[str, torch.Tensor]:
        return self._exported_policy.get_measurements(self._env)

    def run_inference(self, inputs) -> dict[str, torch.Tensor]:  # type: ignore
        for key, value in self._carry.items():
            # Don't overwrite observations that were already computed by get_measurements
            if key not in inputs:
                inputs[key] = value

        outputs = self._exported_policy(inputs)

        for key in self._carry:
            new_key = f"updated_{key}"
            if new_key not in outputs:
                raise ValueError(f"Key {new_key} not found in outputs. Check the policy wrapper.")
            self._carry[key] = outputs[new_key]

        return outputs

    def step(self, outputs):
        return self._env.step(outputs["actions"])

    def check_and_warn_current_limit(self) -> None:
        """Check if current exceeds per-CAN-bus limits and print a warning.

        Reads the current values computed by CurrentLimitedArticulation and checks against
        per-CAN-bus limits. Uses the resolved config from the bridge when available,
        otherwise falls back to ``SPROUT_CAN_BUS_CONFIG`` defaults.
        """
        # current is computed by the articulation each physics substep.
        robot = self._env.unwrapped.scene["robot"]
        joint_currents = robot.data.current
        joint_names = robot.data.joint_names

        can_bus_config = self._exported_policy.can_bus_config or SPROUT_CAN_BUS_CONFIG

        for bus_name, (joint_patterns, current_limit) in can_bus_config.items():
            bus_joint_ids = []
            for idx, jname in enumerate(joint_names):
                for pattern in joint_patterns:
                    if pattern in jname:
                        bus_joint_ids.append(idx)
                        break

            if not bus_joint_ids:
                continue

            bus_current = torch.sum(joint_currents[:, bus_joint_ids], dim=-1)
            current_limit_exceeded = bus_current > current_limit

            if current_limit_exceeded.any():
                exceeded_envs = current_limit_exceeded.nonzero(as_tuple=True)[0].tolist()
                exceeded_currents = bus_current[current_limit_exceeded].tolist()
                print(
                    f"WARNING: {bus_name} current limit ({current_limit:.1f}A) exceeded "
                    f"in env(s) {exceeded_envs} with current(s) {[f'{c:.2f}A' for c in exceeded_currents]}"
                )

    def _policy_joint_names(self) -> list[str]:
        """settings.json's ``policy_joint_names``: the order deploy builds its per-joint inputs in."""
        return [item.replace("joint_dof_", "") for item in self._exported_policy.ordered_joint_names]

    def _teleop_motor_joints(self) -> list[str]:
        """settings.json's ``teleop_motor_joints``: the joints deploy accepts a teleop override for."""
        return get_teleop_joint_names(self._env)

    def _extra_policy_settings(self) -> dict:
        """Entries added to the end of ``settings.json``."""
        return {}

    def _extra_bundle_files(self, export_path_root: Path) -> list[Path]:
        """Write files the deploy bundle carries besides the policy, settings and metadata.

        Called before ``settings.json`` is written. Returns the paths written.
        """
        return []

    def _save_policy_settings(self, export_path_root: Path, sample_inputs: list, sample_outputs: list) -> None:
        network_io_info = {
            "policy_inputs": [
                item
                for item in sample_inputs
                if (item not in self._exported_policy.carry_items) and (item in deploy_params.VALID_DEPLOYMENT_OBS)
            ],
            "policy_outputs": sample_outputs,
            "carry": self._exported_policy.carry_items,
        }

        # Gains are stored per env, (num_envs, num_joints); the deploy runtime reads a single row.
        stiffness = torch.atleast_2d(self._exported_policy.default_joint_stiffness)  # type: ignore
        damping = torch.atleast_2d(self._exported_policy.default_joint_damping)  # type: ignore
        default_pose_kp = stiffness[0].cpu().numpy().tolist()
        default_pose_kd = damping[0].cpu().numpy().tolist()

        joint_info = {
            "policy_joint_names": self._policy_joint_names(),
            "action_joint_names": [item.replace("joint_dof_", "") for item in self._exported_policy.action_joint_names],
            "default_pose": self._exported_policy.default_joint_pos.cpu().numpy().tolist(),
            "default_pose_kp": default_pose_kp,
            "default_pose_kd": default_pose_kd,
            "joint_pos_action_scale": self._exported_policy.joint_pos_action_scale,
            "teleop_motor_joints": self._teleop_motor_joints(),
        }

        input_rescale_info = self._exp_cfg["exporting"]["command_ranges"]

        # Carry initial values baked at export time.
        carry_init = {}
        if hasattr(self._exported_policy, "carry_init"):
            carry_init = self._exported_policy.carry_init
        carry_init_info = {"carry_init": carry_init} if carry_init else {}

        control_dt = self._env_cfg.sim.dt * self._env_cfg.decimation * self.decimation_multiplier

        policy_settings = {
            "bundle_schema_version": deploy.BUNDLE_SCHEMA_VERSION,
            "control_dt": round(control_dt, 9),
            "robot_generation": self._get_robot_type_from_task_name(self._exp_cfg["inference"]["task"]),
            "use_onnx": self._exp_cfg["exporting"]["use_onnx"],
            "use_tensorrt": self._exp_cfg["exporting"]["use_tensorrt"],
            **network_io_info,
            **joint_info,
            **input_rescale_info,
            **carry_init_info,
            **self._extra_policy_settings(),
        }

        self._extra_bundle_files(export_path_root)

        save_json_data((export_path_root / POLICY_SETTINGS_FILE_NAME).resolve(), policy_settings)

    def _save_metadata(self, save_path: Path) -> None:
        try:
            fauna_lab_version = importlib.metadata.version("fauna-lab")
        except importlib.metadata.PackageNotFoundError:
            fauna_lab_version = "unknown"
        metadata = {
            "bundle_schema_version": deploy.BUNDLE_SCHEMA_VERSION,
            "fauna_lab_version": fauna_lab_version,
            "policy_path": str(self._resume_path),
            "train_usd": self._exp_cfg["environment"]["robot"]["usd_path"],
            "inference_env": self._exp_cfg["inference"]["task"],
            "max_total_current": self._exp_cfg["inference"]["max_total_current"],
            "time_lag": self._exp_cfg["inference"]["time_lag"],
        }

        if self._exp_cfg["exporting"]["log_commit_hash"]:
            try:
                git_repo = git.Repo(".", search_parent_directories=True)
                try:
                    branch_name = str(git_repo.active_branch)
                except (TypeError, ValueError):
                    # Detached HEAD state or HEAD reference doesn't exist
                    branch_name = "detached"
                try:
                    commit_hash = str(git_repo.head.commit.hexsha)
                except ValueError:
                    commit_hash = "unknown"
                git_info = {
                    "git-branch": branch_name,
                    "git-commit": commit_hash,
                }
                metadata.update(git_info)
            except git.InvalidGitRepositoryError:
                # Git repository not accessible (e.g., worktree gitdir not mounted in container)
                metadata.update({"git-branch": "unknown", "git-commit": "unknown"})

        for file_name, key in (
            (ONNX_POLICY_FILE_NAME, "onnx_sha256"),
            (ONNX_POLICY_DATA_FILE_NAME, "onnx_data_sha256"),
        ):
            path = save_path.parent / file_name
            if path.exists():
                metadata[key] = deploy.file_sha256(path)

        save_json_data(save_path, metadata)

    def _validate_bundle(self, export_path_root: Path) -> None:
        try:
            deploy.validate_bundle(export_path_root)
        except deploy.BundleValidationError as e:
            if self.STRICT_BUNDLE_VALIDATION:
                raise
            omni.log.warn(str(e))

    def _get_robot_type_from_task_name(self, task_name: str) -> str:
        task_name_lower = task_name.lower()
        if "sprout-" in task_name_lower:
            return "sprout"
        raise ValueError(f"Unknown robot type in task name: {task_name}")

    def _check_action_limit_matches_training(self, validation_path) -> None:
        validation.check_action_limit_matches_training(validation_path, self._env, self._exported_policy)

    def export_policy(
        self,
        sample_inputs: dict[str, torch.Tensor],
        sample_outputs: dict[str, torch.Tensor],
        default_name: str | None = None,
    ) -> Path:
        """Export the policy bundle; returns its directory."""
        # Clone sample tensors out of inference mode so ONNX export can trace.
        sample_inputs = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in sample_inputs.items()}
        sample_outputs = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in sample_outputs.items()}

        robot_type = self._get_robot_type_from_task_name(self._exp_cfg["inference"]["task"])
        validation.check_current_limiting_enabled(self._exp_cfg, self._exported_policy)
        validation.check_valid_current_limit(robot_type, self._exp_cfg["inference"]["max_total_current"])
        # Use the driving policy's checkpoint for validation when available (a runner that
        # wraps a frozen policy provides training_policy_path pointing to it). Falls back to the
        # loaded checkpoint otherwise.
        validation_path = getattr(self._runner, "training_policy_path", self._resume_path)
        validation.check_joint_params_match_training(validation_path, self._env, self._exported_policy)
        self._check_action_limit_matches_training(validation_path)
        validation.check_motor_targets_match_action_terms(
            self._env, self._exported_policy, sample_inputs, sample_outputs
        )
        if self._exp_cfg["exporting"]["export_path"] is not None:
            export_path_root = Path(self._exp_cfg["exporting"]["export_path"])
        else:
            if default_name is None:
                default_name = f"{self._exp_cfg['inference']['task'].lower()}"
            default_name = f"{default_name}-{self._log_start_time}"
            export_path_root = (
                self._log_root_path / Path(self._resume_path).parent.name / "exported_ckpts" / default_name
            )
        export_path_root.mkdir(parents=True, exist_ok=True)

        use_onnx = self._exp_cfg["exporting"]["use_onnx"]
        onnx_optimize = self._exp_cfg["exporting"]["onnx_optimize"]

        # A policy that rebuilds its observation history in-graph checks that layout against the
        # live observation manager before export, so a wrong flatten layout fails here (with the
        # live ground truth available) instead of silently on hardware.
        inner_policy = getattr(self._exported_policy, "_policy", None)
        if inner_policy is not None and hasattr(inner_policy, "verify_history_layout"):
            inner_policy.verify_history_layout(self._env)

        self._exported_policy.export_policy(
            sample_input_dict=sample_inputs,
            sample_output_dict=sample_outputs,
            export_path_root=export_path_root,
            onnx=use_onnx,
            onnx_optimize=onnx_optimize,
        )
        input_names = list(sample_inputs.keys())
        if use_onnx:
            pruned = deploy.prune_unused_graph_inputs(export_path_root / ONNX_POLICY_FILE_NAME)
            if pruned:
                omni.log.info(f"Dropped policy.onnx inputs the policy never reads: {pruned}")
            input_names = [name for name in input_names if name not in pruned]

        self._save_policy_settings(
            export_path_root,
            input_names,
            list(sample_outputs.keys()),
        )

        self._save_metadata((export_path_root / POLICY_METADATA_FILE_NAME).resolve())
        self._validate_bundle(export_path_root)

        print(f"""
                Exported policy can be found in: {export_path_root.parent}
                Exported policy folder name: {export_path_root.name}
                Exported policy folder full path: {export_path_root}
              """)
        return export_path_root

    def terminate(self):
        self._manual_reset.close()
        self._env.close()

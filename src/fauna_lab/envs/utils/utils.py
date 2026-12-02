# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import json
import math
import random
import re
from pathlib import Path

from fauna_lab.envs import paths
from fauna_lab.envs.managers.utils import load_params_yaml


# isaaclab.utils eagerly imports pxr (USD), which is only available inside the
# Isaac Sim runtime (after AppLauncher init), so this module cannot bind
# isaaclab.utils.math at import time: pure-Python consumers (tests, CLI tools)
# never start the runtime, and an entrypoint may import this module *before*
# AppLauncher to read its config. A guarded import evaluated at that point caches
# the failure for the rest of the process, leaving the helpers below permanently
# broken even once the runtime is up. Resolve on first use instead, so the same
# call sites work either side of AppLauncher.
# See: https://github.com/isaac-sim/IsaacLab/issues/4600
class _LazyMathUtils:
    """``isaaclab.utils.math``, imported on first attribute access."""

    _module = None

    def __getattr__(self, name: str):
        if _LazyMathUtils._module is None:
            import isaaclab.utils.math as resolved  # noqa: PLC0415

            _LazyMathUtils._module = resolved
        return getattr(_LazyMathUtils._module, name)


math_utils = _LazyMathUtils()


def wxyz_to_xyzw(quat):
    """Convert a (w, x, y, z) quaternion to Lab v3's (x, y, z, w) convention.

    Yaml configs still express quaternions as WXYZ (the Lab v2 / Isaac Sim 5.x convention).
    Lab v3 / Isaac Sim 6.0 switched ``InitialStateCfg.rot`` to XYZW. Apply this at the seam
    where we hand a yaml-sourced quaternion to Lab.
    """
    w, x, y, z = quat[0], quat[1], quat[2], quat[3]
    if isinstance(quat, list):
        return [x, y, z, w]
    return (x, y, z, w)


_ROBOT_LINK_FILTER = re.compile(r"^\{ENV_REGEX_NS\}/Robot/(\w+)$")


def drop_robot_contact_filters_missing_from_usd(scene_cfg, usd_path: str) -> dict[str, list[str]]:
    """Drop contact-sensor filters naming a robot link that ``usd_path`` does not have.

    Env cfgs name filter links for the robot USD they were written against, and a YAML
    ``usd_path`` can swap in a robot whose links differ (e.g. one ``hip_link`` for the
    ``hip_yaw_link`` / ``hip_roll_link`` pair). Isaac Lab 3's PhysX contact view rejects a
    filter pattern that matches no body, so those filters are removed here; the rest of the
    sensor's filters still apply. Returns ``{sensor: [dropped filters]}``.
    """
    from isaaclab.sensors import ContactSensorCfg  # noqa: PLC0415

    from fauna_lab.envs.configs.core.scenes.usd_utils import rigid_body_names_in_usd  # noqa: PLC0415

    sensors = {
        name: cfg
        for name, cfg in vars(scene_cfg).items()
        if isinstance(cfg, ContactSensorCfg) and cfg.filter_prim_paths_expr
    }
    if not any(_ROBOT_LINK_FILTER.match(f) for cfg in sensors.values() for f in cfg.filter_prim_paths_expr):
        return {}

    bodies = rigid_body_names_in_usd(usd_path)
    dropped: dict[str, list[str]] = {}
    for name, cfg in sensors.items():
        missing = [
            f for f in cfg.filter_prim_paths_expr if (m := _ROBOT_LINK_FILTER.match(f)) and m.group(1) not in bodies
        ]
        if not missing:
            continue
        kept = [f for f in cfg.filter_prim_paths_expr if f not in missing]
        if not kept:
            raise ValueError(f"Contact sensor '{name}': none of its filter links exist in robot USD {usd_path}.")
        cfg.filter_prim_paths_expr = kept
        dropped[name] = missing
        print(f"[WARN] Contact sensor '{name}': robot USD {usd_path} has no {missing}; filtering on {kept} only.")
    return dropped


PHYSX_BUFFERS_PER_ENV = {
    "gpu_max_rigid_patch_count": 80,
    "gpu_collision_stack_size": 16 * 1024,
}
"""Per-env size of the PhysX GPU buffers that fill up with num_envs: contact patches, collision-stack bytes."""


def size_physx_buffers(env_cfg) -> None:
    """Size the PhysX buffers that fill up with num_envs, keeping a larger value the env class set.

    PhysX drops contacts when one overflows. Training the stairs envs at 8192 envs, PhysX peaked at
    35 contact patches and 5.9 KB of collision stack per env, under half these sizes. Isaac Lab's
    defaults for the other buffers kept at least 5x headroom there, and the heap grows on demand.
    Newton's budgets are ``njmax`` / ``nconmax``, so a Newton physics cfg is left as it is.
    """
    from fauna_lab.envs.physics_backend import is_newton_physics  # noqa: PLC0415

    physx = env_cfg.sim.physics
    if is_newton_physics(physx):
        return
    for name, per_env in PHYSX_BUFFERS_PER_ENV.items():
        setattr(physx, name, max(getattr(physx, name), per_env * env_cfg.scene.num_envs))


# Extra steps, run in order: ``fn(exp_cfg, env_cfg, eval_mode)``. Code that adds config keys registers
# the step that applies them. ``ENV_BUILD_MODIFIERS`` run at the end of modify_env_from_config's own
# steps (robot USD, spawn pose, terrain); ``ENV_CFG_MODIFIERS`` at the end of
# apply_env_overrides_from_config.
ENV_BUILD_MODIFIERS: list = []
ENV_CFG_MODIFIERS: list = []

# ``hook(events_cfg, name) -> bool`` for each ``environment.disable_events`` entry: True when the hook
# removed the term itself (a term that only works together with others removes them all, or raises).
EVENT_DISABLE_HOOKS: list = []


def register_env_cfg_modifier(modifier, *, build: bool = False) -> None:
    (ENV_BUILD_MODIFIERS if build else ENV_CFG_MODIFIERS).append(modifier)


def modify_env_from_config(exp_cfg, env_cfg, eval_mode=False):
    """
    Function which helps with modifying the hardcoded env configs using
    the parameters from the yaml file.

    Supports both single-robot mode (environment.robot) and multi-robot mode (robots array).
    In multi-robot mode, uses the first robot's config for initial env setup.
    """
    environment = exp_cfg.get("environment", {})
    robots_list = exp_cfg.get("robots")
    # multi-robot mode: use the first robot's config for base env setup
    robot_configs = robots_list[0] if robots_list and len(robots_list) > 0 else exp_cfg["environment"]["robot"]

    if robot_configs and robot_configs.get("usd_path"):
        # Resolved through the registered path schemes (see fauna_lab.envs.paths).
        env_cfg.scene.robot.spawn = env_cfg.scene.robot.spawn.replace(
            usd_path=paths.resolve_usd(robot_configs["usd_path"])  # Might crash for Unitree Go2
        )
        drop_robot_contact_filters_missing_from_usd(env_cfg.scene, env_cfg.scene.robot.spawn.usd_path)

    if robot_configs and robot_configs.get("root_pos") and robot_configs.get("root_orient"):
        env_cfg.scene.robot.init_state = env_cfg.scene.robot.init_state.replace(
            pos=robot_configs["root_pos"],
            # Yaml ``root_orient`` is WXYZ; Lab v3's InitialStateCfg.rot is XYZW.
            rot=wxyz_to_xyzw(robot_configs["root_orient"]),
        )

    # Set reset event pose_range to (0, 0) so reset returns to init_state position.
    # Note: reset_root_state_uniform ADDS pose_range to default_root_state (init_state.pos),
    # so setting pose_range to init_state values would double the offset.
    # start_pose_range sets the reset's own offsets instead (added to root_pos), so an N-episode
    # eval with root_pos set is not N repeats of one spawn.
    if hasattr(env_cfg, "events") and hasattr(env_cfg.events, "reset_base") and env_cfg.events.reset_base is not None:
        root_pos = robot_configs.get("root_pos") if robot_configs else None
        start_pose_range = robot_configs.get("start_pose_range") if robot_configs else None
        if start_pose_range:
            for axis, bounds in start_pose_range.items():
                env_cfg.events.reset_base.params["pose_range"][axis] = tuple(bounds)
        elif root_pos:
            env_cfg.events.reset_base.params["pose_range"]["x"] = (0.0, 0.0)
            env_cfg.events.reset_base.params["pose_range"]["y"] = (0.0, 0.0)

    terrain_type = environment.get("terrain_type")
    if terrain_type is not None:
        from fauna_lab.envs.configs.terrains.terrains import get_terrain_generator

        if hasattr(env_cfg.scene, "terrain"):
            new_generator = get_terrain_generator(terrain_type=terrain_type)
            # preserve any previously set curriculum flag
            if (
                hasattr(env_cfg.scene.terrain, "terrain_generator")
                and env_cfg.scene.terrain.terrain_generator is not None
            ):
                new_generator.curriculum = env_cfg.scene.terrain.terrain_generator.curriculum
            env_cfg.scene.terrain.terrain_generator = new_generator
        else:
            raise AttributeError(
                f"terrain_type '{terrain_type}' was specified in config, but "
                "env_cfg.scene does not have a 'terrain' attribute. The environment "
                "configuration must support terrain settings to use this feature."
            )

    terrain_curriculum = environment.get("terrain_curriculum")
    if (
        terrain_curriculum is not None
        and hasattr(env_cfg.scene, "terrain")
        and hasattr(env_cfg.scene.terrain, "terrain_generator")
        and env_cfg.scene.terrain.terrain_generator is not None
    ):
        env_cfg.scene.terrain.terrain_generator.curriculum = terrain_curriculum

    for modifier in ENV_BUILD_MODIFIERS:
        modifier(exp_cfg, env_cfg, eval_mode)

    return apply_env_overrides_from_config(exp_cfg, env_cfg, eval_mode=eval_mode)


def apply_env_overrides_from_config(exp_cfg, env_cfg, eval_mode=False, default_seed=None):
    """The part of :func:`modify_env_from_config` that does not depend on how the env was built.

    :func:`modify_env_from_config` ends by calling this; a caller that composes its own
    ``env_cfg`` (robot USD, root pose and terrain already set) calls it directly.

    Args:
        exp_cfg: the experiment config.
        env_cfg: the env config, mutated in place.
        eval_mode: apply the inference-time block (perturbation events off, current cap).
        default_seed: seed used when ``environment.seed`` is unset or null; ``None`` draws one.

    Returns:
        ``env_cfg``.
    """
    environment = exp_cfg.get("environment", {})
    inference = exp_cfg.get("inference", {})

    if environment.get("n_history") is not None:
        env_cfg.n_history = environment["n_history"]

    # Ablation switch: drop named event terms (e.g. push_robot) without editing the env cfg.
    for name in environment.get("disable_events") or []:
        if getattr(env_cfg.events, name, None) is None:
            raise ValueError(f"disable_events: no event term '{name}' on {type(env_cfg.events).__name__}")
        if not any(hook(env_cfg.events, name) for hook in EVENT_DISABLE_HOOKS):
            setattr(env_cfg.events, name, None)

    if environment.get("custom_actuators"):
        env_cfg.scene.robot.actuators = load_actuators_from_yaml(config=exp_cfg)

    if environment.get("actuator_overrides"):
        apply_actuator_overrides(env_cfg.scene.robot, environment["actuator_overrides"])

    if environment.get("seed") is not None:
        env_cfg.seed = environment["seed"]
    elif default_seed is not None:
        env_cfg.seed = default_seed
    else:
        env_cfg.seed = random.randint(0, 2**31 - 1)
        print(f"No seed provided, using random seed: {env_cfg.seed}")
    print(f"[INFO] Using environment seed: {env_cfg.seed}")

    if eval_mode:
        # eval: disable external perturbation events
        if hasattr(env_cfg.events, "push_robot"):
            env_cfg.events.push_robot = None
        if hasattr(env_cfg.events, "add_base_mass"):
            env_cfg.events.add_base_mass = None

        max_total_current = inference.get("max_total_current")
        if hasattr(env_cfg.scene.robot, "max_total_current") and max_total_current is not None:
            # When warn_max_current is enabled, disable current limiting in the articulation
            # by using a very large value, so that warnings can be printed instead
            if inference.get("warn_max_current", False):
                env_cfg.scene.robot.max_total_current = 1e9
                # The warning reads data.current, which a disabled limit alone stops maintaining.
                env_cfg.scene.robot.track_current = True
            else:
                env_cfg.scene.robot.max_total_current = max_total_current

    for modifier in ENV_CFG_MODIFIERS:
        modifier(exp_cfg, env_cfg, eval_mode)

    return env_cfg


def modify_env_viewer_for_video(env_cfg, video_cfg: dict):
    """Lock the viewer camera onto a scene asset for 3rd-person video capture.

    No-op when ``env_cfg`` has no ``viewer`` attribute. Camera placement comes
    from the ``inference_video`` config so reframing doesn't require a code edit.
    """
    if not hasattr(env_cfg, "viewer"):
        return env_cfg
    env_cfg.viewer.origin_type = "asset_root"
    env_cfg.viewer.asset_name = video_cfg["camera_asset"]
    env_cfg.viewer.eye = tuple(video_cfg["camera_eye"])
    env_cfg.viewer.lookat = tuple(video_cfg["camera_lookat"])
    return env_cfg


def modify_terrain_generator(env_cfg, terrain_cfg: dict | None = None):
    if env_cfg.scene.terrain.terrain_generator is not None:
        # Isaac Lab gives env `i` tile `i`'s origin, so a grid that disagrees with
        # num_envs stacks robots or parks env 0 far off-origin. Opt-in: unset
        # configs keep their own rows/cols (may encode curriculum, not env slots).
        if terrain_cfg.get("one_tile_per_env"):  # type: ignore
            num_envs = int(env_cfg.scene.num_envs)
            num_rows = math.ceil(math.sqrt(num_envs))
            num_cols = math.ceil(num_envs / num_rows)
            env_cfg.scene.terrain.terrain_generator.num_rows = num_rows
            env_cfg.scene.terrain.terrain_generator.num_cols = num_cols
        else:
            if terrain_cfg["num_rows"] is not None:  # type: ignore
                env_cfg.scene.terrain.terrain_generator.num_rows = terrain_cfg["num_rows"]  # type: ignore
            if terrain_cfg["num_cols"] is not None:  # type: ignore
                env_cfg.scene.terrain.terrain_generator.num_cols = terrain_cfg["num_cols"]  # type: ignore
        # YAML wins; else fall back to the play cfg's defaults (getattr -> None/False
        # for non-play envs, so they're untouched). Set here rather than on the
        # generator, which modify_env_from_config rebuilds from terrain_type.
        difficulty_range = terrain_cfg.get("difficulty_range")  # type: ignore
        if difficulty_range is None:
            difficulty_range = getattr(env_cfg, "play_difficulty_range", None)
        if difficulty_range is not None:
            env_cfg.scene.terrain.terrain_generator.difficulty_range = tuple(difficulty_range)

        # Anchor each ascending sub-terrain's lowest rendered row at z=0. No-op when lower==0.
        ground_lowest_row = terrain_cfg.get("ground_lowest_row")  # type: ignore
        if ground_lowest_row is None:
            ground_lowest_row = getattr(env_cfg, "play_ground_lowest_row", False)
        if ground_lowest_row:
            from fauna_lab.envs.configs.terrains.stairway_to_heaven import MeshAscendingStairsTerrainCfg

            generator = env_cfg.scene.terrain.terrain_generator
            lower = generator.difficulty_range[0]
            for sub_cfg in generator.sub_terrains.values():
                if isinstance(sub_cfg, MeshAscendingStairsTerrainCfg):
                    sub_cfg.base_row = min(int(lower * sub_cfg.num_rows), sub_cfg.num_rows - 1)
    return env_cfg


def modify_env_decimation(env_cfg, decimation, change_render_interval=False):
    """
    Function to modify the decimation value in the environment config.
    """
    if env_cfg.decimation % decimation != 0:
        raise ValueError(
            f"Specified logging decimation should be a factor of {env_cfg.decimation}!"  # noqa: E501
        )

    decimation_multiplier = env_cfg.decimation // decimation
    env_cfg.decimation = decimation

    # We usually don't change the rendering interval - it uses the old decimation value
    if change_render_interval:
        env_cfg.sim.render_interval = decimation

    if getattr(env_cfg.scene, "height_scanner", None):
        env_cfg.scene.height_scanner.update_period = env_cfg.decimation * env_cfg.sim.dt
    if getattr(env_cfg.scene, "left_foot_height_scanner", None):
        env_cfg.scene.left_foot_height_scanner.update_period = env_cfg.decimation * env_cfg.sim.dt
    if getattr(env_cfg.scene, "right_foot_height_scanner", None):
        env_cfg.scene.right_foot_height_scanner.update_period = env_cfg.decimation * env_cfg.sim.dt

    # A scene may declare its IMU None, as it may its height scanners.
    if getattr(env_cfg.scene, "imu", None):
        env_cfg.scene.imu.update_period = env_cfg.decimation * env_cfg.sim.dt

    return env_cfg, decimation_multiplier


def get_teleop_joint_names(env):
    if "joint_pos" in env.unwrapped.action_manager._terms:
        joint_pos_action_term = env.unwrapped.action_manager.get_term("joint_pos")
        if hasattr(joint_pos_action_term, "_teleop_joint_names"):
            return [item.replace("joint_dof_", "") for item in joint_pos_action_term._teleop_joint_names]
        else:
            return []
    return []


def save_json_data(path, data):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, separators=(",", ": "))


def apply_actuator_overrides(robot_cfg, overrides: dict[str, dict[str, float]]) -> None:
    """Patch per-joint motor limits on a robot articulation config.

    Every overridden joint is split into its own actuator entry so that
    sibling joints in the same actuator group are never silently modified.

    The ``torque_constant``, ``winding_resistance``, and ``bus_voltage`` are
    intentionally untouched -- the DC-motor sim still uses the actuator's
    static electrical model.
    """
    OVERRIDE_KEYS = ("effort_limit", "saturation_effort", "velocity_limit")

    actuators = robot_cfg.actuators

    # Build joint -> actuator key index, matching the regex semantics used by IsaacLab.
    def matches(joint: str, expr: list[str]) -> bool:
        return any(re.fullmatch(pat, joint) for pat in expr)

    # Group joints by which existing actuator entry covers them.
    actuator_to_joints: dict[str, list[str]] = {k: [] for k in actuators}
    unmatched: list[str] = []
    for joint in overrides:
        owner = next((k for k, a in actuators.items() if matches(joint, a.joint_names_expr)), None)
        if owner is None:
            unmatched.append(joint)
            continue
        actuator_to_joints[owner].append(joint)

    if unmatched:
        raise ValueError(f"actuator_overrides reference joints not matched by any actuator: {unmatched}")

    for actuator_key, joints in actuator_to_joints.items():
        if not joints:
            continue
        actuator = actuators[actuator_key]
        # Split: create one new actuator per overridden joint.
        for j in joints:
            new_actuator = copy.deepcopy(actuator)
            new_actuator.joint_names_expr = [j]
            for k in OVERRIDE_KEYS:
                v = overrides[j].get(k)
                if v is not None:
                    setattr(new_actuator, k, v)
            actuators[f"{actuator_key}__{j}"] = new_actuator
        # Replace regex patterns that matched overridden joints with the
        # remaining (non-overridden) literal joint names so siblings aren't orphaned.
        all_joint_names = [k for k in robot_cfg.init_state.joint_pos if not any(c in k for c in ".*+?[](){}|^$\\")]
        new_exprs: list[str] = []
        for expr in actuator.joint_names_expr:
            if any(re.fullmatch(expr, j) for j in joints):
                remaining = [j for j in all_joint_names if re.fullmatch(expr, j) and j not in joints]
                new_exprs.extend(remaining)
            else:
                new_exprs.append(expr)
        actuator.joint_names_expr = new_exprs
        if not actuator.joint_names_expr:
            actuators.pop(actuator_key)


def load_actuators_from_yaml(config):
    """Returns actuator profile from env.yaml in trained policy for inference"""
    from fauna_lab.envs.actuators import DelayedDCMotorCfg

    # the env_cfg saved at training time carries the actuator data
    log_path = str(config["experiment"]["log_path"])
    tail = (
        config["experiment"]["group"],
        config["inference"]["run_name"],
        "params",
        "env.yaml",
    )
    if "://" in log_path:
        # A URI log_path must be joined as a STRING: Path() collapses "scheme://" to "scheme:/"
        # and .resolve() then anchors that under cwd. resolve_file hands back a real
        # filesystem path for the single object.
        env_cfg_path = paths.resolve_file("/".join((log_path.rstrip("/"), *tail)))
    else:
        env_cfg_path = Path(log_path, *tail).resolve()

    with open(env_cfg_path) as file:
        env_cfg = load_params_yaml(file)

    actuators_section = env_cfg["scene"]["robot"]["actuators"]

    cfg_dict: dict[str, DelayedDCMotorCfg] = {}

    for motor_name, motor_params in actuators_section.items():
        params = dict(motor_params)

        # "class_type" is just metadata -- pop it
        params.pop("class_type")
        cfg = DelayedDCMotorCfg(**params)

        cfg_dict[motor_name] = cfg
    print(cfg_dict)
    return cfg_dict

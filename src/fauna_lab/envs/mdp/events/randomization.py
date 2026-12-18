# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Portions adapted from Isaac Lab (https://github.com/isaac-sim/IsaacLab):
# the randomize_rigid_body_mass / randomize_rigid_body_com events.
# Copyright (c) 2022-2025, The Isaac Lab Project Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Randomization event helpers."""

from typing import Literal  # noqa: UP035

import isaaclab.utils.math as math_utils  # type: ignore
import torch
from isaaclab.assets import RigidObject  # type: ignore
from isaaclab.assets.articulation.base_articulation import BaseArticulation  # type: ignore
from isaaclab.envs import ManagerBasedEnv  # type: ignore
from isaaclab.envs.mdp.events import _randomize_prop_by_op  # type: ignore
from isaaclab.managers import SceneEntityCfg  # type: ignore

from fauna_lab.envs.physics_backend import active_physics_backend
from fauna_lab.envs.utils.device_constants import device_constant


def randomize_default_joint_pos(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    joint_pos_distribution_params: tuple[float, float],
    operation: Literal["add", "scale", "abs"],
    distribution: Literal["uniform", "log_uniform", "gaussian"] = "uniform",
):
    """Randomize the default joint positions by adding, scaling, or setting random
    values.

    This function randomizes the default joint positions of the robot for each
    environment. It samples random values from the given distribution and modifies
    the joint positions based on the specified operation.

    .. tip::
        This function is best used during the environment initialization phase.
    """
    robot: RigidObject | BaseArticulation = env.scene[asset_cfg.name]

    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=env.device)

    if asset_cfg.joint_ids == slice(None):
        joint_ids = torch.arange(robot.num_joints, dtype=torch.int, device=env.device)
    else:
        joint_ids = torch.as_tensor(asset_cfg.joint_ids, dtype=torch.int, device=env.device)

    # Make a copy of the default joint_pos. Lab v3 may return a wp.array-backed
    # ProxyArray for default_joint_pos; coerce to torch so .device works downstream
    # and so the in-place edits below are consistent across backends.
    djp = robot.data.default_joint_pos
    if hasattr(djp, "torch"):
        djp = djp.torch
    if not hasattr(env, "default_joint_pos"):
        joint_pos = djp
        env.default_joint_pos = joint_pos.clone()
    else:
        joint_pos = djp.clone()
        joint_pos[env_ids[:, None], joint_ids] = env.default_joint_pos[env_ids[:, None], joint_ids].clone()

    joint_pos = _randomize_prop_by_op(
        joint_pos,
        joint_pos_distribution_params,
        env_ids,
        joint_ids,
        operation=operation,
        distribution=distribution,
    )

    # Change the asset default pose to influence observations. Lab v3's
    # default_joint_pos setter rejects writes once the data is primed, so write
    # through the zero-copy torch view instead.
    if joint_pos is not djp:
        djp.copy_(joint_pos)

    # Change the action term offset to influence actions
    for term in env.action_manager._terms.values():
        if hasattr(term, "_offset"):
            ids = term._joint_ids
            if isinstance(ids, (list, tuple)):
                ids = device_constant(ids, joint_pos.device)
            term._offset = joint_pos[..., ids].clone()


def randomize_rigid_body_com(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    com_range: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg,
    recompute_inertia: bool = False,
):
    """Randomize center of mass (CoM) of bodies; optionally recompute inertia.

    Args:
        env: the ManagerBasedEnv
        env_ids: which envs to modify (None = all)
        com_range: dict with ("x","y","z")→(min,max)
        asset_cfg: asset identifier + body_ids slice or list
        recompute_inertia: if True, update inertia tensors via parallel‐axis theorem
    """
    asset = env.scene[asset_cfg.name]  # Articulation or RigidObject
    env_ids = torch.arange(env.scene.num_envs, device="cpu") if env_ids is None else env_ids.cpu()
    if asset_cfg.body_ids == slice(None):
        body_ids = torch.arange(asset.num_bodies, device="cpu", dtype=torch.int)
    else:
        body_ids = torch.as_tensor(asset_cfg.body_ids, device="cpu", dtype=torch.int)

    ranges = torch.tensor([com_range.get(k, (0.0, 0.0)) for k in ("x", "y", "z")], device="cpu")
    # shape: (N_env, N_body, 3)
    rand_offsets = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), len(body_ids), 3), device="cpu")

    # --- read & clone default Coms & Inertias & Masses ---
    # set_coms_index takes the body-frame CoM pose (position + xyzw quaternion,
    # (num_envs, num_bodies, 7)) on PhysX and the CoM position (num_envs, num_bodies, 3)
    # on Newton. body_inertia is (num_envs, num_bodies, 9) on both.
    physx = active_physics_backend() == "physx"
    coms_proxy = asset.data.body_com_pose_b if physx else asset.data.body_com_pos_b
    coms = coms_proxy.torch.clone() if hasattr(coms_proxy, "torch") else coms_proxy.clone()
    device = coms.device
    default_coms = coms.clone()
    default_mass = asset.data.default_mass.to(device)  # (num_envs, num_bodies)
    default_inertia = asset.data.default_inertia.to(device)  # (num_envs, num_bodies, 9)
    rand_offsets = rand_offsets.to(device)
    env_ids_dev = env_ids.to(device)
    body_ids_dev = body_ids.to(device)

    # --- apply COM randomization ---
    coms[env_ids_dev[:, None], body_ids_dev, :3] += rand_offsets
    # set_coms_index accepts partial data: (len(env_ids), len(body_ids), 7 or 3).
    coms_partial = coms[env_ids_dev[:, None], body_ids_dev].contiguous().to(torch.float32)
    asset.set_coms_index(
        coms=coms_partial,
        body_ids=body_ids_dev.to(torch.int32),
        env_ids=env_ids_dev.to(torch.int32),
    )

    if recompute_inertia:
        inertia_proxy = asset.data.body_inertia
        inertias = inertia_proxy.torch.clone() if hasattr(inertia_proxy, "torch") else inertia_proxy.clone()

        if isinstance(asset, BaseArticulation):
            num_envs, num_bodies = len(env_ids), len(body_ids)
            # flatten batch × bodies → M = N_e*N_b
            offsets = (
                coms[env_ids_dev[:, None], body_ids_dev, :3] - default_coms[env_ids_dev[:, None], body_ids_dev, :3]
            ).view(-1, 3)
            m = default_mass[env_ids_dev[:, None], body_ids_dev].view(-1)
            I0 = default_inertia[env_ids_dev[:, None], body_ids_dev].view(-1, 3, 3)

            # parallel‐axis term: m*(||d||^2·I3 – d⊗d)
            d2 = (offsets**2).sum(dim=1)
            I3 = torch.eye(3, device=offsets.device)
            inertia_parallel_axis = m[:, None, None] * (
                d2[:, None, None] * I3 - offsets[:, :, None] * offsets[:, None, :]
            )
            inertia_new = I0 + inertia_parallel_axis  # (M,3,3)
            flat = inertia_new.view(num_envs, num_bodies, 9)

            inertias[env_ids_dev[:, None], body_ids_dev] = flat

        else:
            # single‐body rigid object
            offsets = coms[env_ids_dev, :3] - default_coms[env_ids_dev, :3]
            m = default_mass[env_ids_dev]
            I0 = default_inertia[env_ids_dev].view(-1, 3, 3)

            d2 = (offsets**2).sum(dim=1)
            I3 = torch.eye(3, device=offsets.device)
            inertia_parallel_axis = m[:, None, None] * (
                d2[:, None, None] * I3 - offsets[:, :, None] * offsets[:, None, :]
            )
            inertia_new = I0 + inertia_parallel_axis
            inertias[env_ids_dev] = inertia_new.view(-1, 9)

        inertias_partial = inertias[env_ids_dev[:, None], body_ids_dev].contiguous().to(torch.float32)
        asset.set_inertias_index(
            inertias=inertias_partial,
            body_ids=body_ids_dev.to(torch.int32),
            env_ids=env_ids_dev.to(torch.int32),
        )

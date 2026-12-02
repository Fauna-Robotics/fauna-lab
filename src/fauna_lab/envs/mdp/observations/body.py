# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Body state observations: heading-invariant frame, masses, and relative pose."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg

from fauna_lab.envs.mdp.observations.common import ROBOT

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def _physical_body_masses(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    # Newton: per-body mass is exposed on data as a ProxyArray (.torch).
    # Shape is (num_envs, num_bodies). PhysX path used root_physx_view.get_masses().
    body_mass = env.scene[asset_cfg.name].data.body_mass
    if hasattr(body_mass, "torch"):
        body_mass = body_mass.torch
    all_masses = body_mass.to(env.device)
    # Filter out near-zero-mass reference-frame bodies (e.g. imu_link, heel_link)
    # that exist in some USDs as measurement points but aren't physical bodies.
    keep_mask = all_masses[0] > 0.002
    if keep_mask.sum() < all_masses.shape[1]:
        return all_masses[:, keep_mask]
    return all_masses


def masses(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = ROBOT, use_default_masses: bool = True):
    """Per-body masses of the asset.

    With ``use_default_masses`` the term returns a copy taken on its first call, which the
    observation manager makes before startup events run, so mass randomisation never reaches
    it, as with Isaac Lab 2.3.2's ``get_masses()`` copy. Without it the term returns the live
    Lab 3 view, which follows mass randomisation.
    """
    if use_default_masses:
        if not hasattr(env, "articulation_default_masses"):
            env.articulation_default_masses = _physical_body_masses(env, asset_cfg).clone()
        return env.articulation_default_masses
    if not hasattr(env, "articulation_masses"):
        env.articulation_masses = _physical_body_masses(env, asset_cfg)
    return env.articulation_masses

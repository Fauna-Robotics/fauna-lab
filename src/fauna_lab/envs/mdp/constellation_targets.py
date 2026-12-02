# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Sequence

import torch  # type: ignore
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg


def _get_commanded_target_pose(env, asset_cfg: SceneEntityCfg, joint_ids: Sequence[int]) -> torch.Tensor:
    """Return per-env target pose using the command when available."""
    if hasattr(env, "target_pose_command"):
        cmd = env.target_pose_command
        if cmd.ndim == 2:
            return cmd[:, joint_ids]
    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.default_joint_pos[:, joint_ids]

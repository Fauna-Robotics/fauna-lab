# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""An IMU on a rigid body, mounted at the frame of a prim in the spawned robot USD."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils  # type: ignore
from isaaclab.sensors import Imu  # type: ignore

if TYPE_CHECKING:
    from .link_frame_imu_cfg import LinkFrameImuCfg


def mount_offset_from_stage(prim_path: str, frame_names: Sequence[str]) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """``(pos, rot_xyzw)`` of the IMU frame prim in each body matching ``prim_path``, rounded to 4 places.

    The frame prim is the first of ``frame_names`` found near the body. Every matching body
    must give the same pose.
    """
    # The scene cfgs import this package, so the configs package is imported here, at use.
    from fauna_lab.envs.configs.core.scenes.usd_utils import frame_pose_in_body  # noqa: PLC0415

    bodies = sim_utils.find_matching_prims(prim_path)
    if not bodies:
        raise RuntimeError(f"IMU mount: no prim matches '{prim_path}'.")
    poses = set()
    for body in bodies:
        pose = frame_pose_in_body(body, frame_names)
        # 4 places drops float noise from the authored transforms (a 1e-8 w on a 180° yaw);
        # + 0.0 turns the -0.0 that rounding leaves into 0.0.
        poses.add(
            (
                tuple(round(x, 4) + 0.0 for x in pose["translation"]),
                tuple(round(x, 4) + 0.0 for x in pose["orientation"]),
            )
        )
    if len(poses) != 1:
        raise RuntimeError(f"IMU mount: the IMU frame differs across '{prim_path}': {sorted(poses)}.")
    return poses.pop()


class LinkFrameImu:
    """Creates an :class:`~isaaclab.sensors.Imu` whose ``cfg.offset`` is the IMU frame prim's pose in the body.

    The scene creates sensors after spawning the robot, so the offset is read from the USD
    the env actually spawned. It is written into the cfg the scene holds, so ``env.cfg`` and
    the sensor's own copy carry it. PhysX and Newton both apply ``cfg.offset`` in the
    ``cfg.prim_path`` body frame.
    """

    def __new__(cls, cfg: LinkFrameImuCfg) -> Imu:
        cfg.offset.pos, cfg.offset.rot = mount_offset_from_stage(cfg.prim_path, cfg.frame_prim_names)
        return Imu(cfg)

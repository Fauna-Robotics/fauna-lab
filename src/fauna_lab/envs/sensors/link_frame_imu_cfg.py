# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration for :class:`LinkFrameImu`."""

from __future__ import annotations

from isaaclab.sensors import ImuCfg  # type: ignore
from isaaclab.utils import configclass  # type: ignore

from .link_frame_imu import LinkFrameImu


@configclass
class LinkFrameImuCfg(ImuCfg):
    """An :class:`~isaaclab.sensors.ImuCfg` whose offset is read from the stage when the sensor is created.

    ``prim_path`` names the rigid body the IMU rides on. Newton mounts sensors only on
    bodies, so a non-rigid frame such as ``imu_link`` is reached through ``offset``. Any
    ``offset`` set here is replaced by the IMU frame prim's pose in that body.
    """

    class_type: type = LinkFrameImu

    frame_prim_names: tuple[str, ...] = ("imu_link", "ref_imu_link")
    """Names the IMU frame prim may have, in order of preference; the v39-0 Sprout USDs call it ``ref_imu_link``.

    The prim must sit in the body's subtree or in its parent's.
    """

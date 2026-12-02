# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.markers.config import VisualizationMarkersCfg

CONSTELLATION_MARKER_CFG = VisualizationMarkersCfg(
    markers={
        "point": sim_utils.SphereCfg(
            radius=0.02,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
        ),
    },
)

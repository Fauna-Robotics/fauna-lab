# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Portions adapted from Isaac Lab (https://github.com/isaac-sim/IsaacLab):
# ManagerLiveVisualizer._set_debug_vis_impl.
# Copyright (c) 2022-2025, The Isaac Lab Project Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Live visualizer with meaningful series labels for observation/action plots."""

from __future__ import annotations

import logging
import weakref
from collections.abc import Sequence

import numpy
import omni.kit.app
import omni.ui
from isaaclab.ui.live_plots.manager_live_plots import ManagerLivePlots
from isaaclab.ui.widgets import ManagerLiveVisualizer
from isaaclab.ui.widgets.image_plot import ImagePlot
from isaaclab.ui.widgets.line_plot import LiveLinePlot

logger = logging.getLogger(__name__)


class LabeledManagerLiveVisualizer(ManagerLiveVisualizer):
    """ManagerLiveVisualizer that provides meaningful series labels.

    Extends the base visualizer to extract joint/body names from manager term
    configs and pass them as ``legends`` to each ``LiveLinePlot`` instead of the
    default "Series_N" labels.
    """

    def _set_debug_vis_impl(self, debug_vis: bool):
        if not hasattr(self, "_vis_frame"):
            raise RuntimeError("No frame set for debug visualization.")

        # The base callback reads each term's values through this collector, keyed by _term_visualizer_names.
        self._live_plots = ManagerLivePlots(
            manager_name=self.cfg.manager_name,
            manager=self._manager,
            term_names=self.term_names or None,
        )
        self._term_visualizers = []
        self._term_visualizer_names = []
        self._vis_frame.clear()

        if debug_vis:
            if not hasattr(self, "_debug_vis_handle") or self._debug_vis_handle is None:
                app_interface = omni.kit.app.get_app_interface()
                weak_self = weakref.proxy(self)
                self._debug_vis_handle = app_interface.get_post_update_event_stream().create_subscription_to_pop(
                    lambda event, obj=weak_self: obj._debug_vis_callback(event)
                )
        else:
            if self._debug_vis_handle is not None:
                self._debug_vis_handle.unsubscribe()
                self._debug_vis_handle = None
            self._vis_frame.visible = False
            return

        self._vis_frame.visible = True

        with self._vis_frame, omni.ui.VStack():
            for name, term in self._manager.get_active_iterable_terms(env_idx=self._env_idx):
                if name in self.term_names or len(self.term_names) == 0:
                    frame = omni.ui.CollapsableFrame(
                        name,
                        collapsed=False,
                        style={"border_color": 0xFF8A8777, "padding": 4},
                    )
                    with frame:
                        len_term_shape = len(numpy.array(term).shape)
                        if len_term_shape <= 2:
                            legends = self._resolve_legends(name, term)
                            plot = LiveLinePlot(
                                y_data=[[elem] for elem in term],
                                plot_height=150,
                                show_legend=True,
                                legends=legends,
                            )
                            self._term_visualizers.append(plot)
                            self._term_visualizer_names.append(name)
                        elif len_term_shape == 3:
                            image = ImagePlot(image=numpy.array(term), label=name)
                            self._term_visualizers.append(image)
                            self._term_visualizer_names.append(name)
                        else:
                            logger.warning(
                                f"ManagerLiveVisualizer: Term ({name}) is not a supported data type for visualization."
                            )
                    frame.collapsed = True

        self._debug_vis = debug_vis

    def _resolve_legends(self, term_name: str, term_data: Sequence[float]) -> list[str] | None:
        """Resolve meaningful labels for a visualization term.

        Resolution order:
        1. Explicit ``legends`` on a :class:`LabeledObsTermCfg`
        2. Auto-detect from observation manager (joint/body names)
        3. Auto-detect from action manager (joint names)
        4. ``None`` – caller falls back to default "Series_N"
        """
        num = len(term_data)

        labels = self._resolve_observation_legends(term_name, num)
        if labels is not None:
            return labels

        labels = self._resolve_action_legends(term_name, num)
        if labels is not None:
            return labels

        return None

    def _resolve_observation_legends(self, term_name: str, num_series: int) -> list[str] | None:
        if not hasattr(self._manager, "_group_obs_term_cfgs"):
            return None

        parts = term_name.split("-", 1)
        if len(parts) != 2:
            return None
        group_name, obs_term_name = parts

        if group_name not in self._manager._group_obs_term_cfgs:
            return None

        for cfg_name, cfg in zip(
            self._manager._group_obs_term_names[group_name],
            self._manager._group_obs_term_cfgs[group_name],
            strict=True,
        ):
            if cfg_name != obs_term_name:
                continue

            # 1. Explicit legends on the config (highest priority)
            if hasattr(cfg, "legends") and cfg.legends is not None and len(cfg.legends) == num_series:
                return list(cfg.legends)

            # 2. Auto-detect from asset_cfg
            asset_cfg = cfg.params.get("asset_cfg")
            if asset_cfg is not None:
                labels = self._labels_from_scene_entity_cfg(asset_cfg, num_series)
                if labels is not None:
                    return labels

            return None

        return None

    def _resolve_action_legends(self, term_name: str, num_series: int) -> list[str] | None:
        if not hasattr(self._manager, "_terms"):
            return None

        term = self._manager._terms.get(term_name)
        if term is None:
            return None

        if hasattr(term, "_joint_names") and term._joint_names is not None and len(term._joint_names) == num_series:
            return list(term._joint_names)

        return None

    def _labels_from_scene_entity_cfg(self, asset_cfg: object, num_series: int) -> list[str] | None:
        """Extract labels from a SceneEntityCfg, checking joint then body names."""
        joint_names = getattr(asset_cfg, "joint_names", None)
        if joint_names is not None and len(joint_names) == num_series:
            return list(joint_names)

        body_names = getattr(asset_cfg, "body_names", None)
        if body_names is not None and isinstance(body_names, list) and len(body_names) == num_series:
            return list(body_names)

        # fall back to names on the scene entity itself
        name = getattr(asset_cfg, "name", None)
        if name is None:
            return None

        try:
            entity = self._manager._env.scene[name]
        except (KeyError, AttributeError):
            return None

        entity_joint_names = getattr(entity, "joint_names", None)
        if entity_joint_names is not None and len(entity_joint_names) == num_series:
            return list(entity_joint_names)

        # map specific joint_ids to their names
        joint_ids = getattr(asset_cfg, "joint_ids", None)
        if (
            entity_joint_names is not None
            and joint_ids is not None
            and joint_ids != slice(None)
            and isinstance(joint_ids, list)
            and len(joint_ids) == num_series
        ):
            return [entity_joint_names[i] for i in joint_ids]

        entity_body_names = getattr(entity, "body_names", None)
        if entity_body_names is not None and len(entity_body_names) == num_series:
            return list(entity_body_names)

        return None

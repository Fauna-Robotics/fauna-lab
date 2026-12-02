# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hook for GCR-PPO: the env cfg's task/regularizer partition of its reward terms, one critic head per group."""

from dataclasses import MISSING

from isaaclab.utils import configclass  # type: ignore


@configclass
class GCRRewardGroupsCfg:
    """A task/regularizer partition of an environment's reward terms, for GCR-PPO."""

    groups: dict[str, list[str]] = MISSING
    """Component name -> the reward-term names it aggregates; every active term in exactly one."""

    task_components: list[str] = MISSING
    """Which ``groups`` keys are task objectives; the rest are regularizers."""

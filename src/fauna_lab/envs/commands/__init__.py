# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from fauna_lab.envs.headless import HEADLESS

if not HEADLESS:
    from fauna_lab.envs.commands.controllable import *  # noqa: F403

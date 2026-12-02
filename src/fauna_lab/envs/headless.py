# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single source of truth for headless mode.

The ``HEADLESS`` env var name is the public toggle (set it before any
``fauna_lab`` import). Entry-point scripts that accept ``--headless`` should
mirror the flag into the env var **before** importing ``fauna_lab`` so the
import-time guards in configs/commands see a consistent value.
"""

from __future__ import annotations

import os

HEADLESS: bool = bool(int(os.environ.get("HEADLESS", 0)))

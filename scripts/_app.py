# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Start Isaac Sim for a script, before anything that imports Isaac Lab or fauna_lab."""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

import yaml


def launch(parser: argparse.ArgumentParser):
    """Parse ``parser`` (plus the Isaac Lab app flags) and start the simulator.

    Returns ``(args, simulation_app)``.
    """
    from isaaclab.app import AppLauncher

    # Isaac Lab 3's AppLauncher reads headless from the HEADLESS env var and reserves the
    # ``headless`` dest without registering the flag, so --headless gets its own dest.
    parser.add_argument("--headless", action="store_true", dest="fauna_headless", help="Run without a viewport.")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    # Import-time guards in fauna_lab read HEADLESS too, so set it before importing it.
    if args.fauna_headless:
        os.environ["HEADLESS"] = "1"
    config = getattr(args, "config", None)
    if config and (load_config(config).get("inference_video") or {}).get("enabled"):
        # The recorder's camera renders through Replicator, which only the camera-enabled app loads.
        args.enable_cameras = True
    simulation_app = AppLauncher(args).app
    return args, simulation_app


def load_config(path: str) -> dict:
    with Path(path).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def run(main, simulation_app) -> None:
    """Call ``main``, exiting 1 if it raises."""
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)
    # Closing the app ends the process with status 0, so it is closed only after a success.
    if simulation_app.is_running():
        simulation_app.close()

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


def launch(parser: argparse.ArgumentParser, default_visualizer: list[str] | None = None):
    """Parse ``parser`` (plus the Isaac Lab app flags) and start the simulator.

    ``default_visualizer`` stands in for ``--viz`` when neither it nor ``--headless`` is passed.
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
    elif default_visualizer is not None and args.visualizer is None:
        args.visualizer = list(default_visualizer)
    config = getattr(args, "config", None)
    if config and (load_config(config).get("inference_video") or {}).get("enabled"):
        # The recorder's camera renders through Replicator, which only the camera-enabled app loads.
        args.enable_cameras = True
    # omni.kit.telemetry runs its startup tasks on background threads, which can segfault Kit
    # during startup (in getenv under XOpenDisplay, or in std::regex). NVIDIA's
    # skipDeferredStartup runs those tasks serially; telemetry stays on.
    args.kit_args = f"{args.kit_args or ''} --/exts/omni.kit.telemetry/skipDeferredStartup=true".strip()
    simulation_app = AppLauncher(args).app
    return args, simulation_app


def load_config(path: str) -> dict:
    with Path(path).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def run(main) -> None:
    """Call ``main``, then end the process: status 0 on success, 1 if it raises.

    The process ends with ``os._exit`` rather than ``simulation_app.close()``, which can hang
    after the work is done and can also turn a failure into status 0.
    """
    code = 0
    try:
        main()
    except SystemExit as e:
        if isinstance(e.code, int):
            code = e.code
        elif e.code is not None:
            print(e.code, file=sys.stderr)
            code = 1
    except BaseException:
        traceback.print_exc(file=sys.stderr)
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check exported policy bundles, or a custom policies folder, against what the robot accepts, without
the simulator.

    python -m fauna_lab.deploy <bundle or custom policies folder> [...]

A folder that holds ``state_machine.json`` is checked as a custom policies folder: the state machine
against its schema and rules, and every bundle it names. Any other folder is checked as one bundle.
Exits non-zero and lists every problem when the robot would refuse one.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from fauna_lab.deploy.bundle import BundleValidationError, validate_bundle
from fauna_lab.deploy.state_machine import STATE_MACHINE_FILE_NAME, validate_state_machine


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check policy bundles or custom policies folders for the robot.")
    parser.add_argument(
        "paths", nargs="+", type=Path, help="Exported bundle directories, or folders holding state_machine.json."
    )
    args = parser.parse_args(argv)

    failed = 0
    for path in args.paths:
        if path.is_file() and path.name == STATE_MACHINE_FILE_NAME:
            path = path.parent
        if (path / STATE_MACHINE_FILE_NAME).is_file():
            problems = validate_state_machine(path)
            if problems:
                failed += 1
                print(f"{path / STATE_MACHINE_FILE_NAME} would be refused by the robot:", file=sys.stderr)
                for problem in problems:
                    print(f"  - {problem}", file=sys.stderr)
            else:
                print(f"{path / STATE_MACHINE_FILE_NAME}: ok")
            continue
        try:
            validate_bundle(path)
        except BundleValidationError as e:
            failed += 1
            print(e, file=sys.stderr)
        else:
            print(f"{path}: ok")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

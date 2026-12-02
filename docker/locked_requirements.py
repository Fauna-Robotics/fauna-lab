# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Print the locked requirements (``uv export`` output on stdin) this interpreter does not have yet.

Isaac Sim's interpreter already carries torch, numpy and the rest of the simulator's stack, built
for it. Installing the lock's versions of those over them would replace the simulator's CUDA torch,
so only the packages fauna-lab adds are installed, at the versions in ``uv.lock``.
"""

import re
import sys
from importlib import metadata


def _normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


installed = {_normalize(dist.metadata["Name"]) for dist in metadata.distributions()}
for line in sys.stdin:
    requirement = line.strip()
    if not requirement or requirement.startswith(("#", "-")):
        continue
    name = re.split(r"[\s=<>!~;\[]", requirement, maxsplit=1)[0]
    if _normalize(name) not in installed:
        print(requirement)

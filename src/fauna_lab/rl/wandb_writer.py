# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Portions adapted from rsl_rl (https://github.com/leggedrobotics/rsl_rl):
# WandbLogWriter.__init__ and save_video.
# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""W&B log writer that works across wandb versions.

``rsl_rl.utils.WandbLogWriter`` constructs its run with
``wandb.Settings(start_method="thread")``. ``start_method`` was dropped from
``wandb.Settings`` in wandb 0.28, and its pydantic model forbids extra fields, so
that call raises ``ValidationError`` and W&B logging cannot start at all on
wandb >= 0.28 (0.24.0, which the Isaac Lab base bakes in, silently drops
training metrics, so the newer wandb is the one to run).

Only ``__init__`` is affected; every logging method on the upstream writer is
fine, so this subclass replaces the constructor and inherits the rest.
"""

from __future__ import annotations

import inspect
import os
from pathlib import Path

from rsl_rl.utils import WandbLogWriter
from torch.utils.tensorboard import SummaryWriter

try:
    import wandb
except ModuleNotFoundError:  # pragma: no cover - wandb is present in the training image
    wandb = None

FLUSH_SECS = 10


def _supported_settings() -> dict:
    """``start_method`` if the installed wandb still accepts it, else nothing.

    Kept rather than dropped outright because the setting is meaningful on the
    older wandb that some images still pin, where the default
    fork-based start can deadlock behind an already-initialised CUDA context.
    """
    try:
        fields = set(inspect.signature(wandb.Settings).parameters)
    except (TypeError, ValueError):
        fields = set()
    if not fields or "kwargs" in fields:
        # Pydantic models expose no useful signature; ask the model directly.
        fields = set(getattr(wandb.Settings, "model_fields", {}))
    return {"settings": wandb.Settings(start_method="thread")} if "start_method" in fields else {}


class FaunaWandbLogWriter(WandbLogWriter):
    """:class:`~rsl_rl.utils.WandbLogWriter` with a version-tolerant constructor, which never
    uploads source code, checkpoints or other files to W&B: checkpoints stay in the run
    directory, and W&B records them only as references to it. Training clips are logged as media."""

    def __init__(self, log_dir: str, project_name: str) -> None:
        if wandb is None:
            raise ModuleNotFoundError("wandb package is required to log to Weights and Biases.")
        # Skip WandbLogWriter.__init__ (the reason this class exists) and take the
        # SummaryWriter half of its MRO directly.
        SummaryWriter.__init__(self, log_dir, flush_secs=FLUSH_SECS)

        wandb.init(
            project=project_name,
            entity=os.environ.get("WANDB_USERNAME") or None,
            name=os.path.split(log_dir)[-1],
            config={"log_dir": log_dir},
            save_code=False,
            **_supported_settings(),
        )

    def save_model(self, model_path: str, it: int) -> None:
        """A no-op: the upstream writer uploads every checkpoint with ``wandb.save``."""

    def save_file(self, path: str) -> None:
        """A no-op: the upstream writer uploads the file with ``wandb.save``."""

    def save_video(self, video: Path, it: int) -> None:
        """Log ``video`` at step ``it``, captioned with its name, which for a training clip names its checkpoint."""
        wandb.log({"video": wandb.Video(str(video), caption=video.stem)}, step=it)

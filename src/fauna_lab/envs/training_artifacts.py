# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Handle to the artifacts that live next to a resume_path.

Several validation checks need to compare a training run's recorded config
against the currently-configured env. They all do the same path dance:

    Path(resume_path).parent / "params" / "env.yaml"   # or agent.yaml

This module centralizes that knowledge.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fauna_lab.envs.managers.utils import load_env_cfg_from_yaml

# Canonical on-disk layout for training artifacts. Imported by the loader
# below as well as by the train and inference launchers — keeping the constants
# in one place ensures readers and writers agree.
PARAMS_DIRECTORY = "params"
ENV_PARAMS_FILE_NAME = "env.yaml"
AGENT_PARAMS_FILE_NAME = "agent.yaml"


class TrainingArtifacts:
    """Lazy view over the params/ directory adjacent to a resume_path."""

    def __init__(self, resume_path: str) -> None:
        self._resume_path = resume_path
        self._params_dir = Path(resume_path).parent / PARAMS_DIRECTORY
        self._env_cfg: dict[str, Any] | None = None
        self._agent_cfg: dict[str, Any] | None = None

    @classmethod
    def from_resume_path(cls, resume_path: str) -> TrainingArtifacts:
        return cls(resume_path)

    @property
    def env_yaml_path(self) -> Path:
        return self._params_dir / ENV_PARAMS_FILE_NAME

    @property
    def agent_yaml_path(self) -> Path:
        return self._params_dir / AGENT_PARAMS_FILE_NAME

    @property
    def env_cfg(self) -> dict[str, Any]:
        """Loaded contents of params/env.yaml, cached."""
        if self._env_cfg is None:
            self._env_cfg = load_env_cfg_from_yaml(str(self.env_yaml_path))
        return self._env_cfg

    @property
    def agent_cfg(self) -> dict[str, Any]:
        """Loaded contents of params/agent.yaml, cached."""
        if self._agent_cfg is None:
            self._agent_cfg = load_env_cfg_from_yaml(str(self.agent_yaml_path))
        return self._agent_cfg

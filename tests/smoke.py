# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Train each shipped config briefly, then run, export and validate the result. Needs a GPU.

    python3 tests/smoke.py [--config configs/walk.yaml ...] [--log-dir /tmp/fauna-lab-smoke]

Each stage runs ``train.py`` / ``run.py`` / ``export.py`` in its own process, headless, with few
envs and one training iteration. Every config is exported into one custom policies folder, which is
validated with its ``state_machine.json``. Exits non-zero if any stage fails.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((ROOT / "configs").glob("*.yaml"))


def run(script: str, *args: str) -> bool:
    cmd = [sys.executable, str(ROOT / "scripts" / script), "--headless", *args]
    print("+", " ".join(cmd), flush=True)
    # Smoke runs log locally rather than to Weights & Biases.
    env = {**os.environ, "FAUNA_LOGGER": "tensorboard"}
    return subprocess.run(cmd, cwd=ROOT, env=env, check=False).returncode == 0


def smoke(config: Path, log_dir: Path) -> dict[str, bool]:
    cfg = yaml.safe_load(config.read_text())
    cfg["experiment"]["log_path"] = str(log_dir)
    smoke_config = log_dir / config.name
    smoke_config.write_text(yaml.safe_dump(cfg))

    results = {"train": run("train.py", "--config", str(smoke_config), "--num_envs", "16", "--max_iterations", "1")}
    checkpoints = sorted((log_dir / cfg["experiment"]["group"]).glob("*/model_*.pt"), key=lambda p: p.stat().st_mtime)
    if not results["train"]:
        return results
    results["checkpoint"] = bool(checkpoints)
    if not checkpoints:
        return results
    checkpoint = str(checkpoints[-1])
    results["run"] = run("run.py", "--config", str(smoke_config), "--load-model", checkpoint, "--max-steps", "10")
    custom_policies = log_dir / "custom_policies"
    results["export"] = run(
        "export.py",
        "--config",
        str(smoke_config),
        "--load-model",
        checkpoint,
        "--custom-policies",
        str(custom_policies),
    )
    if results["export"]:
        cmd = [sys.executable, "-m", "fauna_lab.deploy", str(custom_policies)]
        print("+", " ".join(cmd), flush=True)
        results["validate"] = subprocess.run(cmd, cwd=ROOT, check=False).returncode == 0
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, action="append", help="Default: every config in configs/.")
    parser.add_argument("--log-dir", type=Path, default=None, help="Default: a new temporary directory.")
    args = parser.parse_args()
    log_dir = (args.log_dir or Path(tempfile.mkdtemp(prefix="fauna-lab-smoke-"))).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)

    failed = []
    for config in args.config or CONFIGS:
        for stage, ok in smoke(config.resolve(), log_dir).items():
            print(f"{config.name} {stage}: {'ok' if ok else 'FAILED'}", flush=True)
            if not ok:
                failed.append(f"{config.name} {stage}")
    print(f"smoke: {len(failed)} failure(s){': ' + ', '.join(failed) if failed else ''}; logs in {log_dir}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

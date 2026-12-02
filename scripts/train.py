# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Train a policy from a YAML config.

python scripts/train.py --config configs/walk.yaml --headless
"""

import argparse

import yaml
from _app import launch, load_config, run

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--config", required=True, help="Path to the YAML config file.")
parser.add_argument("--run_name", default=None, help="Name of the run; the run dir is <timestamp>_<run_name>.")
parser.add_argument("--num_envs", type=int, default=None, help="Override training.num_envs.")
parser.add_argument("--max_iterations", type=int, default=None, help="Override training.num_iterations.")
parser.add_argument(
    "--override",
    action="append",
    default=[],
    metavar="KEY=VALUE",
    help="Override an env config attribute by dotted path; VALUE is parsed as YAML. Repeatable.",
)
args, simulation_app = launch(parser)

from fauna_lab.envs.launchers import TrainLauncher  # noqa: E402


def main() -> None:
    exp_cfg = load_config(args.config)
    if args.run_name is not None:
        exp_cfg["training"]["run_name"] = args.run_name
    if args.num_envs is not None:
        exp_cfg["training"]["num_envs"] = args.num_envs
    if args.max_iterations is not None:
        exp_cfg["training"]["num_iterations"] = args.max_iterations
    overrides = {}
    for item in args.override:
        key, _, value = item.partition("=")
        overrides[key] = yaml.safe_load(value)

    trainer = TrainLauncher(exp_cfg, env_cfg_overrides=overrides or None)
    trainer.launch_training_session()
    trainer.terminate()


if __name__ == "__main__":
    run(main, simulation_app)

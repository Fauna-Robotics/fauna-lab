# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a trained policy in simulation.

    python scripts/run.py --config configs/walk.yaml --load-model logs/sprout-walk/<run>/model_1000.pt

Without ``--load-model`` the latest checkpoint of ``inference.run_name`` under
``experiment.log_path/experiment.group`` is used. The Kit viewer opens unless ``--headless`` or
``--viz none`` is passed. Press P to pause and R to reset.
"""

import argparse

from _app import launch, load_config, run

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--config", required=True, help="Path to the YAML config file.")
parser.add_argument("--load-model", default=None, help="Path to a model_*.pt checkpoint.")
parser.add_argument("--run-name", default=None, help="Override inference.run_name.")
parser.add_argument("--max-steps", type=int, default=None, help="Stop after this many control steps.")
args, simulation_app = launch(parser, default_visualizer=["kit"])

import torch  # noqa: E402

from fauna_lab.envs.launchers import InferenceLauncher  # noqa: E402


def main() -> None:
    exp_cfg = load_config(args.config)
    if args.run_name is not None:
        exp_cfg["inference"]["run_name"] = args.run_name

    launcher = InferenceLauncher(exp_cfg, checkpoint_path=args.load_model)
    num_steps = launcher.num_inference_steps
    if args.max_steps is not None:
        num_steps = args.max_steps * launcher.decimation_multiplier

    step = 0
    while simulation_app.is_running() and step < num_steps:
        if launcher.physics_paused:
            launcher.render_only()
            continue
        if step % launcher.decimation_multiplier == 0:
            with torch.inference_mode():
                outputs = launcher.run_inference(launcher.get_measurements())
        launcher.step(outputs)
        launcher.reset_carry_on_done()
        # Current is computed during the physics step.
        if launcher.warn_max_current:
            launcher.check_and_warn_current_limit()
        step += 1

    launcher.terminate()
    print(f"run.py: stepped {step // launcher.decimation_multiplier} control steps", flush=True)


if __name__ == "__main__":
    run(main)

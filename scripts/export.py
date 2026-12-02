# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export a trained policy to ONNX, with the settings.json and metadata.json the deploy runtime reads.

    python scripts/export.py --config configs/walk.yaml --load-model logs/sprout-walk/<run>/model_1000.pt --headless

The bundle is written to ``exporting.export_path``, or by default to
``<log_path>/<group>/<run>/exported_ckpts/<config>-<timestamp>``. With ``--custom-policies DIR``, the
bundle is written to ``DIR/<mode>/`` instead and added as a mode of ``DIR/state_machine.json``, the
layout the robot's custom-motor-control service reads from ``/var/lib/fauna/custom_policies`` (see
``fauna_lab.deploy.state_machine``):

    python scripts/export.py --config configs/walk.yaml --load-model <ckpt> --headless \\
        --custom-policies logs/custom_policies --mode my_walk
"""

import argparse
from pathlib import Path

from _app import launch, load_config, run

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--config", required=True, help="Path to the YAML config file.")
parser.add_argument("--load-model", default=None, help="Path to a model_*.pt checkpoint.")
parser.add_argument("--run-name", default=None, help="Override inference.run_name.")
parser.add_argument("--export-path", default=None, help="Override exporting.export_path.")
parser.add_argument(
    "--custom-policies",
    default=None,
    help="Write the bundle to DIR/<mode>/ and add it to DIR/state_machine.json (created if missing).",
)
parser.add_argument("--mode", default=None, help="State machine mode name. Default: the config name.")
args, simulation_app = launch(parser)

import torch  # noqa: E402

from fauna_lab.deploy import state_machine  # noqa: E402
from fauna_lab.envs.launchers import InferenceLauncher  # noqa: E402


def main() -> None:
    exp_cfg = load_config(args.config)
    if args.run_name is not None:
        exp_cfg["inference"]["run_name"] = args.run_name
    mode_id = args.mode or state_machine.mode_id_for(args.config)
    if args.custom_policies is not None:
        if args.export_path is not None:
            raise SystemExit("--custom-policies sets the export path; drop --export-path")
        args.export_path = str(Path(args.custom_policies) / mode_id)
    if args.export_path is not None:
        exp_cfg.setdefault("exporting", {})["export_path"] = args.export_path

    launcher = InferenceLauncher(exp_cfg, checkpoint_path=args.load_model)
    # One inference step gives the sample inputs and outputs that name the ONNX graph's nodes.
    with torch.inference_mode():
        inputs = launcher.get_measurements()
        outputs = launcher.run_inference(inputs)
    bundle_dir = launcher.export_policy(inputs, outputs, default_name=Path(args.config).name)
    launcher.terminate()
    if args.custom_policies is not None:
        mode = state_machine.add_mode(args.custom_policies, mode_id, bundle_dir)
        path = Path(args.custom_policies) / state_machine.STATE_MACHINE_FILE_NAME
        print(f"{path}: mode {mode_id!r} -> {mode['policy']}")
        problems = state_machine.validate_state_machine(args.custom_policies)
        if problems:
            raise SystemExit(f"{path} would be refused by the robot:\n" + "\n".join(f"  - {p}" for p in problems))


if __name__ == "__main__":
    run(main, simulation_app)

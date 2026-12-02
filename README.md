# fauna-lab

![Sprout walking in simulation](assets/media/sprout-walk.gif)

Train, run and export reinforcement-learning locomotion policies for the Sprout robot in
[Isaac Lab](https://github.com/isaac-sim/IsaacLab) 3.0.0, and deploy them to the robot.

It ships two tasks, each with an example policy:

| Config | Task | Algorithm |
|---|---|---|
| `configs/walk.yaml` | `Sprout-Walk-Env-v0` | HIM PPO |
| `configs/compliant-walk.yaml` | `Sprout-Compliant-Walk-Env-v0` | FIM PPO |

Each training task has a run variant (the `inference.task` in its config) with a single robot and
no perturbations.

## Safety

The example policies, and the policies you train with this repository, are research artifacts
provided as is, without warranty (see [License](#license)). A policy that walks well in simulation
can still fall, oscillate or drive its joints hard on the robot: transfer from simulation to
hardware is not guaranteed.

When you run a policy on a robot:

- follow the safety documentation that came with the robot;
- use a clear area, with no people or objects within reach of the robot;
- for a new policy, support the robot with a gantry or tether and keep a spotter beside it;
- keep the emergency stop and the gamepad in hand, and stop the robot at the first unexpected motion.

The robot runs your policies in its `custom-motor-control` service, the same way and under the same
checks as its own policies (see [`src/fauna_lab/deploy/README.md`](src/fauna_lab/deploy/README.md)),
and `just validate` checks a bundle or a custom policies folder before it gets there. Neither makes a
policy safe: they catch malformed files, not how the robot moves.

## Setup

The robot model and the example policies are stored in Git LFS:

```bash
git lfs install
git clone <this repository> && cd fauna-lab
```

Training, running and exporting need the simulator. There are two ways to get it: a uv environment
on the host ([Quick start (no Docker)](#quick-start-no-docker)), or the Docker image below, the
reproducible path, which pins the whole system image. Both install Isaac Lab 3.0.0 on Isaac Sim 6.2
with PhysX, and the same Python dependencies from [`pyproject.toml`](pyproject.toml). In both, the
default scene downloads its sky texture from NVIDIA's Isaac Sim asset server when it starts.

### Quick start (no Docker)

Requirements:

- Linux x86_64 with glibc 2.35 or newer (Ubuntu 22.04 or 24.04);
- [uv](https://docs.astral.sh/uv/), which installs Python 3.12 for the environment;
- an NVIDIA RTX GPU (Isaac Sim does not support GPUs without RT cores, such as the A100 or H100) and
  a driver that supports CUDA 13: 580 or newer, see the
  [Isaac Sim requirements](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html);
- about 25 GB of disk for the environment (uv's cache shares its files when both are on one
  filesystem).

```bash
just setup    # uv sync --locked --group sim: Isaac Lab, Isaac Sim and PyTorch into .venv
```

The `sim` dependency group installs Isaac Lab and Isaac Sim from PyPI, plus the few Isaac Sim
packages that are only on NVIDIA's index (`https://pypi.nvidia.com`). Isaac Sim is covered by the
[NVIDIA Omniverse License Agreement](https://docs.isaacsim.omniverse.nvidia.com/latest/common/NVIDIA_Omniverse_License_Agreement.html):
it asks you to accept it the first time it starts, or set `OMNI_KIT_ACCEPT_EULA=YES` to accept it
non-interactively. The first start also builds Isaac Sim's shader cache, which takes several
minutes. Installing the `train` extra outside Isaac Lab (as the `sim` group does) pulls PyTorch's
CUDA wheels, whose NVIDIA libraries are covered by the NVIDIA CUDA Toolkit EULA.

`just train-local`, `just run-local`, `just export-local` and `just smoke-local` take the same
arguments as the Docker recipes below and run the same scripts in `.venv`, with paths relative to
the repository root. Without just, run a script with `uv run --locked --group sim python`, for
example `uv run --locked --group sim python scripts/train.py --config configs/walk.yaml --headless`.

### Docker

The image needs an NVIDIA GPU and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/). It
is built on NVIDIA's Isaac Sim image, and, like that image, starts only when run with
`-e ACCEPT_EULA=Y`, which accepts the
[NVIDIA Isaac Sim Additional Software and Materials License](https://www.nvidia.com/en-us/agreements/enterprise-software/isaac-sim-additional-software-and-materials-license/).
The [`justfile`](justfile) wraps it (run `just` to list the recipes) and passes `ACCEPT_EULA` from
your environment, so set it to accept the license:

```bash
export ACCEPT_EULA=Y
just build    # docker build -f docker/Dockerfile -t fauna-lab . (with your user and group IDs)
just shell    # a shell in the image, with ./logs mounted
```

The image runs as an unprivileged user, `fauna`. `just build` gives it your user and group IDs, so
that it can write to the mounted `./logs`; a plain `docker build` gives it 1000:1000, which
`--build-arg USER_UID=<uid> --build-arg USER_GID=<gid>` changes.

`just train`, `just run` and `just export` build the image if needed and mount `./logs` into it, so
runs and exports land on the host. Paths passed to them are relative to the repository root.
`configs/`, `assets/` and the code are copied into the image, so rebuild it after editing them.

## Train

```bash
just train configs/walk.yaml          # just train-local without Docker
# in the image: python3 scripts/train.py --config configs/walk.yaml --headless
```

Runs are written to `<experiment.log_path>/<experiment.group>/<timestamp>_<run_name>/`
(`logs/sprout-walk/...` for the shipped configs): checkpoints, `params/env.yaml`,
`params/agent.yaml` and `metadata.json`. Useful flags: `--num_envs`, `--max_iterations`,
`--run_name`, and `--override path.to.attr=value` (repeatable) to change an env config attribute.

Metrics are written as TensorBoard event files into the run directory, and nothing is sent off the
machine (`tensorboard --logdir logs` to view them). To log to
[Weights & Biases](https://wandb.ai) instead, which sends the run's metrics and configs to the W&B
server (wandb.ai, or the server `WANDB_BASE_URL` names), set `FAUNA_LOGGER=wandb` and
`WANDB_API_KEY` (or run `wandb login`).

## Run

```bash
just run configs/walk.yaml --load-model assets/checkpoints/walk/model.pt
# in the image: python3 scripts/run.py --config configs/walk.yaml --load-model assets/checkpoints/walk/model.pt
```

Runs a trained policy in the simulator, without the robot's deploy runtime. Without
`--load-model`, the latest checkpoint of the latest run under the config's `log_path`/`group` is
used. Press P to pause and R to reset. `just run` opens the viewer on the host's X display, which
must accept connections from the container (for example `xhost +local:docker`); pass `--headless`
to run without it.

### Record a video

Add an `inference_video` section to the config:

```yaml
inference_video:
  enabled: true
  length: 500        # frames per clip, one per control step
  interval: 0        # 0: one clip from the start; N: a new clip every N steps
  folder: null       # default: <run directory>/inference_videos
```

`just run` (with or without `--headless`) then writes H.264 clips named
`<run>-<checkpoint>-step-<N>.mp4`. The camera follows env 0's robot; `camera_eye` and
`camera_lookat` (relative to the robot), `camera_asset` and `resolution` move and size it.
Frames come from a Kit visualizer, so a run that passes `--viz` must include `kit`, and they are
encoded by the ffmpeg that ships with Isaac Sim (`imageio-ffmpeg`), or `ffmpeg` on `PATH`.

The recording camera sees every env's robot. A camera you add to a scene yourself (a USD camera
with its own render product) may show the terrain but no robots: Isaac Lab 3 renders each env in
its own RTX scene partition, and a camera without a partition token sees none of them. Start the
simulator with `ISAAC_LAB_ENABLE_ISAAC_RTX_PER_ENV_SCENE_PARTITION=0` to turn the partitions off.

## Export

```bash
just export configs/walk.yaml --load-model assets/checkpoints/walk/model.pt
# in the image: python3 scripts/export.py --config configs/walk.yaml --load-model ... --headless
```

Writes a policy bundle, `policy.onnx`, `settings.json` (inputs, outputs, carried state, joint order,
default pose and gains, command ranges) and `metadata.json`, to `exporting.export_path`, or by
default to `<experiment.log_path>/<experiment.group>/<checkpoint directory>/exported_ckpts/<config>-<timestamp>/`
(`logs/sprout-walk/walk/exported_ckpts/walk.yaml-<timestamp>/` for the command above). Export first checks that current limiting
is on, that the joint parameters and action limit match the checkpoint's training config, and that
the ONNX motor targets match what the simulator's action terms compute. Afterwards it validates the
bundle, as below.

### Validate a bundle

```bash
just validate logs/<...>/exported_ckpts/<bundle> [<bundle> ...]
# without just: uv run --locked --group test python -m fauna_lab.deploy <bundle-dir> [...]
```

This checks a bundle against the bundle contract, on the host and without the simulator or a GPU. It prints `<bundle>: ok`, or lists every problem and exits non-zero.
It checks that:

- `policy.onnx`, `settings.json` and `metadata.json` are present, and the ONNX files match the
  hashes in `metadata.json`;
- the schema version, the 50 Hz control rate and the robot generation are the supported ones;
- every policy input is an observation the robot computes, and the graph's inputs and outputs match
  `settings.json`, including `motor_targets`, `stiffness` and `damping`;
- joint names, default pose, gains and command ranges are well formed.

The full contract, including how the robot computes each observation, is in
[`src/fauna_lab/deploy/README.md`](src/fauna_lab/deploy/README.md). Validation does not check
whether the policy walks: test that in simulation before running it on a robot.

### Deploy to the robot

The robot runs your policies in its `custom-motor-control` service, which replaces the built-in
modes with your own state machine while it runs. It reads a custom policies folder:
`state_machine.json`, which maps each of your modes to a bundle, plus the bundles. The service mounts
the folder at `/workspace/custom_policies/`, so a mode names its bundle by that path, for example
`/workspace/custom_policies/walk/`. `--custom-policies DIR` writes the bundle to `DIR/<mode>/` and adds the
mode (named after the config, or `--mode NAME`) to `DIR/state_machine.json`, creating it if needed,
so one folder can hold several policies:

```bash
just export configs/walk.yaml --load-model ... --custom-policies logs/custom_policies
just export configs/compliant-walk.yaml --load-model ... --custom-policies logs/custom_policies
```

A new mode takes the next free gamepad index (the first takes `0`, which the robot requires) and can
switch to and from every other mode in the file; exporting again into an existing mode only replaces
its bundle. Edit the file by hand for anything else, for example transition preconditions, then
check the folder:

```bash
just validate logs/custom_policies
```

This checks `state_machine.json` against
[`src/fauna_lab/deploy/state_machine.schema.json`](src/fauna_lab/deploy/state_machine.schema.json)
and the rules below, and validates every bundle it names. Point your editor at the schema to check
the file as you edit it. Copy the folder to the robot over SSH:

```bash
scp -r logs/custom_policies/. <user>@<robot>:/var/lib/fauna/custom_policies/
```

Put the robot in Damped, stop the robot's `motor-control` service with its Admin API (on the robot:
`curl -X POST http://localhost:10050/services/stop -H "Content-Type: application/json"` with
`-d '{"services": ["motor-control"], "force": true}'`), then turn **Custom Motor Control** on in
the companion app's Services page. To go back, turn **Custom Motor Control** off and **Motor
Control** on. The robot refuses to run both at once; the robot developer kit's Custom Policies page
has the full commands. It reads the folder when the service starts, so restart
`custom-motor-control` after copying new files.

If the file or a bundle it names is invalid, the service exits at startup with the reason in its log
(`docker logs fauna-custom-motor-control-1 2>&1 | grep -E -A1 "Loading state machine config|CRASH"` on the robot).
`just validate` checks:

- The file has `"schema_version": 1`, the version this robot software reads.
- Mode names are lowercase letters, digits and underscores, starting with a letter.
- Every mode names a `policy` folder under `/workspace/custom_policies/`, ending in `/`, that exists
  in the folder.
- Transitions and `finish_transition` go only to modes in the same file; the robot's built-in modes
  are not available while your state machine runs.
- One mode has `gamepad_index` `0`; indexes are `0` to `15` and used once each.
- Only the keys in the schema are allowed, so a misspelled key is an error.
- Every bundle is a valid bundle for this robot.

## Example policies

`assets/checkpoints/walk/` and `assets/checkpoints/compliant-walk/` hold the example policy for
each task: `model.pt`, with the `params/env.yaml` and `params/agent.yaml` it was trained with, which
`just run` and `just export` take as above. Both were trained with the shipped configs, for
example:

```bash
just train configs/compliant-walk.yaml
```

## Robot model

`assets/robots/sprout/` holds the robot as URDF (`robot.urdf`), MJCF (`robot.xml`, and `scene.xml`,
which adds a floor and lights) and USD (`robot.usd`), with their meshes and textures. Training
uses `robot_legs_only.usd`: the same USD with collision geometry only on the upper legs, shins and
feet.

## Layout

```
src/fauna_lab/
  deploy/     the deploy bundle contract, its validator, and the policy state machine writer
  envs/       robot config, MDP terms, task configs and registration, launchers
  rl/         PPO / HIM / FIM algorithms, networks, runner, ONNX policy wrappers
packages/sprout-motor-params/   motor constants and the bus-current model (no dependencies)
scripts/    train.py, run.py, export.py
configs/  assets/  docker/  tests/
```

Configs name files by local path or `https://` URL. Other URI schemes can be added with
`fauna_lab.envs.paths.register_scheme`.

## Tests

The unit tests run without Isaac Sim:

```bash
just test
```

`just smoke` trains each config for one iteration in the image, then runs, exports and validates
the result (`tests/smoke.py`). `just smoke-local` does the same in the uv environment.

## License

The code is licensed under the [Apache License 2.0](LICENSE).

Robot models and example trained policies: CC BY 4.0. CC BY covers copyright only and grants no
patent or trademark rights. The robot models also carry this notice
([assets/robots/NOTICE](assets/robots/NOTICE)).

[NOTICE](NOTICE) lists the third-party code this repository is derived from.

fauna-lab does not include or redistribute third-party packages: pip, uv or Docker install them
from PyPI, NVIDIA's package index and NGC, each under its own license. Most are under permissive
open-source licenses (MIT, BSD, Apache-2.0). Training and simulation also need NVIDIA software under
NVIDIA's own terms:

- Isaac Sim (NVIDIA Omniverse License Agreement);
- the Isaac Sim container image (NVIDIA Isaac Sim Additional Software and Materials License);
- the CUDA, cuDNN and related libraries that PyTorch installs (NVIDIA CUDA Toolkit EULA and NVIDIA
  SDK license).

You accept these terms when you install or run that software. A few dependencies use weak-copyleft
licenses (for example certifi and tqdm under MPL-2.0, and qpsolvers under LGPL-3.0); they are used
unmodified. Logging to Weights & Biases is optional (`FAUNA_LOGGER=wandb`) and subject to the W&B
terms of service.

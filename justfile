# Run `just` to list the recipes. `build`, `shell`, `train`, `run`, `export` and `smoke` run in the
# Docker image, which needs an NVIDIA GPU and the NVIDIA Container Toolkit. Their `-local`
# counterparts run the same scripts in a uv environment set up by `just setup`, without Docker.
# The Docker recipes pass ACCEPT_EULA through from the environment: set ACCEPT_EULA=Y to accept the
# NVIDIA Isaac Sim license, which the image requires to start.

image := "fauna-lab"
docker_run := "docker run --gpus all --rm --init -v " + justfile_directory() + "/logs:/workspace/fauna-lab/logs -e ACCEPT_EULA -e WANDB_API_KEY -e FAUNA_LOGGER " + image
uv_sim := "uv run --locked --group sim python"

default:
    @just --list

# Build the Docker image with the host user's IDs, so that its user can write to the mounted ./logs.
build:
    mkdir -p logs
    docker build -f docker/Dockerfile --build-arg USER_UID=$(id -u) --build-arg USER_GID=$(id -g) -t {{image}} .

# Open a shell in the image.
shell: build
    docker run --gpus all --rm -it -v {{justfile_directory()}}/logs:/workspace/fauna-lab/logs -e ACCEPT_EULA -e WANDB_API_KEY -e FAUNA_LOGGER {{image}} bash

# Train a policy: just train configs/walk.yaml [--num_envs 1024 ...]
train config *args: build
    {{docker_run}} python3 scripts/train.py --config {{config}} --headless {{args}}

# Run a trained policy in the simulator: just run configs/walk.yaml [--load-model <model.pt>]
run config *args: build
    docker run --gpus all --rm --init -e ACCEPT_EULA -e DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix -v {{justfile_directory()}}/logs:/workspace/fauna-lab/logs {{image}} python3 scripts/run.py --config {{config}} {{args}}

# Export a policy bundle: just export configs/walk.yaml --load-model <model.pt> [--custom-policies logs/custom_policies]
export config *args: build
    {{docker_run}} python3 scripts/export.py --config {{config}} --headless {{args}}

# Install Isaac Sim 6.2 and Isaac Lab 3.0.0 into .venv with uv, for the -local recipes.
setup:
    uv sync --locked --group sim

# `just train` without Docker. Isaac Sim asks to accept its EULA unless OMNI_KIT_ACCEPT_EULA=YES.
train-local config *args:
    {{uv_sim}} scripts/train.py --config {{config}} --headless {{args}}

# `just run` without Docker.
run-local config *args:
    {{uv_sim}} scripts/run.py --config {{config}} {{args}}

# `just export` without Docker.
export-local config *args:
    {{uv_sim}} scripts/export.py --config {{config}} --headless {{args}}

# `just smoke` without Docker: just smoke-local [--config configs/walk.yaml] [--log-dir logs/smoke]
smoke-local *args:
    {{uv_sim}} tests/smoke.py {{args}}

# Check exported bundles, or a custom policies folder with its state_machine.json, for the robot. Needs no GPU.
validate +paths:
    uv run --locked --group test python -m fauna_lab.deploy {{paths}}

# Train each config for one iteration, then run and export the result.
smoke: build
    {{docker_run}} python3 tests/smoke.py

# Unit tests and the import allowlist. Needs no GPU.
test *args:
    uv run --locked --group test --with 'pytest>=8,<9' --with 'pyyaml>=6' --with 'prettytable>=3.3' --with 'torch>=2.6' --with 'usd-core>=24' --index https://download.pytorch.org/whl/cpu pytest -q {{args}}

lint:
    uvx ruff@0.15.20 check .
    uvx ruff@0.15.20 format --check .

# Regenerate uv.lock after changing pyproject.toml.
lock:
    uv lock

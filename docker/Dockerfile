# fauna-lab on Isaac Sim 6.2 / Isaac Lab 3.0.0. Build from the repository root:
#
#   docker build -f docker/Dockerfile -t fauna-lab .
#   docker run --gpus all --rm -it -e ACCEPT_EULA=Y fauna-lab python3 scripts/train.py --config configs/walk.yaml --headless
#
# Running the image requires -e ACCEPT_EULA=Y, which accepts the NVIDIA Isaac Sim license. It runs as
# an unprivileged user with UID and GID 1000; build with --build-arg USER_UID=$(id -u) --build-arg
# USER_GID=$(id -g) to match the host user that owns bind-mounted directories such as ./logs.
#
# Base images are pinned by digest; the tag in front of each digest is for reading only.
ARG ISAACSIM_IMAGE=nvcr.io/nvidia/isaac-sim:6.2.0@sha256:a025b65a7442d56806a1cc3f5eed081caf736c24b72d62dccf68ef66945d8690
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.5@sha256:32a7bb39b496babbd997b0a39a4d66c126bdaf5661b302bf6f06abda8deca6ff
# The v3.0.0 tag of Isaac Lab, which pairs with the Isaac Sim version above.
ARG ISAACLAB_COMMIT=e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4
# The image fauna-lab is installed onto. The default, the `isaaclab` stage, installs Isaac Lab onto
# ISAACSIM_IMAGE. Any other image must already hold that Isaac Sim at /isaac-sim, with its isaac-sim
# group, and a git checkout of Isaac Lab ISAACLAB_COMMIT installed at /workspace/isaaclab, whose
# _isaac_sim links to /isaac-sim; BuildKit then skips the `isaaclab` stage. The build fails when the
# checkout is at another commit.
ARG ISAACLAB_IMAGE=isaaclab
FROM ${UV_IMAGE} AS uv

FROM ${ISAACSIM_IMAGE} AS isaaclab

ARG ISAACLAB_COMMIT
ENV ISAACLAB_PATH=/workspace/isaaclab \
    DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]
USER root

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential cmake git libglib2.0-0 ncurses-term wget \
    && rm -rf /var/lib/apt/lists/*
RUN git clone --filter=blob:none https://github.com/isaac-sim/IsaacLab.git ${ISAACLAB_PATH} \
    && git -C ${ISAACLAB_PATH} checkout ${ISAACLAB_COMMIT} \
    && ln -sf /isaac-sim ${ISAACLAB_PATH}/_isaac_sim
RUN ${ISAACLAB_PATH}/isaaclab.sh -p -m pip install toml \
    && ${ISAACLAB_PATH}/isaaclab.sh -p ${ISAACLAB_PATH}/tools/install_deps.py apt ${ISAACLAB_PATH}/source \
    && rm -rf /var/lib/apt/lists/*
RUN --mount=type=cache,target=/root/.cache/pip ${ISAACLAB_PATH}/isaaclab.sh --install

FROM ${ISAACLAB_IMAGE}

SHELL ["/bin/bash", "-c"]
USER root
# The license is accepted when a container starts (entrypoint.sh), not by the image, whatever
# ISAACLAB_IMAGE sets.
ENV ACCEPT_EULA=

ARG ISAACLAB_COMMIT
RUN commit="$(git -C /workspace/isaaclab rev-parse HEAD)" \
    && if [ "$commit" != "$ISAACLAB_COMMIT" ]; then \
        echo "Isaac Lab in the base image is at $commit, not ISAACLAB_COMMIT $ISAACLAB_COMMIT" >&2; \
        exit 1; \
    fi

COPY --from=uv /uv /uvx /bin/

# Install into Isaac Sim's own interpreter: a separate virtualenv could not see the omni.* and
# isaaclab.* runtime wired to it. torch and isaaclab already come with the image; uv keeps every
# installed package that satisfies the requirements and adds only what is missing.
ENV UV_PYTHON=/workspace/isaaclab/_isaac_sim/kit/python/bin/python3 \
    UV_SYSTEM_PYTHON=1 \
    UV_LINK_MODE=copy \
    PATH=$PATH:/workspace/isaaclab/_isaac_sim/kit/python/bin

# `python3` / `python` run through Isaac Sim's python.sh, which sets up the Sim environment that
# Isaac Lab needs and exports it to child processes.
RUN printf '#!/bin/bash\nexec /workspace/isaaclab/_isaac_sim/python.sh "$@"\n' > /usr/local/bin/python3 \
    && chmod +x /usr/local/bin/python3 \
    && ln -s python3 /usr/local/bin/python

# Isaac Sim's files under /isaac-sim are readable by the isaac-sim group only, and Kit writes its
# caches, settings and logs under /isaac-sim/kit. The Ubuntu base's own UID-1000 user is removed so
# that the default IDs are free.
ARG USER_UID=1000
ARG USER_GID=1000
RUN if id ubuntu &>/dev/null; then userdel --remove ubuntu; fi \
    && groupadd --non-unique --gid ${USER_GID} fauna \
    && useradd --non-unique --uid ${USER_UID} --gid ${USER_GID} --groups isaac-sim --create-home --shell /bin/bash fauna \
    && install -d -o ${USER_UID} -g ${USER_GID} /workspace/fauna-lab /workspace/fauna-lab/logs \
        /isaac-sim/kit/cache /isaac-sim/kit/data /isaac-sim/kit/logs

WORKDIR /workspace/fauna-lab

COPY pyproject.toml uv.lock README.md ./
COPY packages/sprout-motor-params/ packages/sprout-motor-params/
COPY src/ src/
COPY docker/locked_requirements.py /tmp/locked_requirements.py
# The versions in uv.lock, for every package Isaac Sim's interpreter does not already have (see
# locked_requirements.py), then fauna-lab itself with nothing resolved afresh.
RUN --mount=type=cache,target=/root/.cache/uv \
    set -o pipefail \
    && uv export --frozen --extra train --no-emit-project --no-emit-workspace --no-hashes \
        | "$UV_PYTHON" /tmp/locked_requirements.py > /tmp/locked.txt \
    && uv pip install --no-deps -r /tmp/locked.txt \
    && uv pip install --no-deps -e "./packages/sprout-motor-params" -e . \
    && rm /tmp/locked.txt /tmp/locked_requirements.py

COPY configs/ configs/
COPY scripts/ scripts/
COPY tests/ tests/
COPY assets/ assets/

COPY docker/entrypoint.sh /usr/local/bin/fauna-lab-entrypoint

USER fauna
ENTRYPOINT ["/usr/local/bin/fauna-lab-entrypoint"]
CMD ["bash"]

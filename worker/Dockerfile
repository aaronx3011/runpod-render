# syntax=docker/dockerfile:1.7
#
# RunPod Serverless GPU worker: FastVideo FastH3 on RTX PRO 6000 Blackwell (sm_120a), CUDA 13.0.
#
# Thin image on top of RunPod's own PyTorch image (CUDA 13.0 devel, Python 3.12, torch 2.12.0):
# RunPod hosts often have those layers cached, so a cold start mostly pulls only ours. The
# fastvideo-kernel CUDA extension is NOT compiled here; it is downloaded from the GitHub release
# built by .github/workflows/kernel-wheel.yml and checked against its sha256.
#
# Built by .github/workflows/worker-image.yml with the values in worker/pins.env. By hand, from the
# repository root (no GPU needed):
#
#   set -a; . worker/pins.env; set +a
#   docker buildx build -f worker/Dockerfile --platform linux/amd64 \
#     --build-arg BASE_IMAGE --build-arg FASTVIDEO_COMMIT --build-arg KERNEL_RELEASE \
#     --build-arg KERNEL_WHEEL_SHA256 --build-arg IMAGE_TAG=$(git rev-parse --short HEAD) \
#     -t runpod-render-worker .
#
# No model weights are baked in: the endpoint's RunPod model cache mounts them under
# /runpod-volume/huggingface-cache/hub. See worker/README.md.

ARG BASE_IMAGE
FROM ${BASE_IMAGE}

ARG FASTVIDEO_REPO=https://github.com/hao-ai-lab/FastVideo.git
ARG FASTVIDEO_COMMIT
ARG KERNEL_REPO=aaronx3011/runpod-render
ARG KERNEL_RELEASE
ARG KERNEL_WHEEL_SHA256

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive \
    CUDA_HOME=/usr/local/cuda \
    UV_SYSTEM_PYTHON=1 \
    UV_BREAK_SYSTEM_PACKAGES=1 \
    UV_PYTHON=/usr/bin/python3.12 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Never let a dependency replace the base image's torch stack (that would duplicate ~5 GB and
# break the kernel, which is built against exactly this torch).
RUN python - <<'PY' > /etc/torch-constraints.txt
import importlib.metadata as m
for p in ("torch", "torchvision", "torchaudio"):
    print(f"{p}=={m.version(p)}")
PY

# The kernel wheel from our GitHub release, verified.
RUN test -n "${KERNEL_RELEASE}" && test -n "${KERNEL_WHEEL_SHA256}" \
    || { echo "KERNEL_RELEASE / KERNEL_WHEEL_SHA256 not set: run the kernel-wheel workflow and update worker/pins.env"; exit 1; } \
    && mkdir -p /tmp/wheels && cd /tmp/wheels \
    && name=$(curl -fsSL "https://api.github.com/repos/${KERNEL_REPO}/releases/tags/${KERNEL_RELEASE}" \
              | python -c 'import sys,json;print(next(a["name"] for a in json.load(sys.stdin)["assets"] if a["name"].endswith(".whl")))') \
    && curl -fsSL -o "${name}" "https://github.com/${KERNEL_REPO}/releases/download/${KERNEL_RELEASE}/${name}" \
    && echo "${KERNEL_WHEEL_SHA256}  ${name}" | sha256sum -c -

# FastVideo with the fasth3 extra, against that wheel. --no-sources-package keeps uv from building
# the kernel again from its in-tree path source. The checkout is removed after a regular install.
RUN --mount=type=cache,target=/root/.cache/uv \
    git clone --filter=blob:none "${FASTVIDEO_REPO}" /tmp/FastVideo \
    && git -C /tmp/FastVideo checkout --detach "${FASTVIDEO_COMMIT}" \
    && uv pip install --constraint /etc/torch-constraints.txt --no-sources-package fastvideo-kernel \
        /tmp/wheels/fastvideo_kernel-*.whl "/tmp/FastVideo[fasth3]" "huggingface_hub>=1.5,<2.0" \
    && rm -rf /tmp/FastVideo /tmp/wheels \
    && python -c "import importlib.metadata as m; print('fastvideo', m.version('fastvideo'), 'kernel', m.version('fastvideo-kernel'), 'torch', m.version('torch'))"

# This repository, worker extra only (last: changes most often).
COPY pyproject.toml README.md /src/runpod-render/
COPY src /src/runpod-render/src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --constraint /etc/torch-constraints.txt "/src/runpod-render[worker]" \
    && python -c "import importlib.util as u, torch, runpod, runpod_render.worker.fastvideo_generator, runpod_render.worker.runtime; assert all(u.find_spec(m) for m in ('fastvideo', 'fastvideo_kernel', 'runpod_render.worker.runpod_entry')); print('ok, torch', torch.__version__)"
# (Not imported here: fastvideo_kernel needs a GPU at import time, and runpod_entry starts the worker,
#  which needs the RunPod model cache.)

ARG IMAGE_TAG=dev
ENV IMAGE_TAG=${IMAGE_TAG} \
    PYTHONUNBUFFERED=1 \
    # Weights come only from the RunPod model cache; never download at run time.
    HF_HUB_OFFLINE=1 \
    HF_CACHE_ROOT=/runpod-volume/huggingface-cache/hub \
    RENDER_KIND=t2v \
    # Consumer-Blackwell (sm_120a) settings from cloud/vast_setup.sh and cloud/vast_omni.sh.
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    FASTVIDEO_ATTENTION_BACKEND=VIDEO_SPARSE_ATTN_H3 \
    FASTVIDEO_VSA_TRITON=1 \
    FASTVIDEO_VSA_PTX_BLACKWELL=0 \
    FASTVIDEO_FA4=0 \
    FLASHINFER_CUDA_ARCH_LIST=12.0a \
    FASTVIDEO_H3_VAE_TILE_BATCH=8
# The rest of cloud/vast_omni.sh's profile (FASTVIDEO_H3_VSA_FP4*, FASTVIDEO_H3_GATE_CHUNK_ROWS,
# FASTVIDEO_MINIMAX_H3_FUSIONS=all) is set on the Omni endpoint (#488), not here.
# FASTVIDEO_H3_ADALN_TABLE is set at start-up to <snapshot>/transformer/adaln_tables.pt when present.

LABEL org.opencontainers.image.source="https://github.com/aaronx3011/runpod-render" \
      org.opencontainers.image.revision="${IMAGE_TAG}"

WORKDIR /app
# The base image's entrypoint (nvidia_entrypoint.sh) stays; replace its CMD (/start.sh: ssh/jupyter).
CMD ["python", "-m", "runpod_render.worker.runpod_entry"]

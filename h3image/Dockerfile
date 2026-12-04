# syntax=docker/dockerfile:1.7
#
# RunPod Serverless worker: MiniMax-H3-Image (text-to-image and image editing) on SGLang, for an
# RTX PRO 6000 Blackwell (96 GB). One image serves both endpoints; ENDPOINT_TASK picks t2i or edit.
#
# Thin image on SGLang's official CUDA 13.0 runtime image. No weights are baked in: the endpoint's
# RunPod model cache mounts MiniMaxAI/MiniMax-H3-Image under /runpod-volume/huggingface-cache/hub.
# Built by .github/workflows/h3image-worker.yml with the values in h3image/pins.env. By hand, from the
# repository root (no GPU needed):
#
#   set -a; . h3image/pins.env; set +a
#   docker buildx build -f h3image/Dockerfile --platform linux/amd64 \
#     --build-arg BASE_IMAGE --build-arg RUNPOD_VERSION -t h3image-worker .

ARG BASE_IMAGE
FROM ${BASE_IMAGE}

ARG RUNPOD_VERSION
ARG IMAGE_TAG=dev

RUN python3 -m pip install --no-cache-dir "runpod==${RUNPOD_VERSION}" requests pillow \
    && python3 -c "import sglang, runpod, requests, PIL" \
    && command -v sglang

COPY src/runpod_render/h3image/handler.py /app/handler.py

ENV HF_HUB_OFFLINE=1 \
    PYTHONUNBUFFERED=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    IMAGE_TAG=${IMAGE_TAG}

WORKDIR /app
ENTRYPOINT []
CMD ["python3", "-u", "/app/handler.py"]

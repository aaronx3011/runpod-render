# Control plane image (API + scheduler). CPU only, a few hundred MB; the GPU worker is worker/Dockerfile.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
# Dependencies first (cached until pyproject.toml changes), then the code.
COPY pyproject.toml README.md ./
RUN mkdir -p src/runpod_render && touch src/runpod_render/__init__.py \
    && pip install ".[control]" && pip uninstall -y runpod-render && rm -rf src \
    && useradd --system --uid 10001 render
COPY src ./src
RUN pip install --no-deps ".[control]"
USER render
ARG IMAGE_TAG=dev
ENV IMAGE_TAG=${IMAGE_TAG}
EXPOSE 8080
CMD ["python", "-m", "runpod_render.control", "api", "--host", "0.0.0.0", "--port", "8080"]

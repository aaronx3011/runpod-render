# Control plane image (API + scheduler). CPU only, a few hundred MB; the GPU worker is worker/Dockerfile.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[control]" && useradd --system --uid 10001 render
USER render
ARG IMAGE_TAG=dev
ENV IMAGE_TAG=${IMAGE_TAG}
EXPOSE 8080
CMD ["python", "-m", "runpod_render.control", "api", "--host", "0.0.0.0", "--port", "8080"]

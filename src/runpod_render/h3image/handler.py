"""RunPod Serverless worker for MiniMax-H3-Image (text-to-image and image editing) on SGLang.

One image, two endpoints: ``ENDPOINT_TASK=t2i`` serves text-to-image, ``ENDPOINT_TASK=edit`` serves
image editing. At process start the worker finds the ``MiniMaxAI/MiniMax-H3-Image`` snapshot in the
endpoint's RunPod model cache, composes a model directory whose ``model_index.json`` loads the text
encoder from the snapshot's own ``text_encoder/`` (the published index points at the separate
``MiniMaxAI/MiniMax-H3`` repo, which one model cache cannot hold), starts ``sglang serve`` on
localhost, and then serves jobs one at a time.

Job input (``job["input"]``)::

    {"task": "t2i" | "edit",            # must equal ENDPOINT_TASK
     "prompt": "...",                   # edit: refer to images as <Picture 1>, <Picture 2>, ...
     "size": "2048x2048",               # WIDTHxHEIGHT, the exact output size
     "seed": 7,
     "min_generation_area": 4194304,    # optional, 1024..16777216
     "images": ["<base64>", ...]}       # edit only: 1-16 reference images, in <Picture k> order

Output: ``{"image": "<base64>", "mime": "image/png" | "image/jpeg", "width", "height", "seconds"}``.
The PNG is returned unless its base64 is larger than ``OUTPUT_INLINE_MAX_BYTES``; then a JPEG at
quality 95 is returned instead, because RunPod job results are not meant for tens of megabytes. A
refused request returns ``{"error": "..."}``, which RunPod reports as a failed job.

This module imports only the standard library at load time, so the tests run without a GPU.
"""
from __future__ import annotations

import base64
import binascii
import io
import json
import logging
import os
import re
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MODEL_ID = "MiniMaxAI/MiniMax-H3-Image"
DEFAULT_HF_CACHE = "/runpod-volume/huggingface-cache/hub"
DEFAULT_COMPOSED_DIR = "/tmp/MiniMax-H3-Image"
# What SGLang loads from the original checkpoint; the diffusers copies (transformer_diffusers/,
# vae_diffusers/, modular_model_index.json) are left out of the composed directory.
COMPONENTS = ("transformer", "vae", "text_encoder", "tokenizer", "processor", "scheduler",
              "pdd_config.json", "pdd_fused_heads.safetensors")
# Measured on one RTX PRO 6000 Blackwell (SGLang cookbook): every component resident is faster
# than component offload, at about 92 GiB peak for a 4K image.
DEFAULT_SGLANG_ARGS = "--component-residency all=resident"
TASKS = ("t2i", "edit")
MAX_IMAGES = 16
MAX_PROMPT_CHARS = 32_000
MAX_PIXELS = 6272 * 2688
MAX_SIDE = 8192
DEFAULT_INLINE_MAX = 15_000_000
SIZE = re.compile(r"([1-9]\d*)x([1-9]\d*)")

log = logging.getLogger("h3image")


class BadInput(ValueError):
    """A job the worker refuses before rendering; its message goes back to the caller."""


class SnapshotNotFound(RuntimeError):
    pass


# ---------------------------------------------------------------- model directory

def find_snapshot(model_id: str, hf_cache: str | os.PathLike[str], revision: str | None = None) -> Path:
    """The cached snapshot: ``revision`` if given, else the commit ``refs/main`` names, else the only one."""
    repo = Path(hf_cache) / f"models--{model_id.replace('/', '--')}"
    snapshots = repo / "snapshots"
    if not snapshots.is_dir():
        raise SnapshotNotFound(f"no cached snapshots for {model_id} under {repo}; "
                               "is the endpoint's model field set to this repo?")
    if revision:
        path = snapshots / revision
        if not path.is_dir():
            raise SnapshotNotFound(f"revision {revision} of {model_id} is not cached")
        return path
    ref = repo / "refs" / "main"
    if ref.is_file() and (snapshots / ref.read_text().strip()).is_dir():
        return snapshots / ref.read_text().strip()
    present = sorted(p for p in snapshots.iterdir() if p.is_dir())
    if len(present) != 1:
        raise SnapshotNotFound(f"{len(present)} snapshots of {model_id} and no refs/main; set MODEL_REVISION")
    return present[0]


def compose_model_dir(snapshot: Path, dest: Path) -> Path:
    """A directory of symlinks into ``snapshot`` with a ``model_index.json`` whose text encoder is local.

    The published index names the text encoder as an external component of ``MiniMaxAI/MiniMax-H3``;
    SGLang resolves an absolute ``pretrained_model_name_or_path`` as a local directory, so pointing it
    at the snapshot loads the identical copy in ``snapshot/text_encoder``.
    """
    index = json.loads((snapshot / "model_index.json").read_text())
    encoder = index.get("text_encoder")
    if not (isinstance(encoder, list) and len(encoder) == 3 and isinstance(encoder[2], dict)):
        raise SnapshotNotFound("model_index.json has no external text_encoder entry to redirect")
    if not (snapshot / "text_encoder").is_dir():
        raise SnapshotNotFound(f"{snapshot} has no text_encoder/ folder")
    encoder[2] = {**encoder[2], "pretrained_model_name_or_path": str(snapshot), "subfolder": "text_encoder"}
    dest.mkdir(parents=True, exist_ok=True)
    for name in COMPONENTS:
        source, link = snapshot / name, dest / name
        if not source.exists():
            continue
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(source)
    (dest / "model_index.json").write_text(json.dumps(index, indent=2) + "\n")
    return dest


# ---------------------------------------------------------------- job input

@dataclass(frozen=True)
class Request:
    task: str
    prompt: str
    size: str
    width: int
    height: int
    seed: int
    min_generation_area: int | None
    images: tuple[bytes, ...]


def _decode_image(value: Any, index: int) -> bytes:
    if not isinstance(value, str) or not value:
        raise BadInput(f"images[{index}] must be a base64 string")
    if value.startswith("data:"):
        value = value.split(",", 1)[-1]
    try:
        data = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        raise BadInput(f"images[{index}] is not valid base64") from None
    if not (data.startswith((b"\x89PNG", b"\xff\xd8")) or data[8:12] == b"WEBP"):
        raise BadInput(f"images[{index}] is not a PNG, JPEG or WebP image")
    return data


def parse_input(job_input: Any, endpoint_task: str) -> Request:
    """Validate one job's input for this endpoint; raises BadInput with an agent-readable reason."""
    if not isinstance(job_input, dict):
        raise BadInput("input must be an object")
    task = job_input.get("task", endpoint_task)
    if task != endpoint_task:
        raise BadInput(f"this endpoint serves task {endpoint_task!r}, not {task!r}")
    prompt = job_input.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise BadInput("prompt is required")
    if len(prompt) > MAX_PROMPT_CHARS:
        raise BadInput(f"prompt is longer than {MAX_PROMPT_CHARS} characters")
    size = str(job_input.get("size", "2048x2048")).strip().lower()
    match = SIZE.fullmatch(size)
    if not match:
        raise BadInput(f"size must be WIDTHxHEIGHT, such as 2048x2048; got {job_input.get('size')!r}")
    width, height = int(match[1]), int(match[2])
    if width > MAX_SIDE or height > MAX_SIDE or width * height > MAX_PIXELS:
        raise BadInput(f"size {size} is too large; at most {MAX_PIXELS} pixels and {MAX_SIDE} per side")
    seed = job_input.get("seed", 0)
    area = job_input.get("min_generation_area")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise BadInput("seed must be an integer")
    if area is not None and (not isinstance(area, int) or isinstance(area, bool) or not 1024 <= area <= 16_777_216):
        raise BadInput("min_generation_area must be an integer from 1024 to 16777216")
    raw = job_input.get("images") or []
    if not isinstance(raw, list):
        raise BadInput("images must be a list of base64 strings")
    if task == "t2i" and raw:
        raise BadInput("task t2i takes no images; use the edit endpoint")
    if task == "edit" and not 1 <= len(raw) <= MAX_IMAGES:
        raise BadInput(f"task edit needs 1 to {MAX_IMAGES} images")
    images = tuple(_decode_image(value, i) for i, value in enumerate(raw))
    return Request(task, prompt, f"{width}x{height}", width, height, seed, area, images)


def _mime(data: bytes) -> str:
    return "image/png" if data.startswith(b"\x89PNG") else "image/jpeg" if data.startswith(b"\xff\xd8") else "image/webp"


# ---------------------------------------------------------------- SGLang

class Server:
    """``sglang serve`` on localhost, started once per worker."""

    def __init__(self, model_dir: Path, port: int, extra_args: str) -> None:
        self.base = f"http://127.0.0.1:{port}"
        cmd = ["sglang", "serve", "--model-path", str(model_dir), "--host", "127.0.0.1", "--port", str(port),
               "--warmup-mode", "off", *shlex.split(extra_args)]
        log.info("starting %s", " ".join(cmd))
        self.process = subprocess.Popen(cmd)

    def wait_ready(self, timeout_s: float) -> None:
        import requests

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"sglang serve exited with code {self.process.returncode} before it was ready")
            try:
                if requests.get(f"{self.base}/v1/models", timeout=5).ok:
                    return
            except requests.RequestException:
                pass
            time.sleep(3)
        raise TimeoutError(f"sglang serve was not ready after {timeout_s:.0f} s")

    def render(self, req: Request, timeout_s: float) -> bytes:
        """The PNG for one request; raises BadInput for a 4xx answer, RuntimeError for anything else."""
        import requests

        fields: dict[str, Any] = {"prompt": req.prompt, "size": req.size, "seed": req.seed, "n": 1,
                                  "response_format": "b64_json", "generator_device": "cpu"}
        if req.min_generation_area is not None:
            fields["min_generation_area"] = req.min_generation_area
        if req.task == "t2i":
            answer = requests.post(f"{self.base}/v1/images/generations", json={**fields, "output_format": "png"},
                                   timeout=timeout_s)
        else:
            files = [("image", (f"picture-{k + 1}", data, _mime(data))) for k, data in enumerate(req.images)]
            answer = requests.post(f"{self.base}/v1/images/edits", data={k: str(v) for k, v in fields.items()},
                                   files=files, timeout=timeout_s)
        if 400 <= answer.status_code < 500:
            raise BadInput(f"SGLang refused the request ({answer.status_code}): {answer.text[:500]}")
        if not answer.ok:
            raise RuntimeError(f"SGLang answered {answer.status_code}: {answer.text[:500]}")
        b64 = answer.json()["data"][0]["b64_json"]
        return base64.b64decode(b64)


def encode_output(png: bytes, inline_max: int) -> tuple[str, str]:
    """``(base64, mime)``: the PNG when its base64 fits ``inline_max`` bytes, else a quality-95 JPEG."""
    b64 = base64.b64encode(png).decode()
    if len(b64) <= inline_max:
        return b64, "image/png"
    from PIL import Image

    buffer = io.BytesIO()
    Image.open(io.BytesIO(png)).convert("RGB").save(buffer, format="JPEG", quality=95, subsampling=0)
    return base64.b64encode(buffer.getvalue()).decode(), "image/jpeg"


# ---------------------------------------------------------------- RunPod entry

def make_handler(server: Server, endpoint_task: str, inline_max: int, timeout_s: float):
    def handler(job: dict) -> dict:
        started = time.perf_counter()
        try:
            req = parse_input(job.get("input"), endpoint_task)
            png = server.render(req, timeout_s)
        except BadInput as error:
            return {"error": str(error)}
        image, mime = encode_output(png, inline_max)
        seconds = round(time.perf_counter() - started, 2)
        log.info("%s %s seed=%d refs=%d in %.1fs (%s)", req.task, req.size, req.seed, len(req.images), seconds, mime)
        return {"image": image, "mime": mime, "width": req.width, "height": req.height, "seconds": seconds}

    return handler


def main() -> None:
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(message)s")
    endpoint_task = os.environ.get("ENDPOINT_TASK", "")
    if endpoint_task not in TASKS:
        raise SystemExit(f"ENDPOINT_TASK must be one of {TASKS}, got {endpoint_task!r}")
    if os.environ.get("MODEL_DIR"):
        model_dir = Path(os.environ["MODEL_DIR"])
    else:
        snapshot = find_snapshot(os.environ.get("MODEL_ID", MODEL_ID), os.environ.get("HF_CACHE_ROOT", DEFAULT_HF_CACHE),
                                 os.environ.get("MODEL_REVISION") or None)
        log.info("snapshot %s", snapshot)
        model_dir = compose_model_dir(snapshot, Path(os.environ.get("COMPOSED_DIR", DEFAULT_COMPOSED_DIR)))
    started = time.perf_counter()
    server = Server(model_dir, int(os.environ.get("SGLANG_PORT", "30000")),
                    os.environ.get("SGLANG_ARGS", DEFAULT_SGLANG_ARGS))
    server.wait_ready(float(os.environ.get("STARTUP_TIMEOUT_S", "1800")))
    log.info("SGLang ready for %s in %.0fs", endpoint_task, time.perf_counter() - started)

    import runpod

    runpod.serverless.start({"handler": make_handler(
        server, endpoint_task, int(os.environ.get("OUTPUT_INLINE_MAX_BYTES", DEFAULT_INLINE_MAX)),
        float(os.environ.get("RENDER_TIMEOUT_S", "900")))})


if __name__ == "__main__":
    main()

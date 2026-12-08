"""Modal workers: the RunPod endpoints, on Modal, side by side with RunPod.

Four Functions in the app `render-modal`, one per RunPod endpoint, running the same worker images:

  fasth3_t2v        FastH3 text-to-video        ghcr.io/aaronx3011/runpod-render-worker   (RENDER_KIND=t2v)
  fasth3_omni       FastH3 Omni (Ref2VA)        ghcr.io/aaronx3011/runpod-render-worker   (RENDER_KIND=omni)
  h3image_t2i       MiniMax-H3-Image t2i        ghcr.io/aaronx3011/runpod-render-h3image  (ENDPOINT_TASK=t2i)
  h3image_edit      MiniMax-H3-Image edit       ghcr.io/aaronx3011/runpod-render-h3image  (ENDPOINT_TASK=edit)

The control plane starts a job with `Function.spawn({"input": <the RunPod job input>, "submitted_at": t})` and
polls the FunctionCall (src/runpod_render/control/modal_backend.py). The input is exactly what the RunPod
endpoint would get, and the result is what the RunPod handler would return:

- video: `WorkerRuntime.handle` claims the attempt (with the FunctionCall id as the job id), renders, uploads
  video + manifest to the presigned URLs and calls back, exactly as on RunPod;
- image: the h3image handler renders and returns `{"image": base64, "mime", ...}` (or `{"error"}`).

Weights: one Modal Volume, `render-hf-cache`, in the Hugging Face hub layout (the RunPod model cache layout), at
the same pinned revisions as the RunPod endpoints / the control plane's MODEL_REVISION_*. Fill it once, on CPU:

    modal run modal_workers/app.py::prepare

Deploy (from the repository root, with the Modal CLI logged in):

    modal deploy modal_workers/app.py

Every setting is a constant below, so the deployed definition and the code imported inside containers agree
(Modal containers do not see the deploying shell's environment). See docs/modal.md.
"""

from __future__ import annotations

import os
import time

import modal

APP_NAME = "render-modal"
GPU = "RTX-PRO-6000"  # Blackwell Server Edition, 96 GB: the RunPod endpoints' GPU (sm_120)
# Global caps per Function, the same as the control plane's MODAL_MAX_ACTIVE_RENDERS / MODAL_MAX_ACTIVE_IMAGES.
MAX_VIDEO_CONTAINERS = 7
MAX_IMAGE_CONTAINERS = 2
# Seconds an idle container stays up for the next job (RunPod endpoints: idle timeout 120-300 s).
SCALEDOWN_S = 180
VIDEO_TIMEOUT_S = 2400  # model load on a cold container + one render (RunPod execution timeout: 1800 s)
IMAGE_TIMEOUT_S = 2400  # SGLang start-up on a cold container + one image

# Worker images, built by the worker-image / h3image-worker workflows (public on GHCR). Same code as RunPod.
WORKER_IMAGE = "ghcr.io/aaronx3011/runpod-render-worker:6794e43da114d953fe3ff25d0b45b3972c22b283"
H3IMAGE_IMAGE = "ghcr.io/aaronx3011/runpod-render-h3image:87bb3c7d3715cd6ae47169b154f7630601561b51"

# Folders of a repo the workers never load, left out of the download (they would add 109 GB): Omni's plain
# `transformer/` (Ref2VA loads `transformer_ref/`, see OMNI_COMPONENTS in fastvideo_generator.py) and
# MiniMax-H3-Image's diffusers copies (the h3image handler's COMPONENTS).
SKIP = {
    "omni": ["transformer/*"],
    "image": ["transformer_diffusers/*", "vae_diffusers/*", "examples/*", "assets/*"],
}
# (Hugging Face repo, revision). Must equal the RunPod endpoints' cached revisions and the control plane's
# MODEL_REVISION_T2V / MODEL_REVISION_OMNI, which the worker checks against every job.
MODELS = {
    "t2v": ("FastVideo/FastVideo-FastH3-8-Step-V2-NVFP4-Consumer", "9d0d0d3ae69365aded83fab5562f00f9f06c12aa"),
    "omni": ("FastVideo/FastH3-Omni-NVFP4-QAD", "f01e6a23ac6066aa9eb622cf94b6259442e70ec2"),
    "image": ("MiniMaxAI/MiniMax-H3-Image", "8ced60068623def5b74b4d10558117cb61d6482d"),
}
HF_CACHE = "/cache/hub"
CALLS_DICT = "render-modal-calls"  # per-call state for the control plane (modal_backend.CALLS_DICT)

app = modal.App(APP_NAME)
cache = modal.Volume.from_name("render-hf-cache", create_if_missing=True, version=2)
calls = modal.Dict.from_name(CALLS_DICT, create_if_missing=True)

# Modal runs the image's own Python; give it a `python` if the image only has `python3`.
_PYTHON = ['RUN command -v python >/dev/null 2>&1 || ln -s "$(command -v python3)" /usr/local/bin/python']
video_image = modal.Image.from_registry(WORKER_IMAGE, setup_dockerfile_commands=_PYTHON).entrypoint([])
h3image_image = modal.Image.from_registry(H3IMAGE_IMAGE, setup_dockerfile_commands=_PYTHON).entrypoint([])
prepare_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("huggingface_hub[hf_xet]==1.33.0")
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
)

_COMMON_ENV = {"HF_HUB_OFFLINE": "1", "HF_CACHE_ROOT": HF_CACHE, "PYTHONUNBUFFERED": "1"}


# ---------------------------------------------------------------- weights


@app.function(image=prepare_image, volumes={"/cache": cache}, timeout=4 * 3600, scaledown_window=2)
def prepare(only: str = "") -> dict:
    """Download the pinned snapshots into the cache Volume (CPU only). `only`: t2v, omni or image."""
    from huggingface_hub import snapshot_download

    done = {}
    for key, (repo, revision) in MODELS.items():
        if only and key != only:
            continue
        started = time.time()
        print(f"downloading {repo}@{revision}", flush=True)
        done[key] = snapshot_download(repo, revision=revision, cache_dir=HF_CACHE,
                                      ignore_patterns=SKIP.get(key) or None)
        cache.commit()
        print(f"{repo}: {done[key]} in {time.time() - started:.0f} s", flush=True)
    return done


@app.function(image=prepare_image, volumes={"/cache": cache}, timeout=3600, scaledown_window=2)
def prune(dry_run: bool = False) -> dict:
    """Free Volume space: remove the SKIP folders from the pinned snapshots, the blobs only they use, and
    interrupted downloads (`*.incomplete`). Safe to run any time no download is running."""
    import fnmatch
    from pathlib import Path

    hub = Path(HF_CACHE)
    keep, drop, freed = set(), set(), 0
    for key, (repo, revision) in MODELS.items():
        snapshot = hub / f"models--{repo.replace('/', '--')}" / "snapshots" / revision
        if not snapshot.is_dir():
            continue
        for link in snapshot.rglob("*"):
            if not link.is_symlink():
                continue
            rel = link.relative_to(snapshot).as_posix()
            blob = link.resolve()
            if any(fnmatch.fnmatch(rel, pattern) for pattern in SKIP.get(key, [])):
                drop.add(blob)
                if not dry_run:
                    link.unlink()
            else:
                keep.add(blob)
    for blob in drop - keep:
        if blob.exists():
            freed += blob.stat().st_size
            if not dry_run:
                blob.unlink()
    for partial in hub.glob("models--*/blobs/*.incomplete"):
        freed += partial.stat().st_size
        if not dry_run:
            partial.unlink()
    if not dry_run:
        cache.commit()
    report = {"freed_gb": round(freed / 1e9, 1), "dry_run": dry_run}
    print(report, flush=True)
    return report


# ---------------------------------------------------------------- per-call state


def _begin(payload: dict) -> str:
    """Record that this call started (the control plane reports it as IN_PROGRESS)."""
    call_id = modal.current_function_call_id() or "local"
    try:
        state = calls.get(call_id) or {}
        calls.put(call_id, {**state, "status": "IN_PROGRESS", "started_at": time.time(),
                            "submitted_at": state.get("submitted_at") or payload.get("submitted_at"),
                            "task_id": os.environ.get("MODAL_TASK_ID")})
    except Exception as exc:  # noqa: BLE001 - state is advisory; never fail a render on it
        print(f"recording call start failed: {exc}", flush=True)
    return call_id


def _end(call_id: str) -> None:
    try:
        calls.put(call_id, {**(calls.get(call_id) or {}), "status": "DONE", "finished_at": time.time()})
    except Exception as exc:  # noqa: BLE001
        print(f"recording call end failed: {exc}", flush=True)


def _retire_container() -> None:
    """After an unexpected failure (CUDA OOM, a crashed server), let the next job start on a fresh container."""
    try:
        modal.experimental.stop_fetching_inputs()
    except Exception as exc:  # noqa: BLE001
        print(f"stop_fetching_inputs failed: {exc}", flush=True)


# ---------------------------------------------------------------- FastH3 video (t2v, Omni)

_runtime = None  # one WorkerRuntime (one loaded model) per container


def _video(payload: dict) -> dict:
    global _runtime
    call_id = _begin(payload)
    try:
        if _runtime is None:
            from runpod_render.worker.fastvideo_generator import from_env
            from runpod_render.worker.runtime import WorkerRuntime

            _runtime = WorkerRuntime(from_env(), worker_id=os.environ.get("MODAL_TASK_ID"))
        # Same handler as RunPod; the FunctionCall id plays the RunPod job id (claim, manifest).
        return _runtime.handle({"id": call_id, "input": payload["input"]})
    except Exception as exc:  # noqa: BLE001 - the runtime already reported the failure to the control plane
        _retire_container()
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:2000]}
    finally:
        _end(call_id)


_VIDEO = {"image": video_image, "gpu": GPU, "volumes": {"/cache": cache}, "timeout": VIDEO_TIMEOUT_S,
              "max_containers": MAX_VIDEO_CONTAINERS, "scaledown_window": SCALEDOWN_S, "retries": 0}


@app.function(**_VIDEO, env={**_COMMON_ENV, "RENDER_KIND": "t2v", "MODEL_ID": MODELS["t2v"][0],
                             "MODEL_REVISION": MODELS["t2v"][1]})
def fasth3_t2v(payload: dict) -> dict:
    return _video(payload)


@app.function(**_VIDEO, env={**_COMMON_ENV, "RENDER_KIND": "omni", "MODEL_ID": MODELS["omni"][0],
                             "MODEL_REVISION": MODELS["omni"][1]})
def fasth3_omni(payload: dict) -> dict:
    return _video(payload)


# ---------------------------------------------------------------- MiniMax-H3-Image (t2i, edit)

_sglang = None  # (handler module, running SGLang server) per container
# Modal results have no RunPod-sized limit: always return the PNG (the handler's JPEG fallback stays for >200 MB).
IMAGE_INLINE_MAX = 200_000_000
IMAGE_RENDER_TIMEOUT_S = 900


def _image(task: str, payload: dict) -> dict:
    global _sglang
    call_id = _begin(payload)
    try:
        if _sglang is None:
            import sys
            from pathlib import Path

            sys.path.insert(0, "/app")  # the h3image image keeps the worker at /app/handler.py
            import handler

            repo, revision = MODELS["image"]
            snapshot = handler.find_snapshot(repo, HF_CACHE, revision)
            model_dir = handler.compose_model_dir(snapshot, Path(handler.DEFAULT_COMPOSED_DIR))
            server = handler.Server(model_dir, 30000, handler.DEFAULT_SGLANG_ARGS)
            server.wait_ready(1800)
            _sglang = (handler, server)
        handler, server = _sglang
        run = handler.make_handler(server, task, IMAGE_INLINE_MAX, IMAGE_RENDER_TIMEOUT_S)
        return run({"input": payload["input"]})
    except Exception as exc:  # noqa: BLE001 - SGLang crashed or answered 5xx: fail the job, recycle the container
        _sglang = None
        _retire_container()
        return {"error": f"{type(exc).__name__}: {exc}"[:2000]}
    finally:
        _end(call_id)


_IMAGE = {"image": h3image_image, "gpu": GPU, "volumes": {"/cache": cache}, "timeout": IMAGE_TIMEOUT_S,
              "max_containers": MAX_IMAGE_CONTAINERS, "scaledown_window": SCALEDOWN_S, "retries": 0}


@app.function(**_IMAGE, env={**_COMMON_ENV, "ENDPOINT_TASK": "t2i", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
def h3image_t2i(payload: dict) -> dict:
    return _image("t2i", payload)


@app.function(**_IMAGE, env={**_COMMON_ENV, "ENDPOINT_TASK": "edit", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
def h3image_edit(payload: dict) -> dict:
    return _image("edit", payload)


# ---------------------------------------------------------------- smoke test (paid: one GPU image)


@app.local_entrypoint()
def smoke(prompt: str = "A red fox sitting in fresh snow, morning light, photorealistic", size: str = "1024x1024",
          out: str = "modal-smoke.png") -> None:
    """One t2i image straight through the deployed Function (no control plane): `modal run modal_workers/app.py`."""
    import base64

    fn = modal.Function.from_name(APP_NAME, "h3image_t2i")
    started = time.time()
    result = fn.remote({"input": {"task": "t2i", "prompt": prompt, "size": size, "seed": 7}})
    if result.get("error"):
        raise SystemExit(f"t2i failed: {result['error']}")
    with open(out, "wb") as f:
        f.write(base64.b64decode(result["image"]))
    print(f"{out}: {result['width']}x{result['height']} {result['mime']}, worker {result['seconds']} s, "
          f"total {time.time() - started:.0f} s")

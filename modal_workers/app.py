"""Modal workers: the RunPod endpoints, on Modal, side by side with RunPod.

Functions in the app `render-modal`, one per RunPod endpoint, running the same worker images:

  fasth3_t2v        FastH3 text-to-video        ghcr.io/aaronx3011/runpod-render-worker   (RENDER_KIND=t2v)
  fasth3_omni       FastH3 Omni (Ref2VA)        ghcr.io/aaronx3011/runpod-render-worker   (RENDER_KIND=omni)
  h3image_t2i       MiniMax-H3-Image t2i        ghcr.io/aaronx3011/runpod-render-h3image  (ENDPOINT_TASK=t2i)
  h3image_edit      MiniMax-H3-Image edit       ghcr.io/aaronx3011/runpod-render-h3image  (ENDPOINT_TASK=edit)

and the realistic / 2K workflow on B200s (docs/realistic-2k.md), built here from NVlabs/Sana + diffusers:

  h3_real           Singularity + Realism LoRA 768p draft with audio     (job kind real)
  h3_upscale_2k     Open-H3-Regenerate-2K to 2560x1440                    (job kinds real2k, fast2k)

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
from pathlib import Path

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


# The realistic / 2K workflow: its own image (torch 2.11 / CUDA 13, diffusers main, NVlabs/Sana's
# Open-H3-Regenerate-2K code) and weights in the same Volume (src/runpod_render/worker/hq_weights.py).
HQ_GPU = "B200"
MAX_HQ_CONTAINERS = 2  # per Function; the control plane's MODAL_MAX_ACTIVE_HQ caps both together
HQ_TIMEOUT_S = 1800  # cold load (~1-2 min) + a 50-step draft (~8 min) or a 2K job (~3 min), with margin
HQ_SCALEDOWN_S = 120  # a B200 idles at ~$6/h
SANA_COMMIT = "b4f23614124de8333141ca08ecf847b81db8dd5b"  # NVlabs/Sana, 2026-11-30 (UPSCALE_MODEL_REVISION)
DIFFUSERS_COMMIT = "e502c0c5da3d25121e17942b795197dcfdb10bad"  # main, 2026-12-07: MiniMax-H3 modular pipelines
SANA_CODE = "/opt/sana/models/Open-H3-Regenerate-2K"
_CU130 = "--extra-index-url https://download.pytorch.org/whl/cu130"
_PACKAGE = Path(__file__).resolve().parent.parent / "src" / "runpod_render"
hq_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg")
    .pip_install("torch==2.11.0", "torchvision==0.26.0", "torchaudio==2.11.0",
                 index_url="https://download.pytorch.org/whl/cu130")
    .run_commands(
        "git clone --filter=blob:none --no-checkout https://github.com/NVlabs/Sana.git /opt/sana",
        f"cd /opt/sana && git sparse-checkout set models/Open-H3-Regenerate-2K && git checkout {SANA_COMMIT}",
        "printf 'torch==2.11.0\\ntorchvision==0.26.0\\ntorchaudio==2.11.0\\n' > /tmp/pin.txt",
        f"pip install -c /tmp/pin.txt {_CU130} 'diffusers @ git+https://github.com/huggingface/diffusers@{DIFFUSERS_COMMIT}'"
        " transformers==5.6.0 accelerate safetensors huggingface_hub kernels==0.14.0 av==16.1.0 einops numpy",
        # open_h3 imports its fast-path kernels even on the standard forward. --no-deps keeps torch 2.11.
        "pip install -c /tmp/pin.txt 'apache-tvm-ffi>=0.1.12,<0.2' torch-c-dlpack-ext"
        " 'nvidia-cutlass-dsl[cu13]==4.6.2' cuda-python==13.4.4"
        " && pip install --no-deps triton==3.7.0 flash-attn-4==4.0.0b27 quack-kernels==0.6.4",
        # Last, as in the tested image (peft takes triton back to 3.6; the standard forward does not mind).
        "pip install imageio-ffmpeg==0.5.1 sentencepiece protobuf peft==0.21.2 'pydantic>=2.7,<3' 'httpx>=0.27'",
        f"cd {SANA_CODE} && python -c 'import open_h3.pipeline, open_h3.standard_fwd, open_h3.upscaler'",
    )
    .env({"PYTHONUNBUFFERED": "1", "HF_HOME": "/cache/hf"})
    .add_local_dir(_PACKAGE, "/root/runpod_render", ignore=["**/__pycache__"])
)
_HQ_ENV = {"HF_HUB_OFFLINE": "1", "HQ_ROOT": "/cache", "SANA_CODE": SANA_CODE, "PYTHONUNBUFFERED": "1",
           "IMAGE_TAG": f"modal-hq-sana-{SANA_COMMIT[:7]}", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}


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


@app.function(image=hq_image, cpu=8, memory=32768, volumes={"/cache": cache}, timeout=4 * 3600, scaledown_window=2,
              env={"HQ_ROOT": "/cache", "SANA_CODE": SANA_CODE})
def prepare_hq(what: str = "all") -> dict:
    """Fill the realistic / 2K weights (CPU only): regen2k, realism, singularity or all. Then `check_hq`."""
    from runpod_render.worker import hq_weights

    report = hq_weights.prepare(Path("/cache"), Path(SANA_CODE), what)
    cache.commit()
    print(report, flush=True)
    return report


@app.function(image=hq_image, volumes={"/cache": cache}, timeout=300, scaledown_window=2)
def check_hq() -> dict:
    """Which realistic / 2K weights the Volume holds (CPU, seconds)."""
    from runpod_render.worker import hq_weights

    report = hq_weights.check(Path("/cache"))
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

# Compile cache. A new container's first FastH3 render compiles kernels: about 450 s for t2v (torch.compile of the
# VAE, Triton, FlashInfer JIT) and 190 s for Omni on an RTX PRO 6000, against 140 s / 60 s warm, billed on every
# cold start. Carrying the torch.compile, Triton and FlashInfer caches cuts the first render to about 265 s / 135 s
# (measured 2026-12-10). The CUDA driver's PTX JIT cache (~150 MB) is left out: it missed on every new container,
# even on the same driver, and only grew. The caches live on local disk (a cache directory on the Volume itself
# blocks Volume operations: FlashInfer keeps a log file open) and travel between containers as one archive per
# (worker image, GPU, kind) on the Volume: unpacked before the model loads, replaced (write, rename, commit) after
# a job that compiled more.
COMPILE_CACHE = Path("/root/compile-cache")
COMPILE_ARCHIVES = Path("/cache/compile")
COMPILE_ENV = {
    "TORCHINDUCTOR_CACHE_DIR": f"{COMPILE_CACHE}/inductor",
    "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
    "TORCHINDUCTOR_AUTOGRAD_CACHE": "1",
    "TRITON_CACHE_DIR": f"{COMPILE_CACHE}/triton",
    "FLASHINFER_WORKSPACE_BASE": f"{COMPILE_CACHE}/flashinfer",
}
COMPILE_SAVE_MIN_GROWTH = 1 << 20  # bytes; below this a job only touched logs/timings, not worth a new archive
_compile_bytes: int | None = None  # cache size at the last restore/save; None until this container restored


def compile_archive(kind: str, image: str = WORKER_IMAGE, gpu: str = GPU) -> Path:
    """The archive's path: compiled code is only valid for the image (torch, CUDA, kernels) and GPU it came from."""
    return COMPILE_ARCHIVES / f"{image.rsplit(':', 1)[-1][:12]}-{gpu}-{kind}.tar"


def _skip(name: str) -> bool:
    return name.endswith((".log", ".lock", ".tmp"))


def cache_bytes(root: Path) -> int:
    if not root.is_dir():
        return 0
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file() and not _skip(p.name))


def restore_compile_cache(archive: Path, local: Path = COMPILE_CACHE) -> int:
    """Unpack the archive (if any) into `local`; returns the cache size afterwards. Never fails a container."""
    local.mkdir(parents=True, exist_ok=True)
    if archive.is_file():
        try:
            import tarfile

            with tarfile.open(archive) as tar:
                tar.extractall(local, filter="data")
        except Exception as exc:  # noqa: BLE001 - a bad archive only costs the compile time it would have saved
            print(f"compile cache: restoring {archive} failed: {exc}", flush=True)
    return cache_bytes(local)


def save_compile_cache(archive: Path, saved_bytes: int, local: Path = COMPILE_CACHE, commit=None) -> int:
    """Replace the archive when `local` grew since `saved_bytes`; returns the size now on record.

    Write to a unique temporary name and rename, so a reader never sees half an archive and concurrent
    containers simply race (the last complete archive wins; anything it lacks is compiled and saved again later).
    """
    size = cache_bytes(local)
    if size - saved_bytes < COMPILE_SAVE_MIN_GROWTH:
        return saved_bytes
    import tarfile
    import uuid

    tmp = archive.with_name(f".{archive.name}.{uuid.uuid4().hex}.tmp")
    try:
        archive.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tmp, "w") as tar:
            tar.add(local, arcname=".", filter=lambda info: None if _skip(info.name) else info)
        os.replace(tmp, archive)
        if commit is not None:
            commit()
    except Exception as exc:  # noqa: BLE001 - the job already finished; the next container just compiles again
        print(f"compile cache: saving {archive} failed: {exc}", flush=True)
        tmp.unlink(missing_ok=True)
        return saved_bytes
    print(f"compile cache: saved {size >> 20} MiB to {archive}", flush=True)
    return size


def _video(payload: dict, generators: str = "runpod_render.worker.fastvideo_generator",
           compile_cache: bool = False) -> dict:
    """`generators`: the module whose from_env() builds this container's model (RENDER_KIND picks it).
    `compile_cache`: carry compiled kernels between containers (the Function must also set COMPILE_ENV)."""
    global _runtime, _compile_bytes
    call_id = _begin(payload)
    archive = compile_archive(os.environ.get("RENDER_KIND", "t2v"))
    rendered = False
    try:
        if _runtime is None:
            import importlib

            from runpod_render.worker.runtime import WorkerRuntime

            if compile_cache and _compile_bytes is None:
                _compile_bytes = restore_compile_cache(archive)
            _runtime = WorkerRuntime(importlib.import_module(generators).from_env(),
                                     worker_id=os.environ.get("MODAL_TASK_ID"))
        # Same handler as RunPod; the FunctionCall id plays the RunPod job id (claim, manifest).
        result = _runtime.handle({"id": call_id, "input": payload["input"]})
        rendered = True
        return result
    except Exception as exc:  # noqa: BLE001 - the runtime already reported the failure to the control plane
        _retire_container()
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:2000]}
    finally:
        _end(call_id)
        if rendered and _compile_bytes is not None:  # after the job is done: never delays its callback
            _compile_bytes = save_compile_cache(archive, _compile_bytes, commit=cache.commit)


_VIDEO = {"image": video_image, "gpu": GPU, "volumes": {"/cache": cache}, "timeout": VIDEO_TIMEOUT_S,
              "max_containers": MAX_VIDEO_CONTAINERS, "scaledown_window": SCALEDOWN_S, "retries": 0}


@app.function(**_VIDEO, env={**_COMMON_ENV, **COMPILE_ENV, "RENDER_KIND": "t2v", "MODEL_ID": MODELS["t2v"][0],
                             "MODEL_REVISION": MODELS["t2v"][1]})
def fasth3_t2v(payload: dict) -> dict:
    return _video(payload, compile_cache=True)


@app.function(**_VIDEO, env={**_COMMON_ENV, **COMPILE_ENV, "RENDER_KIND": "omni", "MODEL_ID": MODELS["omni"][0],
                             "MODEL_REVISION": MODELS["omni"][1]})
def fasth3_omni(payload: dict) -> dict:
    return _video(payload, compile_cache=True)


# ---------------------------------------------------------------- realistic draft and 2K (B200)

_HQ = {"image": hq_image, "gpu": HQ_GPU, "cpu": 8, "memory": 262144, "volumes": {"/cache": cache},
       "timeout": HQ_TIMEOUT_S, "max_containers": MAX_HQ_CONTAINERS, "scaledown_window": HQ_SCALEDOWN_S,
       "retries": 0}
_HQ_GENERATORS = "runpod_render.worker.hq_generator"


@app.function(**_HQ, env={**_HQ_ENV, "RENDER_KIND": "real"})
def h3_real(payload: dict) -> dict:
    return _video(payload, _HQ_GENERATORS)


@app.function(**_HQ, env={**_HQ_ENV, "RENDER_KIND": "upscale"})
def h3_upscale_2k(payload: dict) -> dict:
    return _video(payload, _HQ_GENERATORS)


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


# ---------------------------------------------------------------- B200 self-test (paid; no control plane)

HQ_SMOKE_DIR = "/cache/drafts/hq-smoke"


@app.function(**{**_HQ, "max_containers": 1, "timeout": 1500}, env={**_HQ_ENV, "RENDER_KIND": "real"})
def hq_selftest_real(prompt: str, images: list[bytes], seed: int = 0) -> dict:
    """The real generator alone on reference pictures; keeps its draft in the Volume for hq_selftest_2k."""
    import shutil

    from runpod_render.contracts import RenderParams
    from runpod_render.worker import hq_generator
    from runpod_render.worker.runtime import FetchedReference

    out = Path(HQ_SMOKE_DIR)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    refs = []
    for i, data in enumerate(images):
        (out / f"ref{i}.jpg").write_bytes(data)
        refs.append(FetchedReference("image", out / f"ref{i}.jpg"))
    generator = hq_generator.from_env()
    result = generator.generate("real", RenderParams(prompt=prompt, seed=seed), refs, out)
    cache.commit()
    return {"load_s": round(generator.load_s, 1), "render_s": round(result.render_s, 1),
            "encode_s": round(result.encode_s, 1), "attention": generator.attention,
            "lossless_mb": round(result.lossless_path.stat().st_size / 1e6, 1), "video": result.video_path.read_bytes()}


@app.function(**{**_HQ, "max_containers": 1, "timeout": 1500}, env={**_HQ_ENV, "RENDER_KIND": "upscale"})
def hq_selftest_2k(prompt: str, kinds: list[str], seed: int = 0) -> dict:
    """The 2K generator on hq_selftest_real's lossless draft, once per kind (the second kind runs warm)."""
    import tempfile

    from runpod_render.contracts import RenderParams
    from runpod_render.worker import hq_generator
    from runpod_render.worker.runtime import FetchedReference

    cache.reload()
    draft = FetchedReference("video", Path(HQ_SMOKE_DIR) / "draft-lossless.mkv")
    generator = hq_generator.from_env()
    report = {"load_s": round(generator.load_s, 1)}
    for kind in kinds:
        with tempfile.TemporaryDirectory() as tmp:
            result = generator.generate(kind, RenderParams(prompt=prompt, seed=seed), [draft], Path(tmp))
            report[kind] = {"render_s": round(result.render_s, 1), "encode_s": round(result.encode_s, 1),
                            "video": result.video_path.read_bytes()}
    return report


@app.local_entrypoint()
def hq_smoke(refs: str, prompt_file: str, out: str, kinds: str = "real2k,fast2k", seed: int = 0) -> None:
    """`modal run modal_workers/app.py::hq_smoke --refs a.jpg,b.jpg --prompt-file p.txt --out dir/name`: one real
    draft, then each 2K kind on it. Paid: about $1.50-2 of B200 time."""
    import json

    prompt = Path(prompt_file).read_text().strip()
    started = time.time()
    real = hq_selftest_real.remote(prompt, [Path(p).read_bytes() for p in refs.split(",")], seed)
    Path(f"{out}-real.mp4").write_bytes(real.pop("video"))
    print("real:", real, f"{time.time() - started:.0f} s", flush=True)
    big = hq_selftest_2k.remote(prompt, kinds.split(","), seed)
    for kind in kinds.split(","):
        Path(f"{out}-{kind}.mp4").write_bytes(big[kind].pop("video"))
    Path(f"{out}.json").write_text(json.dumps({"real": real, "2k": big, "total_s": round(time.time() - started)},
                                              indent=1))
    print("2k:", big, f"total {time.time() - started:.0f} s")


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

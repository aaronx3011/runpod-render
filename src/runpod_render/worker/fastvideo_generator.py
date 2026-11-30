"""FastVideo-backed `Generator` for the RunPod worker.

One process serves one model (one RunPod endpoint per model). The model is loaded once,
at construction, from the RunPod model cache; `generate()` then maps each job's
`RenderParams` onto a FastVideo `GenerationRequest`.

Two models, selected per endpoint with `RENDER_KIND`:
- `t2v`: FastH3 8-Step V2 NVFP4 Consumer (text to video with audio).
- `omni`: FastH3 Omni NVFP4 QAD (Ref2VA: ordered image/video/audio references + prompt to video
  with audio). The repo is complete (it is its own base), so the RunPod model cache needs only it.

FastVideo is imported lazily inside `FastVideoGenerator.__init__`, so this module imports
on machines without FastVideo or a GPU (tests, the control plane).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from runpod_render.contracts import JobKind, RenderParams

from .runtime import FetchedReference, GenerationResult, InputError

log = logging.getLogger("runpod_render.worker.fastvideo")

# RunPod's model cache mounts Hugging Face snapshots here (HF hub cache layout).
DEFAULT_HF_CACHE = "/runpod-volume/huggingface-cache/hub"

T2V_MODEL_ID = "FastVideo/FastVideo-FastH3-8-Step-V2-NVFP4-Consumer"
OMNI_MODEL_ID = "FastVideo/FastH3-Omni-NVFP4-QAD"

# FastH3 8-Step V2: eight DMD forwards on a nine-point sigma grid. The checkpoint's
# trained ladder has eight rungs; FastVideo rejects any other grid for it.
T2V_GRID_POINTS = 9


# ---------------------------------------------------------------- snapshot discovery


@dataclass(frozen=True)
class Snapshot:
    path: Path
    revision: str  # HF commit hash (snapshot directory name) or MODEL_REVISION override


class SnapshotNotFound(RuntimeError):
    pass


def repo_cache_dir(model_id: str, hf_cache: str | os.PathLike[str]) -> Path:
    org, name = model_id.split("/", 1)
    return Path(hf_cache) / f"models--{org}--{name}"


def find_snapshot(model_id: str, *, hf_cache: str | os.PathLike[str] | None = None,
                  revision: str | None = None, model_dir: str | os.PathLike[str] | None = None) -> Snapshot:
    """Locate the model snapshot to load.

    Order: an explicit `model_dir` (env MODEL_DIR, for local GPU tests against a plain
    `hf download --local-dir` folder); else `{hf_cache}/models--{org}--{name}/snapshots/{rev}`
    where rev is `revision` if given, else the commit `refs/main` points to, else the only
    snapshot present. Several snapshots and no way to choose is an error, not a guess.
    """
    if model_dir:
        path = Path(model_dir)
        if not path.is_dir():
            raise SnapshotNotFound(f"MODEL_DIR {path} is not a directory")
        return Snapshot(path=path, revision=revision or path.name)

    repo = repo_cache_dir(model_id, hf_cache or DEFAULT_HF_CACHE)
    snapshots = repo / "snapshots"
    if not snapshots.is_dir():
        raise SnapshotNotFound(f"no cached snapshots for {model_id} under {repo}; "
                               "is the endpoint's model field set to this repo?")
    if revision:
        path = snapshots / revision
        if not path.is_dir():
            present = sorted(p.name for p in snapshots.iterdir() if p.is_dir())
            raise SnapshotNotFound(f"revision {revision} of {model_id} not cached (have: {present})")
        return Snapshot(path=path, revision=revision)

    ref = repo / "refs" / "main"
    if ref.is_file():
        rev = ref.read_text().strip()
        if (snapshots / rev).is_dir():
            return Snapshot(path=snapshots / rev, revision=rev)
    present = sorted(p for p in snapshots.iterdir() if p.is_dir())
    if len(present) == 1:
        return Snapshot(path=present[0], revision=present[0].name)
    raise SnapshotNotFound(f"{len(present)} snapshots of {model_id} under {snapshots} and no refs/main; "
                           "set MODEL_REVISION")


# ---------------------------------------------------------------- per-model settings


def t2v_generator_config(model_path: Path) -> dict[str, Any]:
    """`generator:` section of cloud/fasth3_pro6000.yaml: one RTX PRO 6000, everything resident."""
    return {
        "model_path": str(model_path),
        "engine": {
            "num_gpus": 1,
            "use_fsdp_inference": False,
            "quantization": {"transformer_quant": "NVFP4", "layer_profile": "h3_dit_vsa"},
            "parallelism": {"tp_size": 1, "sp_size": 1},
            "offload": {
                "dit": False,
                "dit_layerwise": False,
                "text_encoder": _env_bool("OFFLOAD_TEXT_ENCODER", False),  # OOM fallback: true
                "image_encoder": True,
                "vae": _env_bool("OFFLOAD_VAE", False),  # OOM fallback: true
                "pin_cpu_memory": True,
                "lazy_module_load": False,
            },
            "compile": {"enabled": False, "vae_enabled": True},
        },
        "pipeline": {
            "workload_type": "t2v",
            "experimental": {
                "attention_backend": "VIDEO_SPARSE_ATTN_H3",
                "inference_torch_compile": False,
                "h3_sequential_load": False,
            },
        },
    }


def t2v_request(params: RenderParams, references: list[FetchedReference], out_dir: Path,
                model_dir: Path | None = None) -> dict[str, Any]:
    """A `GenerationRequest` mapping (FastVideo parses it with `parse_config`).

    Passing a mapping rather than the dataclass keeps unset fields "not explicit", so the
    checkpoint's own defaults (scheduler ladder, shifts) still apply.
    """
    if references:
        raise InputError("t2v takes no references")
    steps = params.num_inference_steps or T2V_GRID_POINTS
    if steps != T2V_GRID_POINTS:
        raise InputError(f"FastH3 8-Step V2 needs num_inference_steps={T2V_GRID_POINTS} (got {steps})")
    return {
        "prompt": params.prompt,
        "negative_prompt": params.negative_prompt,
        "sampling": {
            "height": params.height,
            "width": params.width,
            "num_frames": params.num_frames,
            "fps": params.fps,
            "num_inference_steps": steps,
            "guidance_scale": 1.0,
            "batch_cfg": False,
            "seed": params.seed,
        },
        "output": {
            "output_path": str(out_dir),
            "output_video_name": "video",
            "save_video": True,
            "return_frames": False,
        },
    }


def t2v_env(snapshot: Path) -> dict[str, str]:
    """Env the t2v pipeline reads from the snapshot (set before the model loads)."""
    table = snapshot / "transformer" / "adaln_tables.pt"
    return {"FASTVIDEO_H3_ADALN_TABLE": str(table)} if table.is_file() else {}


# ---------------------------------------------------------------- Omni (Ref2VA)

OMNI_CONTRACT = "fastvideo_inference.json"
# What FastVideo's Ref2VA pipeline loads (examples/inference/basic/basic_fasth3_omniref_pdd.py). The repo also
# carries a plain `transformer/` (40 GB) that Ref2VA never uses; the composed directory leaves it out.
OMNI_COMPONENTS = ("transformer_ref", "scheduler", "audio_scheduler", "text_encoder", "tokenizer", "processor",
                   "vae", "audio_vae")
OMNI_MANIFESTS = ("modular_model_index.json", "model_index.json")
OMNI_DECODER = "vae_decoder_nvfp4/decoder-nvfp4.safetensors"
DEFAULT_OMNI_COMPOSED_DIR = "/tmp/fasth3-omni-composed"

# The rtx-pro-6000 profile of basic_fasth3_omniref_pdd.py (= cloud/vast_omni.sh): FP4 sparse attention
# with an FP8 dense prefix, as the QAD checkpoint was trained.
OMNI_ENV = {
    "FASTVIDEO_ATTENTION_BACKEND": "VIDEO_SPARSE_ATTN_H3",
    "FASTVIDEO_H3_VSA_FP4": "1",
    "FASTVIDEO_H3_VSA_FP4_PREFIX": "fp8",
    "FASTVIDEO_H3_VSA_FP4_TWO_LEVEL_P": "1",
    "FASTVIDEO_H3_VSA_FP4_K_SMOOTH": "1",
    "FASTVIDEO_H3_GATE_CHUNK_ROWS": "8192",
    "FASTVIDEO_MINIMAX_H3_FUSIONS": "all",
    "FASTVIDEO_VSA_TRITON": "1",
    "FASTVIDEO_VSA_PTX_BLACKWELL": "0",
    "FASTVIDEO_FA4": "0",
    "FASTVIDEO_H3_VAE_TILE_BATCH": "8",
}


def _link(destination: Path, source: Path) -> None:
    if not source.exists():
        raise SnapshotNotFound(f"Omni snapshot is missing {source.name} ({source})")
    if destination.is_symlink() or destination.exists():
        if destination.is_symlink() and destination.resolve() == source.resolve():
            return
        if destination.is_dir() and not destination.is_symlink():
            shutil.rmtree(destination)
        else:
            destination.unlink()
    destination.symlink_to(source, target_is_directory=source.is_dir())


def omni_model_dir(snapshot: Path) -> Path:
    """Compose the Ref2VA model directory: symlinks into the (read-only) cached snapshot."""
    composed = Path(os.environ.get("OMNI_COMPOSED_DIR") or DEFAULT_OMNI_COMPOSED_DIR)
    composed.mkdir(parents=True, exist_ok=True)
    for name in (*OMNI_COMPONENTS, OMNI_CONTRACT):
        _link(composed / name, snapshot / name)
    manifest = next((m for m in OMNI_MANIFESTS if (snapshot / m).is_file()), None)
    if manifest is None:
        raise SnapshotNotFound(f"Omni snapshot {snapshot} has no {' or '.join(OMNI_MANIFESTS)}")
    _link(composed / manifest, snapshot / manifest)
    return composed


def omni_contract(model_dir: Path) -> dict[str, Any]:
    contract = json.loads((model_dir / OMNI_CONTRACT).read_text(encoding="utf-8"))
    if contract.get("model_type") != "ref2va":
        raise SnapshotNotFound(f"{model_dir / OMNI_CONTRACT} is not a Ref2VA contract")
    return contract


def omni_env(snapshot: Path) -> dict[str, str]:
    env = dict(OMNI_ENV)
    decoder = snapshot / OMNI_DECODER
    if decoder.is_file():
        env["FASTVIDEO_H3_VAE_NVFP4_DECODER"] = str(decoder)
    return env


def omni_generator_config(model_dir: Path) -> dict[str, Any]:
    """`generator:` of cloud/fasth3_omni_pro6000.yaml: encoder, DiT and decoder all resident on 96 GB."""
    experimental: dict[str, Any] = {
        "attention_backend": "VIDEO_SPARSE_ATTN_H3",
        "h3_vsa_fp4": {"enabled": True, "prefix_precision": "fp8", "two_level_p": True, "smooth_k": True},
        "video_decode_backend": "h3-vae",
        "h3_sequential_load": False,
    }
    decoder = (model_dir / "vae").resolve().parent / OMNI_DECODER
    if decoder.is_file():
        experimental["h3_vae_nvfp4_decoder"] = str(decoder)
    return {
        "model_path": str(model_dir),
        "engine": {
            "num_gpus": 1,
            "use_fsdp_inference": False,
            "quantization": {"transformer_quant": "NVFP4", "layer_profile": "h3_dit_vsa"},
            "parallelism": {"tp_size": 1, "sp_size": 1},
            "offload": {
                "dit": False,
                "dit_layerwise": False,
                "text_encoder": _env_bool("OFFLOAD_TEXT_ENCODER", False),  # OOM fallback: true
                "vae": _env_bool("OFFLOAD_VAE", False),
                "pin_cpu_memory": True,
                "lazy_module_load": False,
            },
        },
        "pipeline": {
            "workload_type": "i2v",
            "components": {"override_pipeline_cls_name": "MiniMaxH3Ref2VAModularPipeline"},
            "vae_tiling": True,
            "experimental": experimental,
        },
    }


def omni_request(params: RenderParams, references: list[FetchedReference], out_dir: Path,
                 model_dir: Path | None = None) -> dict[str, Any]:
    if not references:
        raise InputError("omni needs at least one reference")
    plain = [r for r in references if r.media_type != "continuation"]
    if len(plain) < len(references) - 1:
        raise InputError("at most one continuation clip")
    if not plain or all(r.media_type == "audio" for r in plain):
        raise InputError("Omni needs at least one image or video reference (audio and a continuation clip "
                         "do not count)")
    steps = omni_contract(model_dir)["num_inference_steps"] if model_dir else 8
    if params.num_inference_steps not in (None, steps):
        raise InputError(f"FastH3 Omni runs the contract's {steps} fused blocks (got {params.num_inference_steps})")
    return {
        "prompt": params.prompt,
        "negative_prompt": params.negative_prompt,
        # A `continuation` entry is the end of an earlier render; FastVideo regenerates it as the new video's start.
        "inputs": {"references": [{"source": str(r.path), "media_type": r.media_type} for r in references]},
        "sampling": {
            "height": params.height,
            "width": params.width,
            "num_frames": params.num_frames,
            "fps": params.fps,
            "num_inference_steps": steps,
            "guidance_scale": 1.0,
            "batch_cfg": False,
            "seed": params.seed,
        },
        "output": {
            "output_path": str(out_dir),
            "output_video_name": "video",
            "save_video": True,
            "return_frames": False,
        },
    }


@dataclass(frozen=True)
class ModelSpec:
    kind: JobKind
    model_id: str
    generator_config: Callable[[Path], dict[str, Any]]
    build_request: Callable[[RenderParams, list[FetchedReference], Path, Path], dict[str, Any]]
    snapshot_env: Callable[[Path], dict[str, str]] = lambda _snapshot: {}
    # Turns the cached snapshot into the directory FastVideo loads (default: the snapshot itself).
    model_dir: Callable[[Path], Path] = lambda snapshot: snapshot


MODEL_SPECS: dict[JobKind, ModelSpec] = {
    JobKind.T2V: ModelSpec(kind=JobKind.T2V, model_id=T2V_MODEL_ID, generator_config=t2v_generator_config,
                           build_request=t2v_request, snapshot_env=t2v_env),
    JobKind.OMNI: ModelSpec(kind=JobKind.OMNI, model_id=OMNI_MODEL_ID, generator_config=omni_generator_config,
                            build_request=omni_request, snapshot_env=omni_env, model_dir=omni_model_dir),
}


# ---------------------------------------------------------------- generator


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    return default if raw is None else raw.strip().lower() in {"1", "true", "yes", "on"}


class FastVideoGenerator:
    """Loads one FastVideo model at construction and renders jobs of that kind."""

    def __init__(self, kind: JobKind | str = JobKind.T2V, *, model_id: str | None = None,
                 hf_cache: str | None = None, revision: str | None = None, model_dir: str | None = None,
                 video_generator_factory: Callable[[dict[str, Any]], Any] | None = None) -> None:
        kind = JobKind(kind)
        if kind not in MODEL_SPECS:
            raise NotImplementedError(f"no FastVideo generator for kind {kind.value!r}")
        self.spec = MODEL_SPECS[kind]
        self.kind = kind
        self.snapshot = find_snapshot(model_id or self.spec.model_id, hf_cache=hf_cache, revision=revision,
                                      model_dir=model_dir)
        self.model_revision = self.snapshot.revision

        for key, value in self.spec.snapshot_env(self.snapshot.path).items():
            os.environ.setdefault(key, value)  # an explicit env var wins

        self.model_dir = self.spec.model_dir(self.snapshot.path)
        config = self.spec.generator_config(self.model_dir)
        factory = video_generator_factory or _default_factory
        log.info("loading %s @ %s from %s", self.spec.model_id, self.model_revision, self.snapshot.path)
        t0 = time.monotonic()
        self._vg = factory(config)
        self.load_s = time.monotonic() - t0
        log.info("model loaded in %.1fs", self.load_s)

    def generate(self, kind: str, params: RenderParams, references: list[FetchedReference],
                 out_dir: Path) -> GenerationResult:
        if JobKind(kind) != self.kind:
            raise InputError(f"this endpoint serves {self.kind.value}, job is {kind}")
        request = self.spec.build_request(params, references, out_dir, self.model_dir)
        t0 = time.monotonic()
        result = self._vg.generate(request)
        render_s = time.monotonic() - t0
        if isinstance(result, list):  # prompt-batch expansion; we always send one prompt
            result = result[0]
        produced = getattr(result, "video_path", None)
        if not produced or not Path(produced).is_file():
            raise RuntimeError(f"FastVideo returned no video file (video_path={produced!r})")
        target = out_dir / "video.mp4"
        if Path(produced) != target:
            shutil.move(produced, target)
        return GenerationResult(video_path=target, render_s=render_s)


def _default_factory(config: dict[str, Any]) -> Any:
    from fastvideo import VideoGenerator  # heavy: torch, CUDA, kernels

    return VideoGenerator.from_config(config)


def from_env() -> FastVideoGenerator:
    """Build the generator from the worker's environment (see worker/README.md)."""
    return FastVideoGenerator(
        os.environ.get("RENDER_KIND", JobKind.T2V.value),
        model_id=os.environ.get("MODEL_ID") or None,
        hf_cache=os.environ.get("HF_CACHE_ROOT") or None,
        revision=os.environ.get("MODEL_REVISION") or None,
        model_dir=os.environ.get("MODEL_DIR") or None,
    )

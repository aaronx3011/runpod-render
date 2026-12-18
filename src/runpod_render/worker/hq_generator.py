"""B200 generators of the realistic / 2K workflow (docs/realistic-2k.md).

Two models, one per endpoint, selected with `RENDER_KIND`:

- `real` (`RealGenerator`): the hyper-realistic 768p draft with audio. MiniMax-H3 Ref2VA with the community
  fine-tune Singularity v2 as its transformer and fal's Realism People LoRA merged in (scale 1.0), 50 steps,
  cuDNN attention. References (images, videos, audio) as for Omni; at least one image or video.
  Writes `video.mp4` (with audio) and `draft-lossless.mkv` (RGB, lossless, same audio) for the 2K step.
- `upscale` (`UpscaleGenerator`, kinds `real2k` and `fast2k`): NVIDIA's Open-H3-Regenerate-2K, standard forward,
  on one draft video (the job's single video reference) -> 2560x1440, 121 frames, with the draft's audio put back.
  A vertical draft (taller than wide) gives 1440x2560: the same grids turned on their side (`SIZE_PRESETS`).
  `real2k`: refine at 768p from noise 0.7, then upscale and refine at 2K from 0.7, both with NVIDIA's LoRA plus the
  Realism LoRA (0.8). `fast2k`: one 2K pass from 0.7 with NVIDIA's LoRA alone.

Both load once per process. They need the image modal_workers/app.py builds for them (torch 2.11 / CUDA 13,
diffusers at a pinned main commit, NVlabs/Sana's Open-H3-Regenerate-2K code at SANA_CODE) and the weights under
HQ_ROOT (see `hq_weights.py`). Heavy imports happen inside the classes, so this module imports anywhere.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from runpod_render.contracts import (
    REAL_MODEL_REVISION,
    REAL_SIZES,
    UPSCALE_INPUT_SIZE,
    UPSCALE_MODEL_REVISION,
    JobKind,
    RenderParams,
)

from .runtime import FetchedReference, GenerationResult, InputError

log = logging.getLogger("runpod_render.worker.hq")

# Weights layout under HQ_ROOT (filled by hq_weights.prepare):
REGEN2K_DIR = "regen2k"  # Efficient-Large-Model/Open-H3-Regenerate-2K (base_model/, latent_upsampler/, LoRA)
SINGULARITY_DIR = "h3sing"  # the Ref2VA pipeline with Singularity as transformer_ref (other parts linked)
REALISM_LORA = "loras/h3-realism-people-t2v-i2v-r2v.safetensors"
DEFAULT_HQ_ROOT = "/cache"
DEFAULT_SANA_CODE = "/opt/sana/models/Open-H3-Regenerate-2K"

# The recipe (measured on Yuna / Camila, 2026-12-08): see docs/realistic-2k.md.
REAL_STEPS = 50
REAL_LORA_SCALE = 1.0
REAL_FRAMES = 124  # 5.2 s: what the 2K step takes (121 frames + the VAE's 3 padding frames)
UPSCALE_LORA_SCALE = 0.8
UPSCALE_START_SIGMA = 0.7
UPSCALE_VAE_SEED = 42
FPS = 24
# Open-H3-Regenerate-2K's size presets, as (height, width, rows kept after decoding) like its RESOLUTIONS table.
# Its own presets are landscape only; "768v" and "2kv" are the same grids turned on their side for 9:16 drafts.
# The transformer and the latent upscaler take any shape; only the preset tables (and the upscaler's two-pass rule,
# which compares heights) assume 16:9, so the worker keeps its own table and upscales itself.
SIZE_PRESETS = {"768p": (768, 1344, 768), "2k": (1440, 2560, 1440),
                "768v": (1344, 768, 1344), "2kv": (2560, 1440, 2560)}
# fal's Realism LoRA trigger word: the first line of every prompt that runs with the LoRA (the tested prompts did).
REALISM_TRIGGER = "r34l1sm"


def with_trigger(prompt: str) -> str:
    return prompt if prompt.lstrip().startswith(REALISM_TRIGGER) else f"{REALISM_TRIGGER}\n{prompt}"


def _paths() -> tuple[Path, Path]:
    return Path(os.environ.get("HQ_ROOT", DEFAULT_HQ_ROOT)), Path(os.environ.get("SANA_CODE", DEFAULT_SANA_CODE))


def load_lora_converter(sana_code: Path):
    """NVIDIA's ComfyUI-layout H3 LoRA -> diffusers converter (IC/ref2va_ic/sharp.py), loaded by path: it splits
    the fused qkv factors into to_q / to_k / to_v and returns {module name: (A, B)}."""
    spec = importlib.util.spec_from_file_location("ic_sharp", sana_code / "IC" / "ref2va_ic" / "sharp.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.convert


def check_draft_params(params: RenderParams) -> None:
    if (params.width, params.height) not in REAL_SIZES:
        raise InputError("this workflow renders 1344x768 or 768x1344 (vertical) only")
    if params.num_frames != REAL_FRAMES:
        raise InputError(f"this workflow renders {REAL_FRAMES} frames (5.2 s) only")


def _ffmpeg(*args: str, data: bytes | None = None) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], input=data, check=True)


def video_size(path: Path) -> tuple[int, int]:
    """(width, height) of a video's first video stream."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                          "-of", "csv=p=0:s=x", str(path)], capture_output=True, text=True, check=True).stdout
    width, height = (int(x) for x in out.strip().splitlines()[0].split("x")[:2])
    return width, height


def upscale_presets(draft_size: tuple[int, int]) -> tuple[str, str]:
    """The (768p, 2K) presets for a draft: vertical ones when it is taller than wide."""
    width, height = draft_size
    return ("768v", "2kv") if height > width else ("768p", "2k")


class RealGenerator:
    """Singularity + Realism LoRA Ref2VA draft (kind `real`)."""

    def __init__(self, model_revision: str = REAL_MODEL_REVISION) -> None:
        import torch
        from diffusers import ComponentsManager, ModularPipeline

        self.model_revision = model_revision
        root, code = _paths()
        base = str(root / SINGULARITY_DIR)
        started = time.monotonic()
        manager = ComponentsManager()
        manager.enable_auto_cpu_offload(device="cuda")  # a B200 holds all of it; nothing is evicted in practice
        self.pipe = ModularPipeline.from_pretrained(base, workflow="ref2va", components_manager=manager)
        self.pipe.load_components(dtype=torch.bfloat16, pretrained_model_name_or_path=base)
        model = self.pipe.transformer_ref
        linears, curves = load_lora_converter(code)(str(root / REALISM_LORA))
        if curves:
            raise RuntimeError(f"unexpected LoRA curves in the Realism LoRA: {len(curves)}")
        with torch.no_grad():  # merged once: W += scale * B @ A
            for name, (a, b) in linears.items():
                weight = model.get_submodule(name).weight
                merged = weight.to("cuda").float() + REAL_LORA_SCALE * (b.to("cuda") @ a.to("cuda"))
                weight.copy_(merged.to(weight.dtype).to(weight.device))
        self.attention = "_native_cudnn"
        model.set_attention_backend(self.attention)
        self.load_s = time.monotonic() - started
        log.info("REAL loaded in %.0f s (%d LoRA linears)", self.load_s, len(linears))

    def _references(self, references: list[FetchedReference]) -> list[Any]:
        from diffusers.modular_pipelines.minimax_h3 import (
            MiniMaxH3AudioReference,
            MiniMaxH3ImageReference,
            MiniMaxH3VideoReference,
        )

        loaders = {"image": MiniMaxH3ImageReference, "video": MiniMaxH3VideoReference,
                   "audio": MiniMaxH3AudioReference}
        if any(ref.media_type not in loaders for ref in references):
            raise InputError("real jobs take image, video and audio references (no continuation)")
        if not any(ref.media_type in ("image", "video") for ref in references):
            raise InputError("real jobs need at least one image or video reference")
        try:
            return [loaders[ref.media_type].from_file(ref.path) for ref in references]
        except (ValueError, OSError) as exc:
            raise InputError(f"could not read a reference: {exc}") from exc

    def _run(self, params: RenderParams, refs: list[Any]) -> dict:
        import torch

        return self.pipe(prompt=with_trigger(params.prompt), references=refs, num_frames=params.num_frames,
                         height=params.height, width=params.width, num_inference_steps=REAL_STEPS,
                         generator=torch.Generator().manual_seed(params.seed),
                         output=["videos", "audio", "sampling_rate"])

    def generate(self, kind: str, params: RenderParams, references: list[FetchedReference],
                 out_dir: Path) -> GenerationResult:
        import numpy as np
        import torch
        from diffusers.utils.export_utils import encode_video

        if kind != JobKind.REAL:
            raise InputError(f"this endpoint renders real jobs, not {kind}")
        check_draft_params(params)
        refs = self._references(references)
        started = time.monotonic()
        try:
            result = self._run(params, refs)
        except Exception as exc:  # cuDNN attention refused this shape: fall back to PyTorch's own choice for good
            if self.attention == "native" or "out of memory" in str(exc).lower():
                raise
            log.warning("attention %s failed (%r); falling back to native", self.attention, exc)
            self.attention = "native"
            self.pipe.transformer_ref.set_attention_backend("native")
            started = time.monotonic()
            result = self._run(params, refs)
        torch.cuda.synchronize()
        render_s = time.monotonic() - started

        started = time.monotonic()
        video_path, lossless_path = out_dir / "video.mp4", out_dir / "draft-lossless.mkv"
        encode_video(result["videos"][0], fps=FPS, output_path=str(video_path), audio=result["audio"][0],
                     audio_sample_rate=result["sampling_rate"])
        frames = result["videos"][0]
        if isinstance(frames, list):
            frames = np.stack([np.asarray(im.convert("RGB")) for im in frames])
        elif isinstance(frames, torch.Tensor):
            frames = frames.detach().cpu().numpy()
        else:
            frames = np.asarray(frames)
        if frames.ndim == 4 and frames.shape[-1] != 3 and frames.shape[1] == 3:
            frames = frames.transpose(0, 2, 3, 1)
        if frames.dtype != np.uint8:
            frames = (np.clip(frames.astype(np.float32), 0, 1) * 255).round().astype(np.uint8)
        _, height, width, _ = frames.shape
        # The 2K hand-off: lossless RGB plus the viewing copy's audio, so the upscale reads no compression artefacts.
        _ffmpeg("-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-",
                "-i", str(video_path), "-map", "0:v", "-map", "1:a?", "-c:v", "libx264rgb", "-qp", "0",
                "-preset", "veryfast", "-c:a", "copy", str(lossless_path), data=frames.tobytes())
        return GenerationResult(video_path=video_path, render_s=render_s, encode_s=time.monotonic() - started,
                                lossless_path=lossless_path)


class UpscaleGenerator:
    """Open-H3-Regenerate-2K, standard forward (kinds `real2k` and `fast2k`)."""

    def __init__(self, model_revision: str = UPSCALE_MODEL_REVISION) -> None:
        import torch

        self.model_revision = model_revision
        root, code = _paths()
        sys.path.insert(0, str(code))
        from open_h3 import adapters
        from open_h3.pipeline import Pipeline

        self.weights = root / REGEN2K_DIR
        self.base = self.weights / "base_model"
        started = time.monotonic()
        realism, curves = load_lora_converter(code)(str(root / REALISM_LORA))
        if curves:
            raise RuntimeError(f"unexpected LoRA curves in the Realism LoRA: {len(curves)}")
        merger_init = adapters.StageMerger.__init__

        def with_realism(merger, model, stages, device, resident=False):
            # A second LoRA stage: NVIDIA's refine LoRA plus the Realism LoRA, swapped in per job like "refine".
            stages["refine_real"] = list(stages["refine"]) + [(realism, UPSCALE_LORA_SCALE)]
            merger_init(merger, model, stages, device, resident)

        adapters.StageMerger.__init__ = with_realism
        try:
            torch.cuda.set_device(0)
            # The standard forward has no CUDA graphs keyed to a shape, so one load serves 768p and 2K passes.
            self.pipe = Pipeline(self.weights, self.base, fwd="standard", start_sigma=UPSCALE_START_SIGMA,
                                 resolution="768p", vae="standard")
        finally:
            adapters.StageMerger.__init__ = merger_init
        # encode_video reads the draft size from these tables: add the vertical canvas beside the landscape one.
        from open_h3 import pipeline as op
        width, height = UPSCALE_INPUT_SIZE
        op.INPUT_SIZES.setdefault("768v", (height, width))
        op.NATIVE_SHAPES.setdefault("768v", (24, 37, width // 16, height // 16))
        self.load_s = time.monotonic() - started
        log.info("2K loaded in %.0f s", self.load_s)

    def _refine(self, latent, text, resolution: str, sigma: float, stage: str, seed: int):
        from open_h3 import upscaler
        from open_h3.sigmas import shifted_grid

        pipe = self.pipe
        height, width, pipe.keep_rows = SIZE_PRESETS[resolution]
        target = pipe.target_shape = (24, 37, height // 16, width // 16)
        pipe.sigmas = shifted_grid(sigma, 3)
        # Pipeline.upscale, minus its two-pass rule for targets above 2K: that rule compares heights with the
        # landscape 2K grid, so it would send a vertical 2K target through a landscape pass first.
        latent = latent.to(pipe.device)
        if tuple(latent.shape) == target:
            low = latent.float()
        else:
            low = upscaler.upscale(pipe.node, latent, target).to(pipe.device)
        pipe.set_stage(stage)
        return pipe.refine(low, text, seed)

    def generate(self, kind: str, params: RenderParams, references: list[FetchedReference],
                 out_dir: Path) -> GenerationResult:
        import torch
        from open_h3.pipeline import encode_mp4, encode_prompt, encode_video

        if kind not in (JobKind.REAL2K, JobKind.FAST2K):
            raise InputError(f"this endpoint renders real2k and fast2k jobs, not {kind}")
        videos = [ref for ref in references if ref.media_type == "video"]
        if len(videos) != 1 or len(references) != 1:
            raise InputError("a 2K job takes exactly one video reference: the 768p draft")
        draft = videos[0].path
        started = time.monotonic()
        try:
            draft_size = video_size(draft)
            small, big = upscale_presets(draft_size)
            native = encode_video(self.base, draft, small, UPSCALE_VAE_SEED)
        except (ValueError, IndexError, subprocess.CalledProcessError) as exc:
            raise InputError(f"could not read the draft video: {exc}") from exc
        # The draft decides the orientation; the job's size only says what the client expected.
        if upscale_presets((params.width, params.height)) != (small, big):
            log.warning("the draft is %dx%d but the job says %dx%d: following the draft", *draft_size,
                        params.width, params.height)
        text = encode_prompt(self.base, with_trigger(params.prompt) if kind == JobKind.REAL2K else params.prompt)
        if kind == JobKind.REAL2K:
            latent = self._refine(native, text, small, UPSCALE_START_SIGMA, "refine_real", params.seed)
            latent = self._refine(latent, text, big, UPSCALE_START_SIGMA, "refine_real", params.seed)
        else:
            latent = self._refine(native, text, big, UPSCALE_START_SIGMA, "refine", params.seed)
        frames = self.pipe.decode(latent)
        torch.cuda.synchronize()
        render_s = time.monotonic() - started
        del latent, native

        started = time.monotonic()
        silent, video_path = out_dir / "2k-silent.mp4", out_dir / "video.mp4"
        encode_mp4(frames, silent, fps=FPS)
        del frames
        torch.cuda.empty_cache()
        # The 2K passes make no sound: carry the draft's audio over (cut to the 121 frames).
        _ffmpeg("-i", str(silent), "-i", str(draft), "-map", "0:v", "-map", "1:a?", "-c:v", "copy", "-c:a", "aac",
                "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(video_path))
        return GenerationResult(video_path=video_path, render_s=render_s, encode_s=time.monotonic() - started)


def from_env() -> RealGenerator | UpscaleGenerator:
    """RENDER_KIND=real or upscale; MODEL_REVISION overrides the revision string the endpoint reports."""
    kind = os.environ.get("RENDER_KIND", "")
    revision = os.environ.get("MODEL_REVISION")
    if kind == "real":
        return RealGenerator(revision or REAL_MODEL_REVISION)
    if kind == "upscale":
        return UpscaleGenerator(revision or UPSCALE_MODEL_REVISION)
    raise ValueError(f"RENDER_KIND must be real or upscale, not {kind!r}")

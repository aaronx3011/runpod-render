"""Wire contracts shared by the control plane, the RunPod worker and the dev stack.

Every payload that crosses a process boundary is defined here, so the worker and the
control plane can be built in parallel against the same shapes. Bump SCHEMA_VERSION on
any breaking change and keep the worker tolerant of one version back.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator

SCHEMA_VERSION = 1

# Hard limits enforced at submit time (decision #482). The worker re-checks them.
MAX_WIDTH = 1344
MAX_HEIGHT = 1344  # vertical 9:16 video (768x1344, 480x832); every job stays within MAX_PIXELS
MAX_PIXELS = 1344 * 768
DEFAULT_HEIGHT = 768  # a request without a size renders 1344x768 landscape
# FastH3 (MiniMax-H3) generates 5-15 s at 24 fps on the causal-VAE grid `17 * n + 5`:
# 124 frames (5.2 s) to 362 frames (15.1 s). FastVideo rejects anything off that grid.
MIN_FRAMES = 124
MAX_FRAMES = 362
FRAMES_PER_CHUNK = 17
FRAMES_REMAINDER = 5
# FastVideo's MiniMax-H3 Ref2VA limits: 9 images, 3 videos, 3 audio clips, 12 in all.
MAX_REFERENCES = 12
MAX_REFERENCES_BY_TYPE = {"image": 9, "video": 3, "audio": 3}
# A continuation clip (the end of an earlier render) is not a reference: at most one, outside the limits above.
# FastVideo needs it at 24 fps with 5, 22 or 39 frames on the target canvas.
MAX_CONTINUATIONS = 1
CONTINUATION_FRAMES = (5, 22, 39)


def aligned_frames(num_frames: int) -> int:
    """Round up to the next frame count FastH3 accepts (`17 * n + 5`)."""
    while num_frames % FRAMES_PER_CHUNK != FRAMES_REMAINDER:
        num_frames += 1
    return num_frames


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class JobKind(StrEnum):
    T2V = "t2v"
    OMNI = "omni"
    # MiniMax-H3-Image (docs/image-jobs.md): rendered by the h3image worker, which makes no callbacks.
    T2I = "t2i"
    EDIT = "edit"
    # The 2K workflow (docs/realistic-2k.md), on B200s. REAL: hyper-realistic 768p draft with audio from references
    # (MiniMax-H3 Ref2VA fine-tune Singularity + the Realism LoRA). REAL2K / FAST2K: NVIDIA's Open-H3-Regenerate-2K
    # turns one 768p draft (a REAL, t2v or omni job, or an uploaded video) into 2560x1440 with the draft's audio;
    # REAL2K adds the Realism LoRA and a 768p refine first, FAST2K is one plain 2K pass.
    REAL = "real"
    REAL2K = "real2k"
    FAST2K = "fast2k"


IMAGE_KINDS = frozenset({JobKind.T2I, JobKind.EDIT})
UPSCALE_KINDS = frozenset({JobKind.REAL2K, JobKind.FAST2K})
# Jobs on the B200 endpoints: their own caps and lanes, apart from the FastH3 video and image families.
HQ_KINDS = frozenset({JobKind.REAL}) | UPSCALE_KINDS
# Kinds that take reference uploads.
REFERENCE_KINDS = frozenset({JobKind.OMNI, JobKind.EDIT, JobKind.REAL}) | UPSCALE_KINDS
# The draft canvas the 2K model upscales (MiniMax-H3 768P) and what it outputs, landscape (16:9) by default.
UPSCALE_INPUT_SIZE = (1344, 768)
UPSCALE_OUTPUT_SIZE = (2560, 1440)
# Each 2K draft size and its 2K output: the landscape canvas, and the same grid turned on its side for vertical
# (9:16) video. Open-H3-Regenerate-2K's presets are landscape, but its transformer and latent upscaler take any
# shape on the 16-pixel grid; the worker adds the vertical presets.
UPSCALE_SIZES = {UPSCALE_INPUT_SIZE: UPSCALE_OUTPUT_SIZE, UPSCALE_INPUT_SIZE[::-1]: UPSCALE_OUTPUT_SIZE[::-1]}
# What a real draft (and so a 2K job's draft) may be: MiniMax-H3 supports both (its model card lists 9:16).
REAL_SIZES = frozenset(UPSCALE_SIZES)
# What the B200 workers load; the control plane's MODEL_REVISION_REAL / MODEL_REVISION_2K default to these.
REAL_MODEL_REVISION = "singularity-v2@1259cf1+realism-lora"
UPSCALE_MODEL_REVISION = "open-h3-regenerate-2k@b4f2361"


class Provider(StrEnum):
    """Where a job's GPU work runs. Both run side by side; each has its own endpoints and caps."""

    RUNPOD = "runpod"  # RunPod Serverless (worker/, h3image/)
    MODAL = "modal"  # Modal (modal_workers/app.py), the same workers on Modal Functions


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class AttemptStatus(StrEnum):
    SUBMITTING = "submitting"  # row written, /run not yet acknowledged
    SUBMITTED = "submitted"  # RunPod returned a job id
    UNCERTAIN = "uncertain"  # /run timed out or errored ambiguously; must be reconciled, never resubmitted blindly
    RUNNING = "running"  # worker claimed it
    COMPLETED = "completed"
    FAILED = "failed"
    STALE = "stale"  # superseded by a newer attempt (lease expired / cancelled); its fencing token is dead


class Stage(StrEnum):
    CLAIMED = "claimed"
    FETCHING_INPUTS = "fetching_inputs"
    RENDERING = "rendering"
    ENCODING = "encoding"
    UPLOADING = "uploading"


# ---------------------------------------------------------------- render inputs


class ReferenceInput(_Strict):
    """An Omni reference (ordered). The worker downloads it from a presigned GET URL."""

    media_type: Literal["image", "video", "audio", "continuation"]
    url: HttpUrl
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    # MIME type of the bytes; the worker names the local file after it (decoders sniff by extension).
    content_type: str = "application/octet-stream"


class RenderParams(_Strict):
    prompt: Annotated[str, Field(min_length=1, max_length=4000)]
    negative_prompt: Annotated[str, Field(max_length=4000)] = ""
    width: Annotated[int, Field(ge=64, le=MAX_WIDTH, multiple_of=16)] = MAX_WIDTH
    height: Annotated[int, Field(ge=64, le=MAX_HEIGHT, multiple_of=16)] = DEFAULT_HEIGHT
    num_frames: Annotated[int, Field(ge=MIN_FRAMES, le=MAX_FRAMES)] = MIN_FRAMES
    fps: Annotated[int, Field(ge=1, le=60)] = 24
    # None = the model contract's default (FastH3 t2v: 9 sigma points; Omni: contract num_inference_steps).
    num_inference_steps: Annotated[int, Field(ge=1, le=64)] | None = None
    seed: Annotated[int, Field(ge=0, le=2**32 - 1)] = 1000

    @field_validator("height")
    @classmethod
    def _within_pixel_budget(cls, height: int, info) -> int:
        width = info.data.get("width")
        if width is not None and width * height > MAX_PIXELS:
            raise ValueError(f"{width}x{height} is more than {MAX_PIXELS} pixels (1344x768)")
        return height

    @field_validator("num_frames")
    @classmethod
    def _on_frame_grid(cls, value: int) -> int:
        if value % FRAMES_PER_CHUNK != FRAMES_REMAINDER:
            raise ValueError(f"num_frames must be 17 * n + 5 (124, 141, ... 362); {value} is not, "
                             f"use {aligned_frames(value)}")
        return value


# MiniMax-H3-Image limits, matching the h3image worker (src/runpod_render/h3image/handler.py).
MAX_IMAGE_PROMPT = 32_000
MAX_IMAGE_SIDE = 8192
MAX_IMAGE_PIXELS = 6272 * 2688
MAX_IMAGE_REFERENCES = 16


class ImageParams(_Strict):
    """Parameters of a t2i or edit job; the reference images are the job's uploads, in order."""

    prompt: Annotated[str, Field(min_length=1, max_length=MAX_IMAGE_PROMPT)]
    width: Annotated[int, Field(ge=64, le=MAX_IMAGE_SIDE)] = 2048
    height: Annotated[int, Field(ge=64, le=MAX_IMAGE_SIDE)] = 2048
    seed: Annotated[int, Field(ge=0, le=2**63 - 1)] | None = None

    @field_validator("prompt")
    @classmethod
    def _not_blank(cls, prompt: str) -> str:
        if not prompt.strip():
            raise ValueError("the prompt is blank")
        return prompt

    @field_validator("height")
    @classmethod
    def _not_too_many_pixels(cls, height: int, info) -> int:
        width = info.data.get("width")
        if width is not None and width * height > MAX_IMAGE_PIXELS:
            raise ValueError(f"{width}x{height} is more than {MAX_IMAGE_PIXELS} pixels")
        return height

    @property
    def size(self) -> str:
        return f"{self.width}x{self.height}"


# ---------------------------------------------------------------- control plane -> worker


class UploadTargets(_Strict):
    """Presigned PUT URLs for this attempt's immutable output paths."""

    video_url: HttpUrl
    manifest_url: HttpUrl
    # REAL jobs also store their draft losslessly (draft-lossless.mkv, RGB + audio): the 2K step reads it instead of
    # the compressed video.mp4. None for every other kind.
    lossless_url: HttpUrl | None = None


class WorkerJobInput(_Strict):
    """The `input` object of a RunPod /run request."""

    schema_version: Literal[1] = SCHEMA_VERSION
    job_id: str
    attempt_id: str
    # Opaque signed token (see contracts.tokens). Sent back on every callback; a stale
    # token is rejected, which is how a superseded attempt is fenced off.
    attempt_token: str
    kind: JobKind
    model_revision: str  # pinned HF revision the endpoint caches; worker refuses a mismatch
    params: RenderParams
    references: Annotated[list[ReferenceInput], Field(max_length=MAX_REFERENCES + MAX_CONTINUATIONS)] = []
    upload: UploadTargets
    callback_base_url: HttpUrl  # e.g. https://render-dev.example.com/worker/v1


# ---------------------------------------------------------------- worker -> control plane callbacks
# POST {callback_base_url}/attempts/{attempt_id}/claim|progress|complete|fail
# Header: Authorization: Bearer <attempt_token>


class ClaimRequest(_Strict):
    runpod_job_id: str
    worker_id: str  # RUNPOD_POD_ID or hostname
    model_revision: str  # what the worker actually loaded


class ClaimResponse(_Strict):
    go: bool
    # When go is False the worker must return immediately without rendering
    # (duplicate delivery, cancelled job, or a newer attempt owns the job).
    reason: str = ""


class ProgressRequest(_Strict):
    stage: Stage
    fraction: Annotated[float, Field(ge=0, le=1)] | None = None


class StageTimings(_Strict):
    """Seconds spent per stage inside the worker. Cold start is measured at worker boot."""

    model_load_s: float | None = None  # only on the first job of a worker (cold start)
    fetch_inputs_s: float = 0
    render_s: float = 0
    encode_s: float = 0
    upload_s: float = 0
    cold_start: bool = False


class CompleteRequest(_Strict):
    video_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    video_bytes: Annotated[int, Field(gt=0)]
    manifest_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    timings: StageTimings


class FailRequest(_Strict):
    error_type: str  # e.g. "oom", "invalid_input", "model_mismatch", "internal"
    message: Annotated[str, Field(max_length=2000)]
    retryable: bool


class CallbackAck(_Strict):
    ok: bool
    reason: str = ""


# ---------------------------------------------------------------- stored artifact


class Manifest(_Strict):
    """manifest.json written next to video.mp4 in the attempt's output prefix."""

    schema_version: Literal[1] = SCHEMA_VERSION
    job_id: str
    attempt_id: str
    kind: JobKind
    model_revision: str
    params: RenderParams
    reference_sha256: list[str] = []
    video_sha256: str
    video_bytes: int
    # The lossless draft of a REAL job (UploadTargets.lossless_url), when the worker wrote one.
    lossless_sha256: str | None = None
    lossless_bytes: int | None = None
    worker_id: str
    runpod_job_id: str
    image_tag: str  # worker image git SHA
    timings: StageTimings
    created_at: str  # ISO 8601 UTC


# ---------------------------------------------------------------- client-facing API


class SubmitJobRequest(_Strict):
    operation_id: Annotated[str, Field(min_length=1, max_length=200)]  # idempotency key within a project
    kind: JobKind
    params: RenderParams
    # Upload ids returned by POST /uploads (Omni only), in reference order.
    reference_upload_ids: Annotated[list[str], Field(max_length=MAX_REFERENCES + MAX_CONTINUATIONS)] = []
    # Which GPU provider renders the job (added with Modal; optional, default RunPod).
    provider: Provider = Provider.RUNPOD
    # REAL2K / FAST2K: the completed job whose draft to upscale (instead of a video upload). Same project.
    source_job_id: str | None = None


class JobView(_Strict):
    id: str
    project_id: str
    operation_id: str
    kind: JobKind
    status: JobStatus
    created_at: str
    updated_at: str
    attempts: int
    error: str | None = None
    timings: StageTimings | None = None
    # Added in #489, optional.
    stage: Stage | None = None
    video_sha256: str | None = None
    video_bytes: int | None = None
    provider: Provider = Provider.RUNPOD  # added with Modal
    source_job_id: str | None = None  # REAL2K / FAST2K: the draft job it upscales


# Added in #489 (backward compatible: new optional fields / new models only).


class JobList(_Strict):
    jobs: list[JobView]
    next_cursor: str | None = None  # pass back as ?cursor= for the next page


class CreateUploadRequest(_Strict):
    """Reserve an Omni reference upload. The PUT body must hash to `sha256`."""

    media_type: Literal["image", "video", "audio", "continuation"]
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    content_type: Annotated[str, Field(min_length=1, max_length=200)] = "application/octet-stream"


class CreateUploadResponse(_Strict):
    upload_id: str
    put_url: str
    # Headers the PUT must send exactly as given (they are part of the signature).
    put_headers: dict[str, str]
    expires_at: str
    # The worker verifies the reference against this checksum and fails the job on mismatch.
    sha256: str


class DownloadResponse(_Strict):
    url: str  # presigned GET of video.mp4
    manifest_url: str
    expires_at: str
    video_sha256: str
    video_bytes: int

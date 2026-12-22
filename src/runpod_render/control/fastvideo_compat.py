"""FastVideo-compatible API, so tools written for a FastVideo server (DreamVerse's
@dv/fastvideo-generation-client) can render through this service's queue and RunPod.

    python -m runpod_render.control compat-api --host 0.0.0.0 --port 8090

Text to video goes to the t2v endpoint. A request with references (FastVideo's Ref2VA fields
`image_reference` / `video_reference` / `audio_reference`, each `{"<type>_url": "data:<mime>;base64,..."}`)
goes to the Omni endpoint: the references are stored in object storage (deduplicated by content) and
the worker fetches them. FastVideo reads images, then videos, then audio; we keep that order.

A Ref2VA request may also carry `continuation_video` (a `data:video/...;base64` URL, or `{"video_url": ...}`):
the last 5, 22 or 39 frames of an earlier render, at 24 fps on the target canvas, with its sound. The new video
starts by regenerating those frames, so a shot continues in motion and sound instead of restarting from a still.
`num_frames` counts the clip. It goes last in the reference list as media type `continuation`.

What a listener renders follows its model id (COMPAT_MODEL_ID / --model-id), one listener per model:
  fasth3 (or any other id)   t2va -> t2v job, ref2va -> omni job (FastH3, the "animated" look)
  h3-real                    ref2va -> real job: the hyper-realistic 768p draft (B200, docs/realistic-2k.md)
  h3-real-2k                 v2v -> real2k job: the draft at 2560x1440 (vertical: 1440x2560) with the Realism LoRA
  open-h3-regenerate-2k      v2v -> fast2k job: the draft at 2560x1440 (vertical: 1440x2560), NVIDIA's plain 2K pass
A v2v request carries the draft as its one `video_reference`. When those bytes are the video of a completed job of
this project (a real, t2v or omni render), the 2K job reads that job's draft directly (a real job's lossless copy).

Video jobs render on RunPod or on Modal (docs/modal.md), side by side. The routes below render on the app's
default provider (COMPAT_PROVIDER / --provider, default runpod); the same routes under `/runpod` and `/modal`
(`/modal/v1/videos`, ...) pick the provider explicitly. Clients that build URLs from the host only (DreamVerse
uses `new URL('/v1/videos', base)`) reach Modal through a second listener started with `--provider modal`.

Implements the subset that client uses:
  GET    /v1/model_info                -> {"served_model_name": COMPAT_MODEL_ID}
  POST   /v1/videos                    -> {"id", "status": "queued"}        (async jobs)
  GET    /v1/videos/{id}               -> {"id", "status": queued|in_progress|completed|failed, "error"?}
  GET    /v1/videos/{id}/content       -> 302 to a short-lived R2 URL of the MP4
  DELETE /v1/videos/{id}               -> cancel
  POST   /v1/videos/sync               -> waits for the render, then 302 to the MP4

MiniMax-H3-Image jobs use a RunPod-shaped facade (docs/image-jobs.md), so a client written for the RunPod
job API (DreamVerse's dv-sglang-diffusion plugin) only changes its base URL. ENDPOINT is image-t2i or image-edit
(RunPod), or modal-image-t2i or modal-image-edit (Modal):
  POST   /runpod/v2/{ENDPOINT}/run           {"input": {prompt, size, seed?, images?}} -> {"id", "status"}
  GET    /runpod/v2/{ENDPOINT}/status/{id}   -> IN_QUEUE | IN_PROGRESS | COMPLETED (output: image) | FAILED | CANCELLED
  POST   /runpod/v2/{ENDPOINT}/cancel/{id}
  GET    /runpod/v2/{ENDPOINT}/health        -> the real endpoint's RunPod /health

The client sends no credentials, so this app has NO authentication. Every request acts as one
project (COMPAT_PROJECT, by name). Bind it only to a private interface (e.g. the VPN address),
never behind the public reverse proxy.
"""

import base64
import binascii
import hashlib
import logging
import re
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.exc import OperationalError

from runpod_render.contracts import (
    MAX_IMAGE_REFERENCES,
    MAX_REFERENCES,
    MAX_REFERENCES_BY_TYPE,
    MIN_FRAMES,
    UPSCALE_INPUT_SIZE,
    UPSCALE_SIZES,
    ImageParams,
    JobKind,
    JobStatus,
    Provider,
    RenderParams,
    SubmitJobRequest,
)

from . import scheduler, service
from .context import Context
from .db import DB_UNREACHABLE, Job, Project
from .settings import ConfigError, Settings

log = logging.getLogger("runpod_render.compat")

_STATUS = {JobStatus.QUEUED.value: "queued", JobStatus.RUNNING.value: "in_progress",
           JobStatus.COMPLETED.value: "completed", JobStatus.FAILED.value: "failed",
           JobStatus.CANCELLED.value: "failed"}
# FastVideo task names for the models we serve (None: decided by whether references are present).
_T2V_TASKS = {None, "t2v", "t2va"}
_REF_TASKS = {None, "ref2v", "ref2va"}
_V2V_TASKS = {None, "v2v"}
# Model ids with their own workflow (docs/realistic-2k.md); every other id is FastH3 (t2v / omni).
REAL_MODEL_ID = "h3-real"
UPSCALE_MODEL_IDS = {"h3-real-2k": JobKind.REAL2K, "open-h3-regenerate-2k": JobKind.FAST2K}
# (media type, request field, URL key) in the order FastVideo's Ref2VA pipeline reads them.
_REFERENCE_FIELDS = (("image", "image_reference", "image_url"), ("video", "video_reference", "video_url"),
                     ("audio", "audio_reference", "audio_url"))
# FastVideo request fields we do not serve; rejected instead of silently ignored.
_UNSUPPORTED_FIELDS = ("input_reference", "reference_url", "video_url", "video_path",
                       "draft_bundle", "image_urls", "video_urls", "audio_urls", "reference_images")
MAX_REFERENCE_BYTES = 64 * 1024 * 1024
# The RunPod-shaped image facade: endpoint name -> (job kind, provider).
IMAGE_ENDPOINTS = {"image-t2i": (JobKind.T2I, Provider.RUNPOD), "image-edit": (JobKind.EDIT, Provider.RUNPOD),
                   "modal-image-t2i": (JobKind.T2I, Provider.MODAL), "modal-image-edit": (JobKind.EDIT, Provider.MODAL)}
# Path prefix of the video routes that name their provider.
VIDEO_PREFIXES = {Provider.RUNPOD: "/runpod", Provider.MODAL: "/modal"}
_RUNPOD_STATUS = {JobStatus.QUEUED.value: "IN_QUEUE", JobStatus.RUNNING.value: "IN_PROGRESS",
                  JobStatus.COMPLETED.value: "COMPLETED", JobStatus.FAILED.value: "FAILED",
                  JobStatus.CANCELLED.value: "CANCELLED"}
_SIZE = re.compile(r"(\d{2,5})[xX](\d{2,5})")


def parse_image_input(endpoint: str, body) -> tuple[JobKind, ImageParams, list[bytes]]:
    """A RunPod-style `{"input": {...}}` body for the h3image endpoints -> (kind, params, reference bytes)."""
    if endpoint not in IMAGE_ENDPOINTS:
        raise service.NotFound(f"no image endpoint {endpoint!r}; use one of {', '.join(IMAGE_ENDPOINTS)}")
    kind = IMAGE_ENDPOINTS[endpoint][0]
    inp = body.get("input") if isinstance(body, dict) else None
    if not isinstance(inp, dict):
        raise service.ServiceError("the request body must be {\"input\": {...}}")
    if inp.get("task", kind.value) != kind.value:
        raise service.ServiceError(f"endpoint {endpoint} serves task {kind.value!r}, not {inp.get('task')!r}")
    size = _SIZE.fullmatch(str(inp.get("size", "2048x2048")).strip())
    if size is None:
        raise service.ServiceError("size must be WIDTHxHEIGHT, such as 2048x2048")
    seed = inp.get("seed")
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
        raise service.ServiceError("seed must be an integer")
    try:
        params = ImageParams(prompt=inp.get("prompt") or "", width=int(size[1]), height=int(size[2]), seed=seed)
    except ValidationError as exc:
        msgs = "; ".join(f"{'.'.join(str(x) for x in e['loc'])}: {e['msg']}" for e in exc.errors())
        raise service.ServiceError(f"invalid input: {msgs}") from None
    raw = inp.get("images") or []
    if not isinstance(raw, list) or len(raw) > MAX_IMAGE_REFERENCES:
        raise service.ServiceError(f"images must be a list of at most {MAX_IMAGE_REFERENCES} base64 strings")
    images = []
    for i, value in enumerate(raw):
        if not isinstance(value, str):
            raise service.ServiceError(f"images[{i}] must be a base64 string")
        payload = value.partition(",")[2] if value[:5].lower() == "data:" else value
        try:
            images.append(base64.b64decode(payload, validate=True))
        except (binascii.Error, ValueError):
            raise service.ServiceError(f"images[{i}] is not valid base64") from None
    return kind, params, images


def _decode_data_url(value, media_type: str) -> tuple[str, bytes]:
    """`data:<media_type>/<subtype>;base64,<payload>` -> (content type, bytes)."""
    if not isinstance(value, str) or value[:5].lower() != "data:":
        raise service.ServiceError(f"{media_type} references must be data:{media_type}/...;base64 URLs")
    header, sep, payload = value.partition(",")
    meta = header[5:].split(";")
    content_type = meta[0].strip().lower()
    if not sep or not content_type.startswith(f"{media_type}/") or "base64" not in (m.strip() for m in meta[1:]):
        raise service.ServiceError(f"{media_type} references must be data:{media_type}/...;base64 URLs")
    if len(payload) > MAX_REFERENCE_BYTES * 4 // 3 + 4:
        raise service.ServiceError(f"a {media_type} reference is larger than {MAX_REFERENCE_BYTES >> 20} MiB")
    try:
        data = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        raise service.ServiceError(f"a {media_type} reference is not valid base64") from None
    if not data:
        raise service.ServiceError(f"a {media_type} reference is empty")
    return content_type, data


def parse_references(body: dict) -> list[tuple[str, str, bytes]]:
    """The request's references as (media type, content type, bytes), images then videos then audio."""
    for field in _UNSUPPORTED_FIELDS:
        if body.get(field):
            raise service.ServiceError(f"{field} is not supported here; use image_reference, video_reference "
                                       "or audio_reference with data: URLs")
    refs: list[tuple[str, str, bytes]] = []
    for media_type, field, key in _REFERENCE_FIELDS:
        items = body.get(field)
        if items is None:
            continue
        items = [items] if isinstance(items, dict) else items
        if not isinstance(items, list):
            raise service.ServiceError(f"{field} must be an object or a list of objects")
        for item in items:
            if not isinstance(item, dict) or key not in item:
                raise service.ServiceError(f"each {field} entry needs {key} (file_id is not supported)")
            refs.append((media_type, *_decode_data_url(item[key], media_type)))
    for media_type, limit in MAX_REFERENCES_BY_TYPE.items():
        if sum(r[0] == media_type for r in refs) > limit:
            raise service.ServiceError(f"at most {limit} {media_type} references")
    if len(refs) > MAX_REFERENCES:
        raise service.ServiceError(f"at most {MAX_REFERENCES} references in all")
    if refs and all(r[0] == "audio" for r in refs):
        raise service.ServiceError("audio references need at least one image or video reference")
    continuation = body.get("continuation_video")
    if continuation:
        if isinstance(continuation, dict):
            continuation = continuation.get("video_url")
        if not refs:
            raise service.ServiceError("continuation_video needs at least one image or video reference beside it")
        content_type, data = _decode_data_url(continuation, "video")
        refs.append(("continuation", content_type, data))
    return refs


def _err(status: int, message: str) -> JSONResponse:
    return JSONResponse({"detail": message, "error": {"message": message}}, status_code=status)


def create_compat_app(ctx: Context | None = None, *, project_name: str | None = None,
                      model_id: str | None = None, sync_timeout_s: float = 1800.0,
                      poll_s: float = 1.0, default_provider: Provider | str | None = None) -> FastAPI:
    import os

    app = FastAPI(title="runpod-render FastVideo-compatible API", version="1")
    state: dict = {}
    project_name = project_name or os.environ.get("COMPAT_PROJECT", "dreamverse")
    model_id = model_id or os.environ.get("COMPAT_MODEL_ID", "fasth3")
    default_provider = Provider(default_provider or os.environ.get("COMPAT_PROVIDER") or Provider.RUNPOD)

    def get_ctx() -> Context:
        if "ctx" not in state:
            state["ctx"] = ctx or Context.build(Settings.from_env())
        return state["ctx"]

    def project(session) -> Project:
        p = session.scalar(select(Project).where(Project.name == project_name))
        if p is None:
            raise service.NotFound(f"project {project_name!r} does not exist; create it with "
                                   f"`python -m runpod_render.control create-project {project_name}`")
        return p

    @app.exception_handler(service.ServiceError)
    def _service_error(request: Request, exc: service.ServiceError):
        return _err(exc.status_code, exc.reason)

    @app.exception_handler(OperationalError)
    def _db_unreachable(request: Request, exc: OperationalError):
        log.error("database error on %s %s: %s", request.method, request.url.path, exc.orig or exc)
        return _err(503, DB_UNREACHABLE)

    @app.get("/healthz")
    def healthz():
        return {"ok": True}

    def _kind_for(task, refs: list) -> JobKind:
        if model_id in UPSCALE_MODEL_IDS:
            if task not in _V2V_TASKS:
                raise service.ServiceError(f"{model_id} serves task v2v only, not {task!r}")
            if [r[0] for r in refs] != ["video"]:
                raise service.ServiceError(f"{model_id} takes exactly one video_reference: the 1344x768 or 768x1344 draft")
            return UPSCALE_MODEL_IDS[model_id]
        if model_id == REAL_MODEL_ID:
            if task not in _REF_TASKS or not refs:
                raise service.ServiceError(f"{model_id} serves task ref2va only, with at least one image or video "
                                           "reference")
            if any(r[0] == "continuation" for r in refs):
                raise service.ServiceError(f"{model_id} takes no continuation_video")
            return JobKind.REAL
        return JobKind.OMNI if refs else JobKind.T2V

    def _params(body: dict, kind: JobKind) -> RenderParams:
        width, height = UPSCALE_INPUT_SIZE
        size = {"width": body.get("width", width), "height": body.get("height", height),
                "num_frames": body.get("num_frames", MIN_FRAMES)}
        if kind in UPSCALE_MODEL_IDS.values():
            size = {"num_frames": MIN_FRAMES, **_draft_size(body)}
        try:
            return RenderParams(prompt=body.get("prompt") or "", **size,
                                **({"seed": body["seed"]} if body.get("seed") is not None else {}),
                                **({"negative_prompt": body["negative_prompt"]} if body.get("negative_prompt") else {}))
        except ValidationError as exc:
            msgs = "; ".join(f"{'.'.join(str(x) for x in e['loc'])}: {e['msg']}" for e in exc.errors())
            raise service.ServiceError(f"invalid request: {msgs}") from None

    def _submit(body: dict, provider: Provider = Provider.RUNPOD) -> str:
        if not isinstance(body, dict):
            raise service.ServiceError("the request body must be a JSON object")
        task = body.get("task")
        refs = parse_references(body)
        if body.get("model") not in (None, model_id):
            raise service.ServiceError(f"this server serves {model_id}, not {body.get('model')}")
        if model_id in UPSCALE_MODEL_IDS or model_id == REAL_MODEL_ID:
            return _submit_hq(_kind_for(task, refs), body, refs, provider)
        if refs and task not in _REF_TASKS:
            raise service.ServiceError(f"task {task!r} takes no references (use ref2va, or no task)")
        if not refs and task not in _T2V_TASKS:
            if task in _REF_TASKS:
                raise service.ServiceError(f"task {task!r} needs at least one image or video reference")
            raise service.ServiceError(f"task {task!r} is not served here (t2va and ref2va only)")
        kind = _kind_for(task, refs)
        params = _params(body, kind)
        c = get_ctx()
        if provider not in c.settings.providers_for(kind):
            what = "reference-to-video" if kind == JobKind.OMNI else "text-to-video"
            env = f"{provider.value.upper()}_ENDPOINT_{kind.value.upper()}"
            raise service.ServiceError(f"{what} is not configured on this server ({env})")
        with c.sessions.begin() as session:
            proj = project(session)
            upload_ids = [service.store_reference(session, c.storage, proj, media_type, content_type, data).id
                          for media_type, content_type, data in refs]
            req = SubmitJobRequest(operation_id=f"compat-{uuid.uuid4().hex}", kind=kind, params=params,
                                   reference_upload_ids=upload_ids, provider=provider)
            job, _ = service.submit_job(session, c.storage, proj, req)
            return job.id

    def _draft_size(body: dict) -> dict:
        """A 2K job's draft size. The request may give the draft size or the 2K size it wants (DreamVerse sends
        2560x1440 or 1440x2560); either way only the orientation counts. Landscape when it says nothing."""
        width, height = body.get("width"), body.get("height")
        vertical = isinstance(width, int) and isinstance(height, int) and height > width
        w, h = UPSCALE_INPUT_SIZE[::-1] if vertical else UPSCALE_INPUT_SIZE
        return {"width": w, "height": h}

    def _submit_hq(kind: JobKind, body: dict, refs: list, provider: Provider) -> str:
        """real, real2k and fast2k jobs. A 2K job whose draft is a completed job's video upscales that job, at
        that job's size (landscape or vertical)."""
        params = _params(body, kind)
        c = get_ctx()
        if provider not in c.settings.providers_for(kind):
            env = f"{provider.value.upper()}_ENDPOINT_{'REAL' if kind == JobKind.REAL else '2K'}"
            raise service.ServiceError(f"{model_id} is not configured on this server ({env})")
        with c.sessions.begin() as session:
            proj = project(session)
            source_job_id, upload_ids = None, []
            if kind != JobKind.REAL:
                sha = hashlib.sha256(refs[0][2]).hexdigest()
                source_job_id = session.scalar(
                    select(Job.id).where(Job.project_id == proj.id, Job.result_video_sha256 == sha,
                                         Job.status == JobStatus.COMPLETED.value,
                                         Job.kind.in_(service.UPSCALE_SOURCE_KINDS))
                    .order_by(Job.finished_at.desc()).limit(1))
            if source_job_id is not None:
                source = session.get(Job, source_job_id)
                size = ((source.params or {}).get("width"), (source.params or {}).get("height"))
                if size in UPSCALE_SIZES:
                    params = params.model_copy(update={"width": size[0], "height": size[1]})
            if source_job_id is None:
                upload_ids = [service.store_reference(session, c.storage, proj, media_type, content_type, data).id
                              for media_type, content_type, data in refs]
            req = SubmitJobRequest(operation_id=f"compat-{uuid.uuid4().hex}", kind=kind, params=params,
                                   reference_upload_ids=upload_ids, provider=provider, source_job_id=source_job_id)
            job, _ = service.submit_job(session, c.storage, proj, req)
            return job.id

    def _job(job_id: str) -> Job:
        c = get_ctx()
        with c.sessions() as session:
            job = session.scalar(select(Job).where(Job.id == job_id, Job.project_id == project(session).id))
            if job is None:
                raise service.NotFound("video job not found")
            session.expunge(job)
            return job

    def _view(job: Job) -> dict:
        v = {"id": job.id, "object": "video", "status": _STATUS.get(job.status, "queued"),
             "created_at": int(job.created_at.timestamp()), "model": model_id}
        if v["status"] == "failed":
            v["error"] = {"message": (job.error or f"job {job.status}")[:2048]}
        return v

    def _content(job: Job):
        if job.status != JobStatus.COMPLETED.value or not job.result_video_key:
            raise service.Conflict(f"video is {_STATUS.get(job.status, job.status)}, no content yet")
        c = get_ctx()
        return RedirectResponse(c.storage.presign_get(job.result_video_key, c.settings.download_ttl_s), status_code=302)

    def delete_video(job_id: str):
        c = get_ctx()
        with c.sessions.begin() as session:
            job = session.scalar(select(Job).where(Job.id == job_id))
            if job is None or job.project_id != project(session).id:
                raise service.NotFound("video job not found")
            if job.status in (JobStatus.COMPLETED.value, JobStatus.FAILED.value, JobStatus.CANCELLED.value):
                return _view(job)
            job, attempt = service.cancel_job(session, project(session), job_id)
            view = _view(job)
            target = (attempt.runpod_endpoint, attempt.runpod_job_id, attempt.provider) if attempt else None
        if target and target[1]:
            scheduler._cancel_quietly(c, *target)
        return view

    async def create_video_sync(request: Request, provider: Provider):
        import asyncio

        job_id = await run_in_threadpool(_submit, await request.json(), provider)
        deadline = time.monotonic() + sync_timeout_s
        while time.monotonic() < deadline:
            job = _job(job_id)
            if job.status == JobStatus.COMPLETED.value:
                return _content(job)
            if job.status in (JobStatus.FAILED.value, JobStatus.CANCELLED.value):
                return _err(500, (job.error or f"job {job.status}")[:2048])
            await asyncio.sleep(poll_s)
        return _err(504, f"render {job_id} did not finish within {int(sync_timeout_s)} s; it keeps running")

    def video_routes(prefix: str, provider: Provider) -> None:
        """The FastVideo routes; jobs submitted under `prefix` render on `provider`."""

        @app.get(prefix + "/v1/model_info")
        def model_info():
            return {"served_model_name": model_id, "backend": "runpod-render", "provider": provider.value}

        @app.post(prefix + "/v1/videos")
        async def create_video(request: Request):
            job_id = await run_in_threadpool(_submit, await request.json(), provider)
            return {"id": job_id, "object": "video", "status": "queued", "model": model_id}

        @app.get(prefix + "/v1/videos/{job_id}")
        def get_video(job_id: str):
            return _view(_job(job_id))

        @app.get(prefix + "/v1/videos/{job_id}/content")
        def get_content(job_id: str):
            return _content(_job(job_id))

        @app.delete(prefix + "/v1/videos/{job_id}")
        def delete(job_id: str):
            return delete_video(job_id)

        @app.post(prefix + "/v1/videos/sync")
        async def sync(request: Request):
            return await create_video_sync(request, provider)

    video_routes("", default_provider)
    for video_provider, video_prefix in VIDEO_PREFIXES.items():
        video_routes(video_prefix, video_provider)

    # ---------------------------------------------------------------- RunPod-shaped image facade

    def _image_job(endpoint: str, job_id: str) -> Job:
        job = _job(job_id)
        if IMAGE_ENDPOINTS.get(endpoint) != (JobKind(job.kind), Provider(job.provider)):
            raise service.NotFound("image job not found")
        return job

    def _runpod_view(job: Job) -> dict:
        c = get_ctx()
        v: dict = {"id": job.id, "status": _RUNPOD_STATUS.get(job.status, "IN_QUEUE")}
        if job.status == JobStatus.COMPLETED.value and job.result_video_key:
            data = c.storage.get_bytes(job.result_video_key)
            if data is None:
                return {"id": job.id, "status": "FAILED", "error": "the stored image is missing"}
            params = ImageParams.model_validate(job.params)
            v["output"] = {"image": base64.b64encode(data).decode(), "mime": service.image_mime(data),
                           "width": params.width, "height": params.height}
            if job.timings and job.timings.get("render_s") is not None:
                v["executionTime"] = int(job.timings["render_s"] * 1000)
        elif job.status in (JobStatus.FAILED.value, JobStatus.CANCELLED.value):
            v["error"] = (job.error or f"job {job.status}")[:2048]
        return v

    def _submit_image(endpoint: str, body) -> str:
        kind, params, images = parse_image_input(endpoint, body)
        provider = IMAGE_ENDPOINTS[endpoint][1]
        c = get_ctx()
        try:
            c.settings.endpoint_for(kind, provider)
        except ConfigError as exc:
            raise service.ServiceError(f"{endpoint} is not configured on this server: {exc}") from None
        with c.sessions.begin() as session:
            job, _ = service.submit_image_job(session, c.storage, project(session), kind, params, images,
                                              operation_id=f"compat-{uuid.uuid4().hex}", provider=provider)
            return job.id

    @app.post("/runpod/v2/{endpoint}/run")
    async def image_run(endpoint: str, request: Request):
        try:
            body = await request.json()
        except ValueError:
            raise service.ServiceError("the request body must be JSON") from None
        job_id = await run_in_threadpool(_submit_image, endpoint, body)
        return {"id": job_id, "status": "IN_QUEUE"}

    @app.get("/runpod/v2/{endpoint}/status/{job_id}")
    def image_status(endpoint: str, job_id: str):
        job = _image_job(endpoint, job_id)
        if job.current_attempt_id and job.status in (JobStatus.QUEUED.value, JobStatus.RUNNING.value):
            # Settle from RunPod now instead of waiting for the scheduler's next reconcile pass.
            try:
                scheduler.reconcile_attempt(get_ctx(), job.current_attempt_id)
            except Exception:
                log.exception("on-demand reconcile of %s failed", job.current_attempt_id)
            job = _job(job_id)
        return _runpod_view(job)

    @app.post("/runpod/v2/{endpoint}/cancel/{job_id}")
    def image_cancel(endpoint: str, job_id: str):
        _image_job(endpoint, job_id)
        delete_video(job_id)
        return _runpod_view(_job(job_id))

    @app.get("/runpod/v2/{endpoint}/health")
    def image_health(endpoint: str):
        if endpoint not in IMAGE_ENDPOINTS:
            raise service.NotFound(f"no image endpoint {endpoint!r}")
        kind, provider = IMAGE_ENDPOINTS[endpoint]
        c = get_ctx()
        try:
            return c.client(provider).health(c.settings.endpoint_for(kind, provider))
        except ConfigError as exc:
            raise service.ServiceError(f"{endpoint} is not configured on this server: {exc}") from None

    return app


def compat_app_factory() -> FastAPI:  # uvicorn --factory entry
    return create_compat_app()


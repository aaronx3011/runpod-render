"""FastVideo-compatible API, so tools written for a FastVideo server (DreamVerse's
@dv/fastvideo-generation-client) can render through this service's queue and RunPod.

    python -m runpod_render.control compat-api --host 0.0.0.0 --port 8090

Implements the subset that client uses:
  GET    /v1/model_info                -> {"served_model_name": COMPAT_MODEL_ID}
  POST   /v1/videos                    -> {"id", "status": "queued"}        (async jobs)
  GET    /v1/videos/{id}               -> {"id", "status": queued|in_progress|completed|failed, "error"?}
  GET    /v1/videos/{id}/content       -> 302 to a short-lived R2 URL of the MP4
  DELETE /v1/videos/{id}               -> cancel
  POST   /v1/videos/sync               -> waits for the render, then 302 to the MP4

The client sends no credentials, so this app has NO authentication. Every request acts as one
project (COMPAT_PROJECT, by name). Bind it only to a private interface (e.g. the VPN address),
never behind the public reverse proxy.
"""

import logging
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import ValidationError
from sqlalchemy import select

from runpod_render.contracts import JobKind, JobStatus, RenderParams, SubmitJobRequest

from . import scheduler, service
from .context import Context
from .db import Job, Project
from .settings import Settings

log = logging.getLogger("runpod_render.compat")

_STATUS = {JobStatus.QUEUED.value: "queued", JobStatus.RUNNING.value: "in_progress",
           JobStatus.COMPLETED.value: "completed", JobStatus.FAILED.value: "failed",
           JobStatus.CANCELLED.value: "failed"}
# FastVideo task names that mean "text to video" for the models we serve.
_T2V_TASKS = {None, "t2v", "t2va"}
_REFERENCE_FIELDS = ("image_urls", "video_urls", "audio_urls", "images", "videos", "audios", "reference_images")


def _err(status: int, message: str) -> JSONResponse:
    return JSONResponse({"detail": message, "error": {"message": message}}, status_code=status)


def create_compat_app(ctx: Context | None = None, *, project_name: str | None = None,
                      model_id: str | None = None, sync_timeout_s: float = 1800.0,
                      poll_s: float = 1.0) -> FastAPI:
    import os

    app = FastAPI(title="runpod-render FastVideo-compatible API", version="1")
    state: dict = {}
    project_name = project_name or os.environ.get("COMPAT_PROJECT", "dreamverse")
    model_id = model_id or os.environ.get("COMPAT_MODEL_ID", "fasth3")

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

    @app.get("/v1/model_info")
    def model_info():
        return {"served_model_name": model_id, "backend": "runpod-render"}

    @app.get("/healthz")
    def healthz():
        return {"ok": True}

    def _submit(body: dict) -> str:
        task = body.get("task")
        if task not in _T2V_TASKS:
            raise service.ServiceError(f"task {task!r} is not served here (text to video only)")
        if any(body.get(f) for f in _REFERENCE_FIELDS):
            raise service.ServiceError("references are not supported yet (text to video only)")
        if body.get("model") not in (None, model_id):
            raise service.ServiceError(f"this server serves {model_id}, not {body.get('model')}")
        try:
            params = RenderParams(prompt=body.get("prompt") or "", width=body.get("width", 1344),
                                  height=body.get("height", 768), num_frames=body.get("num_frames", 124),
                                  **({"seed": body["seed"]} if body.get("seed") is not None else {}),
                                  **({"negative_prompt": body["negative_prompt"]} if body.get("negative_prompt") else {}))
        except ValidationError as exc:
            msgs = "; ".join(f"{'.'.join(str(x) for x in e['loc'])}: {e['msg']}" for e in exc.errors())
            raise service.ServiceError(f"invalid request: {msgs}") from None
        req = SubmitJobRequest(operation_id=f"compat-{uuid.uuid4().hex}", kind=JobKind.T2V, params=params)
        c = get_ctx()
        with c.sessions.begin() as session:
            job, _ = service.submit_job(session, c.storage, project(session), req)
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

    @app.post("/v1/videos")
    async def create_video(request: Request):
        return {"id": _submit(await request.json()), "object": "video", "status": "queued", "model": model_id}

    @app.get("/v1/videos/{job_id}")
    def get_video(job_id: str):
        return _view(_job(job_id))

    @app.get("/v1/videos/{job_id}/content")
    def get_content(job_id: str):
        return _content(_job(job_id))

    @app.delete("/v1/videos/{job_id}")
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
            endpoint, rp_id = (attempt.runpod_endpoint, attempt.runpod_job_id) if attempt else (None, None)
        if rp_id:
            scheduler._cancel_quietly(c, endpoint, rp_id)
        return view

    @app.post("/v1/videos/sync")
    async def create_video_sync(request: Request):
        import asyncio

        job_id = _submit(await request.json())
        deadline = time.monotonic() + sync_timeout_s
        while time.monotonic() < deadline:
            job = _job(job_id)
            if job.status == JobStatus.COMPLETED.value:
                return _content(job)
            if job.status in (JobStatus.FAILED.value, JobStatus.CANCELLED.value):
                return _err(500, (job.error or f"job {job.status}")[:2048])
            await asyncio.sleep(poll_s)
        return _err(504, f"render {job_id} did not finish within {int(sync_timeout_s)} s; it keeps running")

    return app


def compat_app_factory() -> FastAPI:  # uvicorn --factory entry
    return create_compat_app()


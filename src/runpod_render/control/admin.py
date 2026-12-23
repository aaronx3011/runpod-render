"""Admin API (/admin/v1) and the read-only operations dashboard (/dashboard).

Authenticated with ADMIN_API_KEY (Bearer). When the key is unset, every admin route returns 404.
The dashboard HTML itself is public and holds no data; it asks for the key and calls /admin/v1.
"""

import hmac
import threading
import time
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from importlib.resources import files
from typing import Annotated, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import HTMLResponse, StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from runpod_render.contracts import IMAGE_KINDS, JobKind, JobStatus, Provider

from . import service, spend
from .context import Context
from .db import ACTIVE_ATTEMPT_STATUSES, Attempt, Job, Project, Upload

_DASHBOARD = files(__package__).joinpath("static/dashboard.html")


def _iso(dt: datetime | None) -> str | None:
    return dt.isoformat() if dt else None


def _attempt(a: Attempt) -> dict:
    return {"id": a.id, "fence": a.fence, "status": a.status, "provider": a.provider, "runpod_endpoint": a.runpod_endpoint,
            "runpod_job_id": a.runpod_job_id, "runpod_status": a.runpod_status, "worker_id": a.worker_id,
            "stage": a.stage, "progress": a.progress, "error": a.error, "error_type": a.error_type,
            "retryable": a.retryable, "timings": a.timings, "submitted_at": _iso(a.submitted_at),
            "claimed_at": _iso(a.claimed_at), "finished_at": _iso(a.finished_at),
            "lease_expires_at": _iso(a.lease_expires_at), "created_at": _iso(a.created_at)}


def _job(j: Job, project_name: str | None, current: Attempt | None) -> dict:
    params = j.params or {}
    return {"id": j.id, "project_id": j.project_id, "project": project_name, "operation_id": j.operation_id,
            "kind": j.kind, "provider": j.provider, "status": j.status, "prompt": params.get("prompt"), "params": params,
            "references": len(j.reference_upload_ids or []), "source_job_id": j.source_job_id,
            "attempts": j.attempt_count, "error": j.error,
            "timings": j.timings, "video_bytes": j.result_video_bytes,
            "stage": current.stage if current else None, "progress": current.progress if current else None,
            "attempt_status": current.status if current else None,
            "runpod_status": current.runpod_status if current else None,
            "created_at": _iso(j.created_at), "started_at": _iso(j.started_at),
            "finished_at": _iso(j.finished_at), "updated_at": _iso(j.updated_at)}


_TERMINAL = (JobStatus.COMPLETED.value, JobStatus.FAILED.value, JobStatus.CANCELLED.value)


def _modal_log_stream(c: Context, att: Attempt, *, live: bool) -> StreamingResponse:
    """The Modal worker log of an attempt (its FunctionCall), in the SSE shape of the RunPod log proxy.

    Modal keeps logs after the container stops, so finished jobs show their log too.
    """
    import json

    def stream() -> Iterator[bytes]:
        yield f"event: worker\ndata: {att.worker_id or att.runpod_job_id}\n\n".encode()
        try:
            for line in c.modal.log_lines(att.runpod_job_id, follow=live):
                for part in line.rstrip("\n").split("\n"):
                    yield f"data: {json.dumps({'line': part})}\n\n".encode()
        except Exception as exc:  # noqa: BLE001 - end the stream with the reason
            yield f"event: error\ndata: Modal: {type(exc).__name__}\n\n".encode()

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


def register(app: FastAPI, get_ctx, get_session) -> None:
    Ctx = Annotated[Context, Depends(get_ctx)]

    def require_admin(c: Ctx, authorization: str | None = Header(None)) -> None:
        expected = c.settings.admin_api_key
        if not expected:
            raise service.NotFound("not found")
        token = (authorization or "").removeprefix("Bearer ").strip()
        if not token or not hmac.compare_digest(token.encode(), expected.encode()):
            raise service.Unauthorized("invalid admin key")

    Db = Annotated[Session, Depends(get_session)]
    Admin = Depends(require_admin)

    @app.get("/dashboard", response_class=HTMLResponse, include_in_schema=False)
    def dashboard():
        return HTMLResponse(_DASHBOARD.read_text(encoding="utf-8"),
                            headers={"Cache-Control": "no-store", "X-Frame-Options": "DENY",
                                     "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                                                                "script-src 'self' 'unsafe-inline'; "
                                                                "media-src 'self' https:; img-src 'self' https:; frame-ancestors 'none'"})

    @app.get("/admin/v1/overview", dependencies=[Admin])
    def overview(session: Db, c: Ctx, limit: int = Query(100, ge=1, le=500),
                 status: JobStatus | None = None, project_id: str | None = None):
        projects = list(session.scalars(select(Project).order_by(Project.name)))
        names = {p.id: p.name for p in projects}
        active_by_project = dict(session.execute(
            select(Attempt.project_id, func.count()).where(Attempt.status.in_(ACTIVE_ATTEMPT_STATUSES))
            .group_by(Attempt.project_id)).all())
        status_counts = dict(session.execute(select(Job.status, func.count()).group_by(Job.status)).all())
        queued_by_project = dict(session.execute(
            select(Job.project_id, func.count()).where(Job.status == JobStatus.QUEUED.value)
            .group_by(Job.project_id)).all())
        since = datetime.now(UTC) - timedelta(hours=24)
        done_24h = session.scalar(select(func.count()).select_from(Job).where(
            Job.status == JobStatus.COMPLETED.value, Job.finished_at >= since)) or 0
        failed_24h = session.scalar(select(func.count()).select_from(Job).where(
            Job.status == JobStatus.FAILED.value, Job.finished_at >= since)) or 0

        q = select(Job)
        if status is not None:
            q = q.where(Job.status == status.value)
        if project_id:
            q = q.where(Job.project_id == project_id)
        jobs = list(session.scalars(q.order_by(Job.created_at.desc(), Job.id.desc()).limit(limit)))
        ids = [j.current_attempt_id for j in jobs if j.current_attempt_id]
        attempts = {a.id: a for a in session.scalars(select(Attempt).where(Attempt.id.in_(ids)))} if ids else {}
        s = c.settings
        by_provider = dict(session.execute(
            select(Attempt.provider, func.count()).where(Attempt.status.in_(ACTIVE_ATTEMPT_STATUSES))
            .group_by(Attempt.provider)).all())
        providers = {p.value: {"active": by_provider.get(p.value, 0),
                               "max_renders": s.max_active_for(JobKind.T2V, p),
                               "max_images": s.max_active_for(JobKind.T2I, p),
                               "max_hq": s.max_active_for(JobKind.REAL, p),
                               "kinds": [k.value for k in JobKind if p in s.providers_for(k)]}
                     for p in Provider}
        return {
            "now": datetime.now(UTC).isoformat(),
            "active": sum(active_by_project.values()), "max_active": s.max_active_renders,
            "status_counts": status_counts, "completed_24h": done_24h, "failed_24h": failed_24h,
            "endpoints": {label: True for label in s.dashboard_endpoints},
            "providers": providers,
            "projects": [{"id": p.id, "name": p.name, "max_active": p.max_active,
                          "active": active_by_project.get(p.id, 0), "queued": queued_by_project.get(p.id, 0)}
                         for p in projects],
            "jobs": [_job(j, names.get(j.project_id), attempts.get(j.current_attempt_id)) for j in jobs],
        }

    @app.get("/admin/v1/spend", dependencies=[Admin])
    def spending(session: Db, first: Annotated[date | None, Query(alias="from")] = None,
                 last: Annotated[date | None, Query(alias="to")] = None, tz: str = Query("UTC", max_length=64),
                 bucket: Literal["hour", "day", "week", "month"] = "day"):
        """What the providers charged on the local days from..to, both included (default: the last 30 days)."""
        try:
            zone = ZoneInfo(tz)
        except (ZoneInfoNotFoundError, ValueError, OSError):
            raise HTTPException(422, "unknown time zone") from None
        last = last or datetime.now(zone).date()
        if any(d and not 2020 <= d.year <= 2100 for d in (first, last)):
            raise HTTPException(422, "choose a date from 2020 on")
        first = first or last - timedelta(days=29)
        if first > last:
            raise HTTPException(422, "from must not be after to")
        if (last - first).days > 366:
            raise HTTPException(422, "choose at most one year")
        if bucket == "hour" and (last - first).days > 6:
            raise HTTPException(422, "hours are available for at most 7 days")
        return spend.summarize(session, first, last, zone, bucket)

    @app.get("/admin/v1/jobs/{job_id}", dependencies=[Admin])
    def job_detail(job_id: str, session: Db):
        job = session.get(Job, job_id)
        if job is None:
            raise service.NotFound("job not found")
        project = session.get(Project, job.project_id)
        attempts = list(session.scalars(select(Attempt).where(Attempt.job_id == job_id).order_by(Attempt.fence)))
        current = next((a for a in attempts if a.id == job.current_attempt_id), None)
        return {"job": _job(job, project.name if project else None, current),
                "attempts": [_attempt(a) for a in attempts]}

    health_cache: dict = {"at": 0.0, "data": None}
    health_lock = threading.Lock()

    @app.get("/admin/v1/runpod", dependencies=[Admin])
    def runpod_status(c: Ctx):
        """Live queue/worker counts per configured endpoint (RunPod and Modal), cached for 5 s (the dashboard polls)."""
        with health_lock:
            if health_cache["data"] is not None and time.monotonic() - health_cache["at"] < 5:
                return health_cache["data"]
            out = {}
            for label, (provider, ep) in c.settings.dashboard_endpoints.items():
                entry: dict = {"endpoint_id": ep, "provider": provider.value}
                if provider == Provider.MODAL:
                    entry["app"] = c.settings.modal_app
                    entry["url"] = c.modal.app_url(c.settings.modal_workspace)
                try:
                    out[label] = {**entry, "health": c.client(provider).health(ep)}
                except Exception as exc:  # noqa: BLE001 - show the failure instead of breaking the page
                    out[label] = {**entry, "error": f"{type(exc).__name__}: {exc}"[:300]}
            data = {"checked_at": datetime.now(UTC).isoformat(), "endpoints": out}
            health_cache.update(at=time.monotonic(), data=data)
            return data

    @app.get("/admin/v1/jobs/{job_id}/logs", dependencies=[Admin])
    def job_logs(job_id: str, session: Db, c: Ctx):
        """Live container log of the worker running the job's current attempt (Server-Sent Events,
        proxied from RunPod). RunPod drops a worker's logs when the worker stops."""
        job = session.get(Job, job_id)
        if job is None:
            raise service.NotFound("job not found")
        att = session.get(Attempt, job.current_attempt_id) if job.current_attempt_id else None
        base, key = c.settings.runpod_mgmt_base.rstrip("/"), c.settings.runpod_api_key
        if att is not None and att.provider == Provider.MODAL.value:
            if not att.runpod_job_id:
                raise service.Conflict("Modal has not accepted this job yet")
            return _modal_log_stream(c, att, live=job.status not in _TERMINAL)
        if att is None or not att.worker_id:
            raise service.Conflict("no worker has picked up this job yet")
        if not base or not key:
            raise service.NotFound("worker logs are not available in this environment")
        url = f"{base}/v2/serverless/{att.runpod_endpoint}/workers/{att.worker_id}/logs"

        def stream() -> Iterator[bytes]:
            yield f"event: worker\ndata: {att.worker_id}\n\n".encode()
            try:
                with httpx.stream("GET", url, params={"source": "container"},
                                  headers={"Authorization": f"Bearer {key}"},
                                  timeout=httpx.Timeout(10.0, read=None)) as r:
                    if r.status_code >= 400:
                        yield f"event: error\ndata: RunPod returned {r.status_code}\n\n".encode()
                        return
                    yield from r.iter_bytes()
            except httpx.HTTPError as exc:
                yield f"event: error\ndata: {type(exc).__name__}\n\n".encode()

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    @app.get("/admin/v1/jobs/{job_id}/download", dependencies=[Admin])
    def job_download(job_id: str, session: Db, c: Ctx):
        job = session.get(Job, job_id)
        if job is None:
            raise service.NotFound("job not found")
        if job.status != JobStatus.COMPLETED.value or not job.result_video_key:
            raise service.Conflict(f"job is {job.status}, nothing to download")
        ttl = c.settings.download_ttl_s
        out = {"url": c.storage.presign_get(job.result_video_key, ttl),
               "manifest_url": c.storage.presign_get(job.result_manifest_key, ttl) if job.result_manifest_key else None}
        if job.kind == JobKind.REAL.value:  # the lossless draft the 2K step reads
            lossless = job.result_video_key.rsplit("/", 1)[0] + "/" + service.LOSSLESS_NAME
            if c.storage.head(lossless) is not None:
                out["lossless_url"] = c.storage.presign_get(lossless, ttl)
        if job.kind in {k.value for k in IMAGE_KINDS}:
            # Image jobs: the reference images too, in order, so the dashboard can show what was edited.
            uploads = {u.id: u for u in session.scalars(select(Upload).where(
                Upload.id.in_(job.reference_upload_ids or [])))}
            out["reference_urls"] = [c.storage.presign_get(uploads[uid].object_key, ttl)
                                     for uid in job.reference_upload_ids or [] if uid in uploads]
        return out

"""Admission, submission to RunPod and reconciliation. Runs as a single active process.

    python -m runpod_render.control scheduler

A second instance blocks on a Postgres session advisory lock and stays idle until the first
one exits. Admission additionally takes a transaction-level advisory lock, so any other code
path that creates attempts (the requeue logic of #491) serialises with it and the per-project
lane and the global cap are checked and consumed in one transaction.

Tick (every SCHEDULER_INTERVAL_S):
  1. admit(): pick pending jobs fairly (project admitted longest ago first, then oldest job),
     skipping projects at their max_active, up to MAX_ACTIVE_RENDERS active attempts in total;
     video, image (docs/image-jobs.md) and hq jobs (the B200 realistic / 2K kinds, docs/realistic-2k.md) count
     in separate lanes, images against MAX_ACTIVE_IMAGES, hq against MAX_ACTIVE_HQ;
     each provider (RunPod, Modal: docs/modal.md) has its own global caps and its own project lanes, so a
     project renders on RunPod and on Modal at the same time;
     create each attempt (SUBMITTING, fence = job.current_fence + 1) and commit.
  2. submit(): POST /run (Modal: Function.spawn) per new attempt, outside any transaction. Accepted -> SUBMITTED;
     timeout/5xx -> UNCERTAIN (never resubmitted blindly); not delivered -> requeued with backoff.
Reconcile (every RECONCILE_INTERVAL_S, and per attempt from the RunPod webhook):
  poll /status for active attempts and settle them; polling is the source of truth.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import logging
import threading
import time
from dataclasses import dataclass
from datetime import timedelta

import httpx
from sqlalchemy import and_, func, not_, select, text
from sqlalchemy.orm import Session

from runpod_render.contracts import (
    HQ_KINDS,
    IMAGE_KINDS,
    AttemptStatus,
    ImageParams,
    JobKind,
    JobStatus,
    Provider,
    ReferenceInput,
    RenderParams,
    UploadTargets,
    WorkerJobInput,
    sign_attempt,
)

from . import service
from .context import Context
from .db import ACTIVE_ATTEMPT_STATUSES, Attempt, Job, Project, Upload, new_id, utcnow
from .runpod import RunAccepted, RunNotDelivered, RunPodError, RunUncertain
from .settings import ConfigError
from .spend import SpendCollector
from .storage import output_prefix

log = logging.getLogger("runpod_render.scheduler")

# Advisory lock keys (arbitrary constants, namespaced by value).
SCHEDULER_LOCK_KEY = 0x72720001  # session lock: one active scheduler
ADMIT_LOCK_KEY = 0x72720002  # xact lock: attempt creation

NOT_DELIVERED_BACKOFF_S = 30


@dataclass(frozen=True)
class Admitted:
    attempt_id: str
    job_id: str
    endpoint: str
    job_input: dict
    provider: Provider = Provider.RUNPOD


# ---------------------------------------------------------------- admission


VIDEO, IMAGE, HQ = "video", "image", "hq"
FAMILIES = (VIDEO, IMAGE, HQ)
_FAMILY_KINDS = {VIDEO: [k.value for k in JobKind if k not in IMAGE_KINDS | HQ_KINDS],
                 IMAGE: [k.value for k in IMAGE_KINDS], HQ: [k.value for k in HQ_KINDS]}
_FAMILY_SAMPLE = {VIDEO: JobKind.T2V, IMAGE: JobKind.T2I, HQ: JobKind.REAL}


def family(kind: JobKind | str) -> str:
    """Video, image and hq jobs have separate lanes and caps (docs/image-jobs.md, docs/realistic-2k.md)."""
    kind = JobKind(kind)
    return IMAGE if kind in IMAGE_KINDS else HQ if kind in HQ_KINDS else VIDEO


def active_counts(session: Session) -> tuple[dict[tuple[str, str, str], int], dict[tuple[str, str], int]]:
    """Active attempts per (project, provider, family) -- the lanes -- and per (provider, family) -- the pools."""
    rows = session.execute(select(Attempt.project_id, Attempt.provider, Job.kind, func.count())
                           .join(Job, Job.id == Attempt.job_id)
                           .where(Attempt.status.in_(ACTIVE_ATTEMPT_STATUSES))
                           .group_by(Attempt.project_id, Attempt.provider, Job.kind)).all()
    lanes: dict[tuple[str, str, str], int] = {}
    pools: dict[tuple[str, str], int] = {}
    for pid, provider, kind, n in rows:
        lanes[(pid, provider, family(kind))] = lanes.get((pid, provider, family(kind)), 0) + n
        pools[(provider, family(kind))] = pools.get((provider, family(kind)), 0) + n
    return lanes, pools


def active_lane_counts(session: Session) -> dict[tuple[str, str], int]:
    """Active attempts per (project, family), summed over providers."""
    out: dict[tuple[str, str], int] = {}
    for (pid, _, fam), n in active_counts(session)[0].items():
        out[(pid, fam)] = out.get((pid, fam), 0) + n
    return out


def _next_candidate(session: Session, full_lanes: set[tuple[str, str, str]],
                    full_pools: set[tuple[str, str]]) -> tuple[Job, Project] | None:
    q = (select(Job, Project).join(Project, Project.id == Job.project_id)
         .where(Job.status == JobStatus.QUEUED.value, Job.current_attempt_id.is_(None),
                (Job.not_before.is_(None)) | (Job.not_before <= func.now()))
         .order_by(Project.last_admitted_at.asc().nulls_first(), Job.created_at, Job.id)
         .limit(1).with_for_update(of=Job, skip_locked=True))
    for provider, fam in full_pools:
        q = q.where(not_(and_(Job.provider == provider, Job.kind.in_(_FAMILY_KINDS[fam]))))
    for pid, provider, fam in full_lanes:
        q = q.where(not_(and_(Job.project_id == pid, Job.provider == provider, Job.kind.in_(_FAMILY_KINDS[fam]))))
    row = session.execute(q).first()
    return (row[0], row[1]) if row else None


def _build_image_input(ctx: Context, session: Session, job: Job, attempt: Attempt) -> dict:
    """The h3image worker's /run input: the references travel inline (RunPod's /run limit is 10 MB)."""
    params = ImageParams.model_validate(job.params)
    images = []
    if job.reference_upload_ids:
        uploads = {u.id: u for u in session.scalars(select(Upload).where(Upload.id.in_(job.reference_upload_ids)))}
        for uid in job.reference_upload_ids:
            data = ctx.storage.get_bytes(uploads[uid].object_key)
            if data is None:
                raise ConfigError(f"reference upload {uid} is missing from storage")
            images.append(base64.b64encode(data).decode())
    inp = {"task": JobKind(job.kind).value, "prompt": params.prompt, "size": params.size,
           "job_id": job.id, "attempt_id": attempt.id}
    if params.seed is not None:
        inp["seed"] = params.seed
    if images:
        inp["images"] = images
    return inp


def _build_input(ctx: Context, session: Session, job: Job, attempt: Attempt) -> dict:
    s = ctx.settings
    kind = JobKind(job.kind)
    if kind in IMAGE_KINDS:
        return _build_image_input(ctx, session, job, attempt)
    refs: list[ReferenceInput] = []
    if job.reference_upload_ids:
        uploads = {u.id: u for u in session.scalars(select(Upload).where(Upload.id.in_(job.reference_upload_ids)))}
        for uid in job.reference_upload_ids:
            up = uploads[uid]
            refs.append(ReferenceInput(media_type=up.media_type, sha256=up.sha256, content_type=up.content_type,
                                       url=ctx.storage.presign_get(up.object_key, s.presign_ttl_s)))
    prefix = attempt.output_prefix
    inp = WorkerJobInput(
        job_id=job.id, attempt_id=attempt.id,
        attempt_token=sign_attempt(s.attempt_token_secret.encode(), attempt.id, attempt.fence),
        kind=kind, model_revision=s.model_revision_for(kind), params=RenderParams.model_validate(job.params),
        references=refs,
        upload=UploadTargets(
            video_url=ctx.storage.presign_put(f"{prefix}/video.mp4", "video/mp4", s.presign_ttl_s),
            manifest_url=ctx.storage.presign_put(f"{prefix}/manifest.json", "application/json", s.presign_ttl_s),
            lossless_url=(ctx.storage.presign_put(f"{prefix}/{service.LOSSLESS_NAME}", "video/x-matroska",
                                                  s.presign_ttl_s) if kind == JobKind.REAL else None)),
        callback_base_url=s.callback_base_url)
    out = inp.model_dump(mode="json")
    if out["upload"]["lossless_url"] is None:
        # Only real jobs send it: workers built before the field existed refuse unknown keys (extra="forbid").
        del out["upload"]["lossless_url"]
    return out


def admit(ctx: Context) -> list[Admitted]:
    """One transaction: enforce lane + global cap, create attempts, commit."""
    admitted: list[Admitted] = []
    with ctx.sessions.begin() as session:
        session.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": ADMIT_LOCK_KEY})
        lanes, pools = active_counts(session)
        # Free slots per (provider, family): each provider has its own caps.
        free = {(p.value, fam): ctx.settings.max_active_for(_FAMILY_SAMPLE[fam], p) - pools.get((p.value, fam), 0)
                for p in Provider for fam in FAMILIES}
        caps = dict(session.execute(select(Project.id, Project.max_active)).all())
        full = {lane for lane, n in lanes.items() if n >= caps.get(lane[0], 1)}
        while True:
            full_pools = {pool for pool, n in free.items() if n <= 0}
            if len(full_pools) == len(free):
                break
            cand = _next_candidate(session, full, full_pools)
            if cand is None:
                break
            job, project = cand
            fam = family(job.kind)
            provider = Provider(job.provider)
            try:
                endpoint = ctx.settings.endpoint_for(JobKind(job.kind), provider)
            except ConfigError as exc:
                job.status, job.error, job.finished_at = JobStatus.FAILED.value, str(exc), utcnow()
                continue
            fence = job.current_fence + 1
            aid = new_id("att")
            attempt = Attempt(id=aid, job_id=job.id, project_id=job.project_id, fence=fence,
                              status=AttemptStatus.SUBMITTING.value, runpod_endpoint=endpoint, provider=provider.value,
                              output_prefix=output_prefix(job.project_id, job.id, aid))
            session.add(attempt)
            job.current_fence = fence
            job.current_attempt_id = attempt.id
            job.attempt_count += 1
            job.not_before = None
            project.last_admitted_at = utcnow()
            session.flush()
            try:
                job_input = _build_input(ctx, session, job, attempt)
            except ConfigError as exc:
                attempt.status, attempt.error_type, attempt.error = AttemptStatus.FAILED.value, "invalid_input", str(exc)
                attempt.finished_at = utcnow()
                service.on_attempt_failed(job, attempt)
                continue
            admitted.append(Admitted(attempt.id, job.id, endpoint, job_input, provider))
            free[(provider.value, fam)] -= 1
            lane = (project.id, provider.value, fam)
            lanes[lane] = lanes.get(lane, 0) + 1
            if lanes[lane] >= project.max_active:
                full.add(lane)
    for a in admitted:
        log.info("admitted job %s as attempt %s on %s %s", a.job_id, a.attempt_id, a.provider.value, a.endpoint)
    return admitted


# ---------------------------------------------------------------- submission


def submit(ctx: Context, a: Admitted) -> AttemptStatus:
    s = ctx.settings
    if a.provider == Provider.RUNPOD:
        outcome = ctx.runpod.run(a.endpoint, a.job_input, webhook=s.webhook_url(a.attempt_id),
                                 execution_timeout_s=s.runpod_execution_timeout_s)
    else:
        outcome = ctx.client(a.provider).run(a.endpoint, a.job_input)
    cancel_id: str | None = None
    with ctx.sessions.begin() as session:
        job = session.scalar(select(Job).where(Job.id == a.job_id).with_for_update())
        attempt = session.get(Attempt, a.attempt_id)
        session.refresh(attempt)
        now = utcnow()
        if isinstance(outcome, RunAccepted):
            if attempt.runpod_job_id is None:
                attempt.runpod_job_id = outcome.runpod_job_id
            attempt.submitted_at = now
            if attempt.status == AttemptStatus.SUBMITTING.value:
                attempt.status = AttemptStatus.SUBMITTED.value
            elif attempt.status == AttemptStatus.STALE.value:  # cancelled while we were submitting
                cancel_id = outcome.runpod_job_id
            log.info("attempt %s submitted as %s", attempt.id, outcome.runpod_job_id)
        elif isinstance(outcome, RunUncertain):
            attempt.submitted_at = now
            if attempt.status == AttemptStatus.SUBMITTING.value:
                attempt.status = AttemptStatus.UNCERTAIN.value
                attempt.error = f"/run outcome unknown: {outcome.reason}"[:2000]
            log.warning("attempt %s uncertain: %s", attempt.id, outcome.reason)
        elif isinstance(outcome, RunNotDelivered) and attempt.status == AttemptStatus.SUBMITTING.value:
            attempt.status = AttemptStatus.FAILED.value
            attempt.error_type, attempt.error = "submit_rejected", outcome.reason[:2000]
            attempt.retryable = not outcome.permanent
            attempt.finished_at = now
            if outcome.permanent:
                service.on_attempt_failed(job, attempt)
            elif job.current_attempt_id == attempt.id and job.status == JobStatus.QUEUED.value:
                # Never reached RunPod, so requeueing cannot double-render. The next attempt gets a
                # new fence, which also kills this attempt's token.
                job.current_attempt_id = None
                job.not_before = now + timedelta(seconds=NOT_DELIVERED_BACKOFF_S)
            log.warning("attempt %s not delivered: %s", attempt.id, outcome.reason)
        status = AttemptStatus(attempt.status)
    if cancel_id:
        _cancel_quietly(ctx, a.endpoint, cancel_id, a.provider)
    return status


def _cancel_quietly(ctx: Context, endpoint: str, runpod_job_id: str,
                    provider: Provider | str = Provider.RUNPOD) -> None:
    try:
        ctx.client(provider).cancel(endpoint, runpod_job_id)
    except (RunPodError, httpx.HTTPError) as exc:
        log.warning("%s cancel of %s failed: %s", Provider(provider).value, runpod_job_id, exc)


def tick(ctx: Context) -> list[Admitted]:
    admitted = admit(ctx)
    for a in admitted:
        try:
            submit(ctx, a)
        except Exception:
            log.exception("submit of attempt %s crashed", a.attempt_id)
    return admitted


# ---------------------------------------------------------------- reconciliation


def handle_uncertain_without_runpod_id(ctx: Context, attempt: Attempt) -> None:
    """An UNCERTAIN attempt we cannot poll: /run's response (and so the RunPod id) was lost.

    If the job did reach RunPod, the worker's claim records the RunPod id and moves the attempt to
    RUNNING, which settles it. Until then we wait. TODO(#491): once the attempt's lease/deadline
    expires without a claim, mark it STALE and requeue the job with a new fence (a late delivery
    of this attempt then fails the fence check at claim and never renders).
    """
    log.debug("attempt %s uncertain without RunPod id; waiting for a claim", attempt.id)


def reconcile_attempt(ctx: Context, attempt_id: str) -> str | None:
    """Settle one attempt from RunPod /status (+ storage). Returns the attempt status afterwards."""
    with ctx.sessions() as session:
        snap = session.get(Attempt, attempt_id)
        if snap is None:
            return None
        snap_kind = JobKind(session.scalar(select(Job.kind).where(Job.id == snap.job_id)))
        session.expunge(snap)
    if snap.status not in ACTIVE_ATTEMPT_STATUSES:
        return snap.status
    if snap.status == AttemptStatus.SUBMITTING.value:
        if snap.created_at < utcnow() - timedelta(seconds=ctx.settings.submitting_grace_s):
            # The scheduler died between commit and /run (or while waiting for it): unknown outcome.
            with ctx.sessions.begin() as session:
                session.scalar(select(Job).where(Job.id == snap.job_id).with_for_update())
                att = session.get(Attempt, attempt_id)
                session.refresh(att)
                if att.status == AttemptStatus.SUBMITTING.value:
                    att.status = AttemptStatus.UNCERTAIN.value
                    att.error = "submit did not finish; /run outcome unknown"
                return att.status
        return snap.status
    if not snap.runpod_job_id:
        handle_uncertain_without_runpod_id(ctx, snap)
        return snap.status
    try:
        st = ctx.client(snap.provider).status(snap.runpod_endpoint, snap.runpod_job_id)
    except (RunPodError, httpx.HTTPError) as exc:
        log.warning("status poll for attempt %s failed: %s", attempt_id, exc)
        return snap.status
    rp_status = None if st is None else st.get("status")
    if snap_kind in IMAGE_KINDS:
        return _reconcile_image(ctx, snap, st, rp_status)
    out = None
    if rp_status is None or rp_status in ("COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"):
        # Look for outputs before taking the lock: a lost complete callback is settled from storage.
        out = service.verify_outputs(ctx.storage, snap)
    with ctx.sessions.begin() as session:
        job = session.scalar(select(Job).where(Job.id == snap.job_id).with_for_update())
        att = session.get(Attempt, attempt_id)
        session.refresh(att)
        att.last_reconciled_at = utcnow()
        att.runpod_status = rp_status or "NOT_FOUND"
        if st is not None:
            t = dict(att.timings or {})
            if "delayTime" in st:
                t["runpod_delay_ms"] = st["delayTime"]
            if "executionTime" in st:
                t["runpod_execution_ms"] = st["executionTime"]
            att.timings = t
        if att.status not in ACTIVE_ATTEMPT_STATUSES or job.current_attempt_id != att.id:
            return att.status
        if rp_status in (None, "COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"):
            if isinstance(out, service.VerifiedOutput):
                log.info("attempt %s settled from storage (RunPod %s)", att.id, att.runpod_status)
                service.mark_completed(job, att, out)
            elif rp_status is None:
                service.fail_attempt(job, att, error_type="lost", retryable=True,
                                     message="RunPod no longer knows the job and no outputs were stored")
            elif rp_status == "COMPLETED":
                service.fail_attempt(job, att, error_type="no_output", retryable=True,
                                     message=f"RunPod job completed without stored outputs: {st.get('output')}"[:2000])
            else:
                service.fail_attempt(job, att, error_type=f"runpod_{rp_status.lower()}", retryable=True,
                                     message=str(st.get("error") or rp_status)[:2000])
        return att.status


@dataclass(frozen=True)
class _StoredImage:
    key: str
    sha256: str
    size: int


def _store_image_output(ctx: Context, attempt: Attempt, output) -> _StoredImage | str:
    """Decode the h3image worker's output and store the image next to the attempt. Returns it or an error."""
    if not isinstance(output, dict):
        return f"the worker returned no image: {str(output)[:300]}"
    if output.get("error"):
        return str(output["error"])
    try:
        data = base64.b64decode(output.get("image") or "", validate=True)
    except (binascii.Error, ValueError):
        return "the worker's image is not valid base64"
    mime = service.image_mime(data)
    if mime not in ("image/png", "image/jpeg"):
        return "the worker's output is not a PNG or JPEG image"
    key = service.image_output_key(attempt, mime)
    ctx.storage.put_bytes(key, data, mime)
    return _StoredImage(key, hashlib.sha256(data).hexdigest(), len(data))


def _reconcile_image(ctx: Context, snap: Attempt, st: dict | None, rp_status: str | None) -> str:
    """Image attempts settle from RunPod /status alone: the h3image worker makes no callbacks."""
    stored = _store_image_output(ctx, snap, st.get("output")) if rp_status == "COMPLETED" else None
    with ctx.sessions.begin() as session:
        job = session.scalar(select(Job).where(Job.id == snap.job_id).with_for_update())
        att = session.get(Attempt, snap.id)
        session.refresh(att)
        att.last_reconciled_at = utcnow()
        att.runpod_status = rp_status or "NOT_FOUND"
        if st is not None:
            t = dict(att.timings or {})
            for src, dst in (("delayTime", "runpod_delay_ms"), ("executionTime", "runpod_execution_ms")):
                if src in st:
                    t[dst] = st[src]
            att.timings = t
        if att.status not in ACTIVE_ATTEMPT_STATUSES or job.current_attempt_id != att.id:
            return att.status
        if rp_status == "IN_PROGRESS":
            if att.status != AttemptStatus.RUNNING.value:
                service.mark_image_running(job, att)
        elif isinstance(stored, _StoredImage):
            service.mark_image_completed(job, att, key=stored.key, sha256=stored.sha256, size=stored.size,
                                         execution_ms=st.get("executionTime"))
        elif rp_status == "COMPLETED":
            service.fail_attempt(job, att, error_type="invalid_output", retryable=False, message=str(stored)[:2000])
        elif rp_status is None:
            service.fail_attempt(job, att, error_type="lost", retryable=True,
                                 message="RunPod no longer knows the job; its image was never collected")
        elif rp_status in ("FAILED", "CANCELLED", "TIMED_OUT"):
            output = st.get("output")
            err = st.get("error") or (output.get("error") if isinstance(output, dict) else None)
            service.fail_attempt(job, att, error_type=f"runpod_{rp_status.lower()}", retryable=False,
                                 message=str(err or rp_status)[:2000])
        return att.status


def reconcile_once(ctx: Context) -> dict[str, str | None]:
    with ctx.sessions() as session:
        ids = list(session.scalars(select(Attempt.id).where(Attempt.status.in_(ACTIVE_ATTEMPT_STATUSES))
                                   .order_by(Attempt.created_at)))
    results = {}
    for aid in ids:
        try:
            results[aid] = reconcile_attempt(ctx, aid)
        except Exception:
            log.exception("reconcile of attempt %s failed", aid)
    return results


# ---------------------------------------------------------------- process loop


class Scheduler:
    def __init__(self, ctx: Context, *, spend: SpendCollector | None = None) -> None:
        self.ctx = ctx
        self.spend = spend  # its thread only runs in the active scheduler
        self.stop = threading.Event()

    def run_forever(self) -> None:
        s = self.ctx.settings
        with self.ctx.engine.connect() as lock_conn:
            while not self.stop.is_set():
                got = lock_conn.execute(text("SELECT pg_try_advisory_lock(:k)"), {"k": SCHEDULER_LOCK_KEY}).scalar()
                lock_conn.commit()
                if got:
                    break
                log.info("another scheduler holds the lock; standing by")
                self.stop.wait(max(s.scheduler_interval_s, 1.0))
            if self.stop.is_set():
                return
            log.info("scheduler active (max %d renders)", s.max_active_renders)
            if self.spend:
                self.spend.start(self.stop)
            next_reconcile = 0.0
            try:
                while not self.stop.is_set():
                    try:
                        tick(self.ctx)
                        if time.monotonic() >= next_reconcile:
                            reconcile_once(self.ctx)
                            next_reconcile = time.monotonic() + s.reconcile_interval_s
                        lock_conn.execute(text("SELECT 1"))  # notice a dead lock connection
                        lock_conn.commit()
                    except Exception:
                        log.exception("scheduler tick failed")
                        if lock_conn.closed or lock_conn.invalidated:
                            raise
                    self.stop.wait(s.scheduler_interval_s)
            finally:
                if not lock_conn.closed and not lock_conn.invalidated:
                    lock_conn.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": SCHEDULER_LOCK_KEY})
                    lock_conn.commit()

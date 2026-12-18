"""The realistic / 2K workflow (docs/realistic-2k.md): real, real2k and fast2k jobs, their own caps, the lossless
hand-off from a real draft to its 2K job, the compat listeners per model id, and the dashboard fields."""

import base64
import hashlib
import shutil
import subprocess
import sys
import types

import httpx
import pytest
from control_support import ServerThread, free_port, new_project, wait_for
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict
from sqlalchemy import select

from runpod_render.contracts import JobKind, Provider, RenderParams
from runpod_render.control import scheduler, service
from runpod_render.control.api import create_app
from runpod_render.control.db import Job, Upload
from runpod_render.control.fastvideo_compat import create_compat_app
from runpod_render.control.runpod import RunPodClient
from runpod_render.control.settings import Settings
from runpod_render.devstack.fake_runpod import create_app as fake_runpod_app
from runpod_render.worker import hq_generator
from runpod_render.worker.runtime import GenerationResult, InputError, WorkerRuntime

HQ = {"runpod_endpoint_real": "h3-real", "runpod_endpoint_2k": "h3-2k", "modal_endpoint_real": "h3_real",
      "modal_endpoint_2k": "h3_upscale_2k", "model_revision_real": "mock-rev", "model_revision_2k": "mock-rev"}
DRAFT = {"prompt": "Yuna turns to the window", "width": 1344, "height": 768, "num_frames": 124}
ADMIN = {"Authorization": "Bearer admin-test-key"}


def auth(key):
    return {"Authorization": f"Bearer {key}"}


def store(ctx, project, media_type="image", content_type="image/png", data=b"\x89PNG\r\n\x1a\nyuna"):
    with ctx.sessions.begin() as s:
        return service.store_reference(s, ctx.storage, s.merge(project), media_type, content_type, data).id


# ---------------------------------------------------------------- settings and families


def test_endpoints_revisions_caps_and_labels():
    s = Settings(database_url="x", attempt_token_secret="y", public_base_url="http://h", s3_bucket="b",
                 runpod_endpoint_t2v="t", modal_endpoint_real="h3_real", modal_endpoint_2k="h3_upscale_2k",
                 max_active_hq=1, modal_max_active_hq=3)
    assert s.endpoint_for(JobKind.REAL2K, Provider.MODAL) == s.endpoint_for(JobKind.FAST2K, "modal") == "h3_upscale_2k"
    assert s.providers_for(JobKind.REAL) == [Provider.MODAL]
    assert s.max_active_for(JobKind.FAST2K, "modal") == 3 and s.max_active_for(JobKind.REAL) == 1
    assert s.max_active_for(JobKind.T2V, "modal") == s.modal_max_active_renders
    assert s.model_revision_for(JobKind.REAL).startswith("singularity-v2")
    assert s.model_revision_for(JobKind.FAST2K).startswith("open-h3-regenerate-2k")
    labels = s.dashboard_endpoints
    assert labels["modal real"] == (Provider.MODAL, "h3_real") and labels["modal 2k"] == (Provider.MODAL, "h3_upscale_2k")
    assert scheduler.family("real2k") == scheduler.family("real") == scheduler.HQ
    assert scheduler.family("omni") == scheduler.VIDEO


def test_realism_trigger_is_added_once():
    assert hq_generator.with_trigger("A close-up") == "r34l1sm\nA close-up"
    assert hq_generator.with_trigger("r34l1sm\nA close-up") == "r34l1sm\nA close-up"


def test_draft_params_check():
    hq_generator.check_draft_params(RenderParams(**DRAFT))
    hq_generator.check_draft_params(RenderParams(**{**DRAFT, "width": 768, "height": 1344}))  # vertical 9:16
    with pytest.raises(InputError):
        hq_generator.check_draft_params(RenderParams(**{**DRAFT, "width": 768, "height": 768}))
    with pytest.raises(InputError):
        hq_generator.check_draft_params(RenderParams(**{**DRAFT, "num_frames": 141}))


# ---------------------------------------------------------------- submit rules


def test_submit_rules(make_ctx):
    ctx = make_ctx(modal_endpoint_t2v="fasth3_t2v", modal_endpoint_omni="fasth3_omni", **HQ)
    client = TestClient(create_app(ctx))
    project, key = new_project(ctx)
    image = store(ctx, project)
    audio = store(ctx, project, "audio", "audio/wav", b"RIFFwav")

    def post(op, kind, refs=(), source=None, **params):
        body = {"operation_id": op, "kind": kind, "params": {**DRAFT, **params}, "reference_upload_ids": list(refs),
                "provider": "modal"}
        if source:
            body["source_job_id"] = source
        return client.post("/v1/jobs", json=body, headers=auth(key))

    assert "need references" in post("r0", "real").json()["detail"]
    assert "image or video" in post("r1", "real", [audio]).json()["detail"]
    assert "1344x768 or 768x1344" in post("r2", "real", [image], width=832, height=480).json()["detail"]
    assert "more than" in str(post("r2b", "real", [image], width=1344, height=1344).json()["detail"])
    vertical = post("r5", "real", [image], width=768, height=1344)
    assert vertical.status_code == 201, vertical.text
    for op, kind, (w, h) in (("f0", "t2v", (768, 1344)), ("f0b", "t2v", (480, 832)), ("f0c", "omni", (768, 1344))):
        refs = [image] if kind == "omni" else []
        r = post(op, kind, refs, width=w, height=h)  # FastH3 renders vertical 9:16 too
        assert r.status_code == 201, r.text
    assert "more than" in str(post("f1", "t2v", width=1344, height=1344).json()["detail"])
    assert "124 frames" in post("r3", "real", [image], num_frames=141).json()["detail"]
    ok = post("r4", "real", [image, audio])
    assert ok.status_code == 201, ok.text
    assert ok.json()["kind"] == "real" and ok.json()["provider"] == "modal"

    assert "either source_job_id or one video" in post("u0", "real2k").json()["detail"]
    assert "exactly one video" in post("u1", "fast2k", [image]).json()["detail"]
    assert "not completed" in post("u2", "real2k", source=ok.json()["id"]).json()["detail"]
    assert "only valid for real2k" in post("t0", "t2v", source=ok.json()["id"]).json()["detail"]
    with ctx.sessions.begin() as s:
        s.add(Job(id="job_img", project_id=project.id, operation_id="i", kind="t2i", params={}, params_hash="h",
                  status="completed", result_video_key="outputs/x/image.png"))
    assert "no draft to upscale" in post("u3", "fast2k", source="job_img").json()["detail"]
    video = store(ctx, project, "video", "video/mp4", b"\x00\x00\x00\x18ftypmp42draft")
    assert post("u4", "fast2k", [video]).status_code == 201


def test_hq_jobs_have_their_own_pool(make_ctx):
    ctx = make_ctx(max_active_renders=1, modal_max_active_hq=1, **HQ)
    client = TestClient(create_app(ctx))
    project, key = new_project(ctx, max_active=5)
    image = store(ctx, project)
    for i in range(2):
        r = client.post("/v1/jobs", headers=auth(key), json={
            "operation_id": f"real-{i}", "kind": "real", "provider": "modal", "params": DRAFT,
            "reference_upload_ids": [image]})
        assert r.status_code == 201, r.text
    r = client.post("/v1/jobs", headers=auth(key), json={
        "operation_id": "fast", "kind": "t2v", "params": {**DRAFT, "width": 320, "height": 192}})
    assert r.status_code == 201
    admitted = scheduler.tick(ctx)
    assert sorted(a.endpoint for a in admitted) == ["fasth3-t2v", "h3_real"]  # one B200 slot, one video slot
    real = next(a for a in admitted if a.endpoint == "h3_real")
    assert real.job_input["upload"]["lossless_url"] and "draft-lossless.mkv" in real.job_input["upload"]["lossless_url"]
    assert real.job_input["references"][0]["media_type"] == "image"
    assert scheduler.tick(ctx) == []  # the second real job waits for the B200 slot
    # Workers built before lossless_url existed refuse unknown keys: other kinds must not send it at all.
    fast = next(a for a in admitted if a.endpoint == "fasth3-t2v")
    assert "lossless_url" not in fast.job_input["upload"]
    OldUploadTargets.model_validate(fast.job_input["upload"])


class OldUploadTargets(BaseModel):
    """UploadTargets as the FastH3 worker images before PR #27 define it."""

    model_config = ConfigDict(extra="forbid")
    video_url: str
    manifest_url: str


# ---------------------------------------------------------------- end to end: draft -> 2K


class FakeHQ:
    """Stands in for both B200 generators: real writes a lossless copy, the 2K kinds read their one draft."""

    model_revision = "mock-rev"
    load_s = 0.0

    def __init__(self):
        self.seen = []

    def generate(self, kind, params, references, out_dir):
        self.seen.append((kind, [(r.media_type, r.path.suffix, r.path.read_bytes()) for r in references]))
        video = out_dir / "video.mp4"
        video.write_bytes(f"MP4|{kind}|{params.prompt}".encode())
        if kind == JobKind.REAL:
            lossless = out_dir / "draft-lossless.mkv"
            lossless.write_bytes(b"MKV-LOSSLESS|" + params.prompt.encode())
            return GenerationResult(video_path=video, render_s=0.01, lossless_path=lossless)
        return GenerationResult(video_path=video, render_s=0.01)


@pytest.fixture
def hq_stack(make_ctx):
    gen = FakeHQ()
    runtime = WorkerRuntime(gen, worker_id="b200", image_tag="test")
    with ServerThread(fake_runpod_app(handler=runtime.handle)) as rp:
        port = free_port()
        ctx = make_ctx(runpod=RunPodClient(rp.url, "k", timeout_s=5), public_base_url=f"http://127.0.0.1:{port}",
                       admin_api_key="admin-test-key", **HQ)
        with ServerThread(create_app(ctx), port=port) as api:
            yield {"ctx": ctx, "api": api.url, "gen": gen}


def _drive(ctx, api, key, job_id):
    def done():
        scheduler.tick(ctx)
        scheduler.reconcile_once(ctx)
        status = httpx.get(f"{api}/v1/jobs/{job_id}", headers=auth(key)).json()["status"]
        return status if status in ("completed", "failed") else None
    return wait_for(done, timeout=30, interval=0.1, what=f"job {job_id}")


def test_real_draft_then_real2k_reads_the_lossless_copy(hq_stack):
    ctx, api, gen = hq_stack["ctx"], hq_stack["api"], hq_stack["gen"]
    project, key = new_project(ctx)
    image = store(ctx, project)
    r = httpx.post(f"{api}/v1/jobs", headers=auth(key), json={
        "operation_id": "draft", "kind": "real", "params": DRAFT, "reference_upload_ids": [image]})
    assert r.status_code == 201, r.text
    draft_id = r.json()["id"]
    assert _drive(ctx, api, key, draft_id) == "completed"

    body = {"operation_id": "big", "kind": "real2k", "params": DRAFT, "source_job_id": draft_id}
    r = httpx.post(f"{api}/v1/jobs", headers=auth(key), json=body)
    assert r.status_code == 201, r.text
    big = r.json()
    assert big["source_job_id"] == draft_id
    assert httpx.post(f"{api}/v1/jobs", headers=auth(key), json=body).json()["id"] == big["id"]  # idempotent
    assert _drive(ctx, api, key, big["id"]) == "completed"
    kind, refs = gen.seen[-1]
    assert kind == "real2k" and refs == [("video", ".mkv", b"MKV-LOSSLESS|" + DRAFT["prompt"].encode())]
    with ctx.sessions() as s:
        upload = s.get(Upload, s.get(Job, big["id"]).reference_upload_ids[0])
        assert upload.object_key.endswith("/draft-lossless.mkv") and upload.content_type == "video/x-matroska"

    # The dashboard links both ways: the 2K job names its draft, the draft offers its lossless copy.
    detail = httpx.get(f"{api}/admin/v1/jobs/{big['id']}", headers=ADMIN).json()
    assert detail["job"]["source_job_id"] == draft_id
    links = httpx.get(f"{api}/admin/v1/jobs/{draft_id}/download", headers=ADMIN).json()
    assert "draft-lossless.mkv" in links["lossless_url"]
    overview = httpx.get(f"{api}/admin/v1/overview", headers=ADMIN).json()
    assert overview["providers"]["runpod"]["max_hq"] == 2 and "real" in overview["providers"]["runpod"]["kinds"]


def test_fast2k_of_a_fasth3_take_reads_its_mp4(hq_stack):
    ctx, api, gen = hq_stack["ctx"], hq_stack["api"], hq_stack["gen"]
    project, key = new_project(ctx)
    with ctx.sessions.begin() as s:  # a finished FastH3 take, as the t2v worker leaves it
        s.add(Job(id="job_take", project_id=project.id, operation_id="take", kind="t2v", params=DRAFT,
                  params_hash="h", status="completed", result_video_key="outputs/p/job_take/a/video.mp4",
                  result_video_sha256=hashlib.sha256(b"TAKE").hexdigest(), result_video_bytes=4))
    ctx.storage.put_bytes("outputs/p/job_take/a/video.mp4", b"TAKE", "video/mp4")
    r = httpx.post(f"{api}/v1/jobs", headers=auth(key), json={
        "operation_id": "fast", "kind": "fast2k", "params": DRAFT, "source_job_id": "job_take"})
    assert r.status_code == 201, r.text
    assert _drive(ctx, api, key, r.json()["id"]) == "completed"
    assert gen.seen[-1] == ("fast2k", [("video", ".mp4", b"TAKE")])


# ---------------------------------------------------------------- compat listeners


def test_compat_listeners_per_model_id(make_ctx):
    ctx = make_ctx(**HQ)
    project, _ = new_project(ctx, name="dv-hq")
    png = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\nyuna").decode()

    real = TestClient(create_compat_app(ctx, project_name="dv-hq", model_id="h3-real", default_provider="modal"))
    assert real.get("/v1/model_info").json()["served_model_name"] == "h3-real"
    assert "ref2va only" in real.post("/v1/videos", json={"prompt": "x"}).json()["detail"]
    r = real.post("/v1/videos", json={"task": "ref2va", "prompt": "Yuna", "image_reference": {"image_url": png}})
    assert r.status_code == 200, r.text
    with ctx.sessions() as s:
        job = s.get(Job, r.json()["id"])
        assert (job.kind, job.provider, job.params["width"]) == ("real", "modal", 1344)

    # A v2v draft whose bytes are a completed job's video upscales that job (its lossless copy when it has one).
    draft = b"\x00\x00\x00\x18ftypmp42yuna-draft"
    with ctx.sessions.begin() as s:
        s.add(Job(id="job_draft", project_id=project.id, operation_id="d", kind="real", params=DRAFT, params_hash="h",
                  status="completed", result_video_key="outputs/p/job_draft/a/video.mp4",
                  result_video_sha256=hashlib.sha256(draft).hexdigest(), result_video_bytes=len(draft)))
    ctx.storage.put_bytes("outputs/p/job_draft/a/video.mp4", draft, "video/mp4")
    mp4 = "data:video/mp4;base64," + base64.b64encode(draft).decode()
    big = TestClient(create_compat_app(ctx, project_name="dv-hq", model_id="h3-real-2k", default_provider="modal"))
    assert "v2v only" in big.post("/v1/videos", json={"task": "t2va", "prompt": "x"}).json()["detail"]
    assert "exactly one video_reference" in big.post("/v1/videos", json={
        "task": "v2v", "prompt": "x", "image_reference": {"image_url": png}}).json()["detail"]
    r = big.post("/v1/videos", json={"task": "v2v", "prompt": "Yuna", "width": 2560, "height": 1440,
                                     "video_reference": {"video_url": mp4}})
    assert r.status_code == 200, r.text
    with ctx.sessions() as s:
        job = s.get(Job, r.json()["id"])
        assert (job.kind, job.source_job_id, job.params["width"]) == ("real2k", "job_draft", 1344)

    # Unknown bytes are stored as a video upload instead.
    fast = TestClient(create_compat_app(ctx, project_name="dv-hq", model_id="open-h3-regenerate-2k",
                                        default_provider="modal"))
    other = "data:video/mp4;base64," + base64.b64encode(b"\x00\x00\x00\x18ftypmp42other").decode()
    r = fast.post("/v1/videos", json={"task": "v2v", "prompt": "x", "video_reference": [{"video_url": other}]})
    assert r.status_code == 200, r.text
    with ctx.sessions() as s:
        job = s.get(Job, r.json()["id"])
        uploads = list(s.scalars(select(Upload).where(Upload.id.in_(job.reference_upload_ids))))
        assert job.kind == "fast2k" and job.source_job_id is None and [u.media_type for u in uploads] == ["video"]


def test_hq_listener_refuses_an_unconfigured_provider(make_ctx):
    ctx = make_ctx()  # no *_ENDPOINT_REAL / _2K
    new_project(ctx, name="dv-hq")
    client = TestClient(create_compat_app(ctx, project_name="dv-hq", model_id="h3-real", default_provider="modal"))
    png = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\nyuna").decode()
    r = client.post("/v1/videos", json={"task": "ref2va", "prompt": "x", "image_reference": {"image_url": png}})
    assert r.status_code == 400 and "MODAL_ENDPOINT_REAL" in r.json()["detail"]


def test_2k_of_a_vertical_draft(make_ctx):
    ctx = make_ctx(**HQ)
    client = TestClient(create_app(ctx))
    project, key = new_project(ctx)
    tall = {**DRAFT, "width": 768, "height": 1344}
    with ctx.sessions.begin() as s:
        s.add(Job(id="job_tall", project_id=project.id, operation_id="tall", kind="real", params=tall,
                  params_hash="h", status="completed", result_video_key="outputs/tall/video.mp4",
                  result_video_sha256=hashlib.sha256(b"TALL").hexdigest()))
        s.add(Job(id="job_small", project_id=project.id, operation_id="small", kind="t2v",
                  params={**DRAFT, "width": 832, "height": 480}, params_hash="h", status="completed",
                  result_video_key="outputs/small/video.mp4", result_video_sha256="b" * 64))

    ctx.storage.put_bytes("outputs/tall/video.mp4", b"TALL", "video/mp4")

    def post(op, params, source):
        return client.post("/v1/jobs", headers=auth(key), json={
            "operation_id": op, "kind": "real2k", "provider": "modal", "params": params, "source_job_id": source})

    r = post("up-tall", tall, "job_tall")
    assert r.status_code == 201, r.text
    assert r.json()["source_job_id"] == "job_tall"
    r = post("up-wrong", DRAFT, "job_tall")  # a landscape 2K job of a vertical draft
    assert r.status_code == 422 and "send that size" in r.json()["detail"]
    r = post("up-small", {**DRAFT, "width": 832, "height": 480}, "job_small")
    assert r.status_code == 422 and "1344x768 or 768x1344" in r.json()["detail"]


def test_compat_2k_follows_the_draft_orientation(make_ctx):
    ctx = make_ctx(**HQ)
    project, _ = new_project(ctx, name="dv-hq")
    draft = b"\x00\x00\x00\x18ftypmp42tall-draft"
    with ctx.sessions.begin() as s:
        s.add(Job(id="job_tall", project_id=project.id, operation_id="d", kind="real",
                  params={**DRAFT, "width": 768, "height": 1344}, params_hash="h", status="completed",
                  result_video_key="outputs/p/job_tall/a/video.mp4",
                  result_video_sha256=hashlib.sha256(draft).hexdigest(), result_video_bytes=len(draft)))
    ctx.storage.put_bytes("outputs/p/job_tall/a/video.mp4", draft, "video/mp4")
    big = TestClient(create_compat_app(ctx, project_name="dv-hq", model_id="h3-real-2k", default_provider="modal"))

    def size(body, video):
        mp4 = "data:video/mp4;base64," + base64.b64encode(video).decode()
        r = big.post("/v1/videos", json={"task": "v2v", "prompt": "Yuna", **body, "video_reference": {"video_url": mp4}})
        assert r.status_code == 200, r.text
        with ctx.sessions() as s:
            job = s.get(Job, r.json()["id"])
            return job.source_job_id, (job.params["width"], job.params["height"])

    # A completed job's draft upscales at that job's size, whatever size the request names (or none).
    assert size({}, draft) == ("job_tall", (768, 1344))
    assert size({"width": 2560, "height": 1440}, draft) == ("job_tall", (768, 1344))
    # An unknown draft takes the request's orientation: DreamVerse names the 2K size it wants.
    other = b"\x00\x00\x00\x18ftypmp42other"
    assert size({"width": 1440, "height": 2560}, other) == (None, (768, 1344))
    assert size({"width": 2560, "height": 1440}, other + b"2") == (None, (1344, 768))
    assert size({}, other + b"3") == (None, (1344, 768))


# ---------------------------------------------------------------- the 2K worker's vertical presets


def test_upscale_presets_follow_the_draft():
    assert hq_generator.upscale_presets((1344, 768)) == ("768p", "2k")
    assert hq_generator.upscale_presets((768, 1344)) == ("768v", "2kv")
    assert hq_generator.upscale_presets((1440, 2560)) == ("768v", "2kv")
    # Each preset is (height, width, rows kept): the vertical ones are the landscape ones on their side.
    for land, tall in (("768p", "768v"), ("2k", "2kv")):
        h, w, keep = hq_generator.SIZE_PRESETS[land]
        assert hq_generator.SIZE_PRESETS[tall] == (w, h, w) and keep == h


@pytest.mark.skipif(shutil.which("ffprobe") is None, reason="needs ffmpeg")
def test_video_size_reads_the_draft(tmp_path):
    path = tmp_path / "tall.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=gray:s=768x1344:d=0.2", "-pix_fmt",
                    "yuv420p", str(path)], check=True)
    assert hq_generator.video_size(path) == (768, 1344)


class _Latent:
    def __init__(self, shape):
        self.shape = shape

    def to(self, device):
        return self

    def float(self):
        return self


def test_refine_upscales_vertical_drafts_in_one_pass(monkeypatch):
    calls = []
    upscaler = types.ModuleType("open_h3.upscaler")
    upscaler.upscale = lambda node, native, target: calls.append((native.shape, target)) or _Latent(target)
    sigmas = types.ModuleType("open_h3.sigmas")
    sigmas.shifted_grid = lambda sigma, steps: [sigma]
    package = types.ModuleType("open_h3")
    package.upscaler, package.sigmas = upscaler, sigmas
    monkeypatch.setitem(sys.modules, "open_h3", package)
    monkeypatch.setitem(sys.modules, "open_h3.upscaler", upscaler)
    monkeypatch.setitem(sys.modules, "open_h3.sigmas", sigmas)

    class Pipe:
        node, device = "node", "cuda"

        def set_stage(self, stage):
            self.stage = stage

        def refine(self, low, text, seed):
            return low

    gen = object.__new__(hq_generator.UpscaleGenerator)
    gen.pipe = Pipe()
    vertical_768 = gen._refine(_Latent((24, 37, 84, 48)), "t", "768v", 0.7, "refine_real", 1)
    assert vertical_768.shape == (24, 37, 84, 48) and calls == []  # already at the 768p grid: refined as is
    gen._refine(vertical_768, "t", "2kv", 0.7, "refine_real", 1)
    assert calls == [((24, 37, 84, 48), (24, 37, 160, 90))] and gen.pipe.keep_rows == 2560
    calls.clear()
    gen._refine(_Latent((24, 37, 48, 84)), "t", "2k", 0.7, "refine", 1)
    assert calls == [((24, 37, 48, 84), (24, 37, 90, 160))] and gen.pipe.keep_rows == 1440

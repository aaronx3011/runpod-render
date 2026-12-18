"""FastVideo-compatible API: model_info, async job lifecycle, validation, project scoping."""

import base64
import hashlib

from control_support import new_project
from fastapi.testclient import TestClient
from sqlalchemy import select

from runpod_render.control.db import Job, Upload
from runpod_render.control.fastvideo_compat import create_compat_app

BODY = {"model": "fasth3", "task": "t2va", "prompt": "a red fox in snow", "width": 832, "height": 480,
        "num_frames": 124, "seed": 7}


def test_model_info_and_missing_project(make_ctx):
    ctx = make_ctx()
    client = TestClient(create_compat_app(ctx, project_name="dv-test", model_id="fasth3"))
    assert client.get("/v1/model_info").json()["served_model_name"] == "fasth3"
    r = client.post("/v1/videos", json=BODY)
    assert r.status_code == 404 and "create-project dv-test" in r.json()["detail"]


def test_async_job_lifecycle_and_validation(make_ctx):
    ctx = make_ctx()
    new_project(ctx, name="dv-test")
    client = TestClient(create_compat_app(ctx, project_name="dv-test", model_id="fasth3"))
    r = client.post("/v1/videos", json=BODY)
    assert r.status_code == 200, r.text
    vid = r.json()["id"]
    assert client.get(f"/v1/videos/{vid}").json()["status"] == "queued"
    assert client.get(f"/v1/videos/{vid}/content").status_code == 409
    with ctx.sessions() as s:
        job = s.get(Job, vid)
        assert job.kind == "t2v" and job.params["width"] == 832 and job.params["seed"] == 7
    # completed -> content redirects to storage
    with ctx.sessions.begin() as s:
        job = s.get(Job, vid)
        job.status, job.result_video_key = "completed", f"outputs/x/{vid}/video.mp4"
    assert client.get(f"/v1/videos/{vid}").json()["status"] == "completed"
    c = client.get(f"/v1/videos/{vid}/content", follow_redirects=False)
    assert c.status_code == 302 and "video.mp4" in c.headers["location"]
    # validation errors are 400 (the client maps them to GenerationSegmentError)
    assert client.post("/v1/videos", json={**BODY, "num_frames": 25}).status_code == 400
    assert client.post("/v1/videos", json={**BODY, "task": "i2v"}).status_code == 400
    assert client.post("/v1/videos", json={**BODY, "image_urls": [{"image_url": "data:x"}]}).status_code == 400
    assert client.post("/v1/videos", json={**BODY, "task": "ref2va"}).status_code == 400  # no references
    assert client.post("/v1/videos", json={**BODY, "model": "other"}).status_code == 400
    # cancel a queued one
    v2 = client.post("/v1/videos", json=BODY).json()["id"]
    d = client.delete(f"/v1/videos/{v2}").json()
    assert d["status"] == "failed" and "cancel" in d["error"]["message"]


def test_jobs_of_other_projects_are_invisible(make_ctx):
    ctx = make_ctx()
    new_project(ctx, name="dv-test")
    new_project(ctx, name="other")
    a = TestClient(create_compat_app(ctx, project_name="dv-test"))
    b = TestClient(create_compat_app(ctx, project_name="other"))
    vid = a.post("/v1/videos", json=BODY).json()["id"]
    assert b.get(f"/v1/videos/{vid}").status_code == 404
    assert b.delete(f"/v1/videos/{vid}").status_code == 404


PNG = b"\x89PNG\r\n\x1a\n" + b"fake image bytes"
WAV = b"RIFF....WAVEfmt fake audio"


def data_url(mime: str, data: bytes) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


def test_references_become_an_omni_job_in_fastvideo_order(make_ctx):
    ctx = make_ctx()
    new_project(ctx, name="dv-test")
    client = TestClient(create_compat_app(ctx, project_name="dv-test"))
    body = {**{k: v for k, v in BODY.items() if k != "task"},
            "audio_reference": [{"audio_url": data_url("audio/wav", WAV)}],
            "image_reference": [{"image_url": data_url("image/png", PNG)}]}
    r = client.post("/v1/videos", json=body)
    assert r.status_code == 200, r.text
    vid = r.json()["id"]
    with ctx.sessions() as s:
        job = s.get(Job, vid)
        assert job.kind == "omni" and len(job.reference_upload_ids) == 2
        ups = [s.get(Upload, u) for u in job.reference_upload_ids]
    # Images before audio, whatever the JSON key order.
    assert [(u.media_type, u.content_type) for u in ups] == [("image", "image/png"), ("audio", "audio/wav")]
    assert ups[0].sha256 == hashlib.sha256(PNG).hexdigest()
    obj = ctx.storage.s3.get_object(Bucket=ctx.storage.bucket, Key=ups[0].object_key)
    assert obj["Body"].read() == PNG
    # The same reference in the next shot reuses the stored upload.
    r2 = client.post("/v1/videos", json={**body, "task": "ref2va", "seed": 8})
    assert r2.status_code == 200, r2.text
    with ctx.sessions() as s:
        assert s.get(Job, r2.json()["id"]).reference_upload_ids == job.reference_upload_ids
        assert len(list(s.scalars(select(Upload)))) == 2


def test_reference_validation(make_ctx):
    ctx = make_ctx()
    new_project(ctx, name="dv-test")
    client = TestClient(create_compat_app(ctx, project_name="dv-test"))
    img = {"image_url": data_url("image/png", PNG)}

    def post(**extra):
        return client.post("/v1/videos", json={**BODY, "task": None, **extra})

    assert post(image_reference=img).status_code == 200  # a single object is accepted too
    assert post(image_reference=[img], task="t2va").status_code == 400
    assert post(audio_reference=[{"audio_url": data_url("audio/wav", WAV)}]).status_code == 400  # audio only
    assert post(image_reference=[{"image_url": data_url("audio/wav", WAV)}]).status_code == 400  # wrong type
    assert post(image_reference=[{"image_url": "https://example.com/a.png"}]).status_code == 400
    assert post(image_reference=[{"image_url": "data:image/png;base64,@@@"}]).status_code == 400
    assert post(image_reference=[{"file_id": "f"}]).status_code == 400
    assert post(image_reference=[img] * 10).status_code == 400  # > 9 images
    assert post(input_reference=img["image_url"]).status_code == 400


def test_continuation_clip_goes_last_and_needs_a_reference(make_ctx):
    ctx = make_ctx()
    new_project(ctx, name="dv-test")
    client = TestClient(create_compat_app(ctx, project_name="dv-test"))
    img = {"image_url": data_url("image/png", PNG)}
    clip = data_url("video/mp4", b"MP4-TAIL")

    def post(**extra):
        return client.post("/v1/videos", json={**BODY, "task": None, "num_frames": 158, **extra})

    r = post(continuation_video=clip, image_reference=[img])
    assert r.status_code == 200, r.text
    with ctx.sessions() as s:
        job = s.get(Job, r.json()["id"])
        ups = [s.get(Upload, u) for u in job.reference_upload_ids]
        assert job.kind == "omni" and job.params["num_frames"] == 158
    assert [u.media_type for u in ups] == ["image", "continuation"]
    assert post(continuation_video={"video_url": clip}, image_reference=[img] * 9).status_code == 200  # not counted
    assert post(continuation_video=clip).status_code == 400  # needs a reference beside it
    assert post(continuation_video=data_url("image/png", PNG), image_reference=[img]).status_code == 400
    assert post(image_reference=[img], num_frames=160).status_code == 400  # off the 17n+5 grid


def test_references_need_an_omni_endpoint(make_ctx):
    ctx = make_ctx(runpod_endpoint_omni="")
    new_project(ctx, name="dv-test")
    client = TestClient(create_compat_app(ctx, project_name="dv-test"))
    r = client.post("/v1/videos", json={**BODY, "task": None,
                                        "image_reference": [{"image_url": data_url("image/png", PNG)}]})
    assert r.status_code == 400 and "RUNPOD_ENDPOINT_OMNI" in r.json()["detail"]


def test_unreachable_database_is_a_clear_503(make_ctx):
    """A dead database host (VPN peer down) answers 503 with a reason within seconds, not a bare 500 minutes later."""
    import dataclasses
    import time

    from runpod_render.control.api import create_app
    from runpod_render.control.db import DB_UNREACHABLE, make_engine, make_sessionmaker

    dead = make_engine("postgresql+psycopg://render:x@127.0.0.1:9/render")  # nothing listens on port 9
    ctx = dataclasses.replace(make_ctx(), engine=dead, sessions=make_sessionmaker(dead))
    started = time.monotonic()
    r = TestClient(create_compat_app(ctx, project_name="dv-test", model_id="fasth3")).post("/v1/videos", json=BODY)
    assert r.status_code == 503 and r.json()["detail"] == DB_UNREACHABLE
    api = TestClient(create_app(ctx)).get("/v1/jobs/x", headers={"Authorization": "Bearer x"})
    assert api.status_code == 503 and api.json()["reason"] == DB_UNREACHABLE
    assert time.monotonic() - started < 30

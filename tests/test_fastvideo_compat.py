"""FastVideo-compatible API: model_info, async job lifecycle, validation, project scoping."""

from control_support import new_project
from fastapi.testclient import TestClient

from runpod_render.control.db import Job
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

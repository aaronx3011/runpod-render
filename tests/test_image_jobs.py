"""MiniMax-H3-Image jobs through the control plane: the RunPod-shaped compat facade, separate image lanes,
inline references, settlement from RunPod /status output, and the dashboard's download (docs/image-jobs.md)."""

import base64
import io

from control_support import new_project, submit
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import select

from runpod_render.control import scheduler
from runpod_render.control.api import create_app
from runpod_render.control.db import Attempt, Job, Upload
from runpod_render.control.fastvideo_compat import create_compat_app

ADMIN = {"Authorization": "Bearer admin-test-key"}
IMAGE_ENDPOINTS = {"runpod_endpoint_image_t2i": "h3-image-t2i", "runpod_endpoint_image_edit": "h3-image-edit"}


def png(color=(200, 80, 20), size=(32, 16)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def setup(make_ctx, max_active=1):
    ctx = make_ctx(admin_api_key="admin-test-key", **IMAGE_ENDPOINTS)
    _, key = new_project(ctx, name="dv-test", max_active=max_active)
    return ctx, key, TestClient(create_compat_app(ctx, project_name="dv-test"))


def only_attempt(ctx, job_id) -> Attempt:
    with ctx.sessions() as s:
        return s.scalars(select(Attempt).where(Attempt.job_id == job_id)).one()


def test_t2i_runs_through_the_facade_and_settles_from_the_status_output(make_ctx):
    ctx, _, client = setup(make_ctx)
    r = client.post("/runpod/v2/image-t2i/run",
                    json={"input": {"task": "t2i", "prompt": "a lighthouse", "size": "1024x768", "seed": 42}})
    assert r.status_code == 200, r.text
    job_id = r.json()["id"]
    assert r.json()["status"] == "IN_QUEUE"
    assert client.get(f"/runpod/v2/image-t2i/status/{job_id}").json()["status"] == "IN_QUEUE"

    scheduler.tick(ctx)
    endpoint, job_input = ctx.runpod.runs[-1]
    assert endpoint == "h3-image-t2i"
    assert {k: job_input[k] for k in ("task", "prompt", "size", "seed")} == {
        "task": "t2i", "prompt": "a lighthouse", "size": "1024x768", "seed": 42}
    assert "images" not in job_input and job_input["job_id"] == job_id

    rp_id = only_attempt(ctx, job_id).runpod_job_id
    ctx.runpod.statuses[rp_id] = {"id": rp_id, "status": "IN_PROGRESS", "delayTime": 1500}
    assert client.get(f"/runpod/v2/image-t2i/status/{job_id}").json()["status"] == "IN_PROGRESS"
    with ctx.sessions() as s:
        job = s.get(Job, job_id)
        assert job.status == "running" and job.started_at is not None

    image = png()
    ctx.runpod.statuses[rp_id] = {"id": rp_id, "status": "COMPLETED", "executionTime": 9200,
                                  "output": {"image": b64(image), "mime": "image/png", "width": 1024, "height": 768}}
    done = client.get(f"/runpod/v2/image-t2i/status/{job_id}").json()
    assert done["status"] == "COMPLETED"
    assert base64.b64decode(done["output"]["image"]) == image
    assert (done["output"]["mime"], done["output"]["width"], done["output"]["height"]) == ("image/png", 1024, 768)
    with ctx.sessions() as s:
        job = s.get(Job, job_id)
        assert job.status == "completed" and job.result_video_key.endswith("/image.png")
        assert job.result_video_bytes == len(image) and job.timings["render_s"] == 9.2
    assert ctx.storage.get_bytes(job.result_video_key) == image

    admin = TestClient(create_app(ctx))
    row = next(j for j in admin.get("/admin/v1/overview", headers=ADMIN).json()["jobs"] if j["id"] == job_id)
    assert (row["kind"], row["status"], row["prompt"]) == ("t2i", "completed", "a lighthouse")
    dl = admin.get(f"/admin/v1/jobs/{job_id}/download", headers=ADMIN).json()
    assert dl["manifest_url"] is None and dl["reference_urls"] == [] and "image.png" in dl["url"]


def test_edit_inlines_its_references_in_order_and_dedupes_them(make_ctx):
    ctx, _, client = setup(make_ctx)
    red, blue = png((255, 0, 0)), png((0, 0, 255))
    body = {"input": {"task": "edit", "prompt": "<Picture 1> wears <Picture 2>", "size": "64x64", "seed": 1,
                      "images": [b64(red), "data:image/png;base64," + b64(blue)]}}
    first = client.post("/runpod/v2/image-edit/run", json=body).json()["id"]
    second = client.post("/runpod/v2/image-edit/run", json=body).json()["id"]
    with ctx.sessions() as s:
        assert len(s.scalars(select(Upload)).all()) == 2  # the same images are stored once
        assert s.get(Job, first).reference_upload_ids == s.get(Job, second).reference_upload_ids

    scheduler.tick(ctx)
    endpoint, job_input = ctx.runpod.runs[0]
    assert endpoint == "h3-image-edit" and job_input["task"] == "edit"
    assert [base64.b64decode(x) for x in job_input["images"]] == [red, blue]

    admin = TestClient(create_app(ctx))
    rp_id = only_attempt(ctx, first).runpod_job_id
    ctx.runpod.statuses[rp_id] = {"id": rp_id, "status": "COMPLETED", "output": {"image": b64(png()), "mime": "image/png"}}
    scheduler.reconcile_once(ctx)
    assert len(admin.get(f"/admin/v1/jobs/{first}/download", headers=ADMIN).json()["reference_urls"]) == 2


def test_image_jobs_have_their_own_lane_beside_video(make_ctx):
    ctx, key, client = setup(make_ctx, max_active=1)
    api = TestClient(create_app(ctx))
    video = submit(api, key, "op-video").json()["id"]
    image = client.post("/runpod/v2/image-t2i/run", json={"input": {"prompt": "x", "size": "512x512"}}).json()["id"]
    image2 = client.post("/runpod/v2/image-t2i/run", json={"input": {"prompt": "y", "size": "512x512"}}).json()["id"]
    admitted = {a.job_id for a in scheduler.tick(ctx)}
    assert admitted == {video, image}  # one per lane; image2 waits for the image lane, not for the video
    rp_id = only_attempt(ctx, image).runpod_job_id
    ctx.runpod.statuses[rp_id] = {"id": rp_id, "status": "COMPLETED", "output": {"image": b64(png())}}
    scheduler.reconcile_once(ctx)
    assert {a.job_id for a in scheduler.tick(ctx)} == {image2}


def test_failures_reach_the_client(make_ctx):
    ctx, _, client = setup(make_ctx)
    job_id = client.post("/runpod/v2/image-t2i/run", json={"input": {"prompt": "x"}}).json()["id"]
    scheduler.tick(ctx)
    rp_id = only_attempt(ctx, job_id).runpod_job_id
    ctx.runpod.statuses[rp_id] = {"id": rp_id, "status": "FAILED", "error": "SGLang refused the request (400): bad size"}
    failed = client.get(f"/runpod/v2/image-t2i/status/{job_id}").json()
    assert failed["status"] == "FAILED" and "bad size" in failed["error"]

    job_id = client.post("/runpod/v2/image-t2i/run", json={"input": {"prompt": "x"}}).json()["id"]
    scheduler.tick(ctx)
    rp_id = only_attempt(ctx, job_id).runpod_job_id
    ctx.runpod.statuses[rp_id] = {"id": rp_id, "status": "COMPLETED", "output": {"image": "bm90IGFuIGltYWdl"}}
    bad = client.get(f"/runpod/v2/image-t2i/status/{job_id}").json()
    assert bad["status"] == "FAILED" and "not a PNG or JPEG" in bad["error"]


def test_cancel_and_health(make_ctx):
    ctx, _, client = setup(make_ctx)
    job_id = client.post("/runpod/v2/image-t2i/run", json={"input": {"prompt": "x"}}).json()["id"]
    scheduler.tick(ctx)
    rp_id = only_attempt(ctx, job_id).runpod_job_id
    assert client.post(f"/runpod/v2/image-t2i/cancel/{job_id}").json()["status"] == "CANCELLED"
    assert ctx.runpod.cancels == [rp_id]
    assert client.get("/runpod/v2/image-edit/health").json()["workers"] == {"idle": 0, "running": 0}
    # a job is only visible under its own endpoint
    assert client.get(f"/runpod/v2/image-edit/status/{job_id}").status_code == 404


def test_validation(make_ctx):
    ctx, key, client = setup(make_ctx)
    run = lambda ep, inp: client.post(f"/runpod/v2/{ep}/run", json={"input": inp})
    assert run("image-video", {"prompt": "x"}).status_code == 404
    assert run("image-t2i", {"task": "edit", "prompt": "x"}).status_code == 400
    assert run("image-t2i", {"prompt": "  "}).status_code == 400
    assert run("image-t2i", {"prompt": "x", "size": "big"}).status_code == 400
    assert run("image-t2i", {"prompt": "x", "size": "8192x8192"}).status_code == 400
    assert run("image-t2i", {"prompt": "x", "seed": "7"}).status_code == 400
    assert run("image-t2i", {"prompt": "x", "images": [b64(png())]}).status_code == 422
    assert run("image-edit", {"prompt": "x"}).status_code == 422
    assert run("image-edit", {"prompt": "x", "images": ["%%%"]}).status_code == 400
    assert run("image-edit", {"prompt": "x", "images": [b64(b"GIF89a....")]}).status_code == 422
    assert client.post("/runpod/v2/image-t2i/run", json={"prompt": "x"}).status_code == 400
    # the public jobs API does not take image kinds
    api = TestClient(create_app(ctx))
    assert submit(api, key, "op-img", kind="t2i").status_code == 422
    # not configured
    bare = make_ctx()  # same database, no image endpoints configured
    r = TestClient(create_compat_app(bare, project_name="dv-test")).post(
        "/runpod/v2/image-t2i/run", json={"input": {"prompt": "x"}})
    assert r.status_code == 400 and "not configured" in r.json()["detail"]

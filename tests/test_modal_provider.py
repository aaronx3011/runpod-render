"""Modal beside RunPod: the Modal client's RunPod-shaped answers, per-provider routing and caps, the compat
facade's /modal routes and modal-image-* endpoints, and the dashboard (docs/modal.md)."""

import base64
import io
import types

import pytest
from control_support import SECRET, new_project, submit
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import select

from runpod_render.contracts import sign_attempt
from runpod_render.control import scheduler
from runpod_render.control.api import create_app
from runpod_render.control.db import Attempt, Job
from runpod_render.control.fastvideo_compat import create_compat_app
from runpod_render.control.modal_backend import ModalClient, ModalError
from runpod_render.control.runpod import RunAccepted, RunNotDelivered, RunUncertain

ADMIN = {"Authorization": "Bearer admin-test-key"}
MODAL = {"modal_endpoint_t2v": "fasth3_t2v", "modal_endpoint_omni": "fasth3_omni",
         "modal_endpoint_image_t2i": "h3image_t2i", "modal_endpoint_image_edit": "h3image_edit"}
IMAGES = {"runpod_endpoint_image_t2i": "h3-image-t2i", "runpod_endpoint_image_edit": "h3-image-edit"}


# ---------------------------------------------------------------- a fake Modal SDK


def fake_modal():
    class Error(Exception):
        pass

    class TimeoutError_(Error):
        pass

    exc = types.SimpleNamespace(
        Error=Error, NotFoundError=type("NotFoundError", (Error,), {}), AuthError=type("AuthError", (Error,), {}),
        InvalidError=type("InvalidError", (Error,), {}), ConnectionError=type("ConnectionError", (Error,), {}),
        TimeoutError=TimeoutError_, FunctionTimeoutError=type("FunctionTimeoutError", (TimeoutError_,), {}),
        OutputExpiredError=type("OutputExpiredError", (TimeoutError_,), {}))
    state = {"calls": {}, "dict": {}, "spawn_error": None, "spawned": [], "cancelled": []}

    class Call:
        def __init__(self, cid):
            self.object_id = cid

        def get(self, timeout=None):
            # Like modal 1.6.4: an unfinished call raises the *builtin* TimeoutError from get(timeout=0).
            result = state["calls"].get(self.object_id, TimeoutError())
            if isinstance(result, BaseException):
                raise result
            return result

        def cancel(self):
            state["cancelled"].append(self.object_id)

    class Function:
        def __init__(self, name):
            self.name = name

        @staticmethod
        def from_name(app, name, environment_name=None):
            return Function(name)

        def spawn(self, payload):
            if state["spawn_error"]:
                raise state["spawn_error"]
            cid = f"fc-{len(state['spawned']) + 1}"
            state["spawned"].append((self.name, payload))
            return Call(cid)

        def get_current_stats(self):
            return types.SimpleNamespace(backlog=2, num_total_runners=1, num_running_inputs=1, input_headroom=0)

    class Dict:
        @staticmethod
        def from_name(name, environment_name=None, create_if_missing=False):
            return Dict()

        def get(self, key, default=None):
            return state["dict"].get(key, default)

        def put(self, key, value, skip_if_exists=False):
            if skip_if_exists and key in state["dict"]:
                return False
            state["dict"][key] = value
            return True

    module = types.SimpleNamespace(exception=exc, Function=Function, Dict=Dict,
                                   FunctionCall=types.SimpleNamespace(from_id=Call))
    return module, state


def test_modal_client_run_outcomes():
    m, state = fake_modal()
    client = ModalClient("render-modal", modal_module=m)
    accepted = client.run("h3image_t2i", {"prompt": "x"})
    assert isinstance(accepted, RunAccepted) and accepted.runpod_job_id == "fc-1"
    name, payload = state["spawned"][0]
    assert name == "h3image_t2i" and payload["input"] == {"prompt": "x"} and payload["submitted_at"] > 0
    assert state["dict"]["fc-1"]["status"] == "IN_QUEUE"

    state["spawn_error"] = m.exception.NotFoundError("app render-modal not deployed")
    refused = client.run("h3image_t2i", {})
    assert isinstance(refused, RunNotDelivered) and refused.permanent
    state["spawn_error"] = OSError("connection reset")  # may have reached Modal: never resubmit blindly
    assert isinstance(client.run("h3image_t2i", {}), RunUncertain)


def test_modal_client_status_mapping():
    m, state = fake_modal()
    client = ModalClient("render-modal", modal_module=m)
    client.run("h3image_t2i", {})
    assert client.status("h3image_t2i", "fc-1")["status"] == "IN_QUEUE"
    state["dict"]["fc-1"].update(status="IN_PROGRESS", started_at=state["dict"]["fc-1"]["submitted_at"] + 2)
    running = client.status("h3image_t2i", "fc-1")
    assert running["status"] == "IN_PROGRESS" and running["delayTime"] == 2000
    state["calls"]["fc-1"] = m.exception.TimeoutError()  # other SDK versions: still running, not failed
    assert client.status("h3image_t2i", "fc-1")["status"] == "IN_PROGRESS"
    del state["calls"]["fc-1"]

    state["dict"]["fc-1"]["finished_at"] = state["dict"]["fc-1"]["started_at"] + 9.5
    state["calls"]["fc-1"] = {"image": "aGk=", "mime": "image/png"}
    done = client.status("h3image_t2i", "fc-1")
    assert done["status"] == "COMPLETED" and done["output"]["image"] == "aGk=" and done["executionTime"] == 9500

    state["calls"]["fc-1"] = {"error": "SGLang refused the request (400)"}
    refused = client.status("h3image_t2i", "fc-1")
    assert refused["status"] == "FAILED" and refused["error"] == "SGLang refused the request (400)"
    state["calls"]["fc-1"] = m.exception.FunctionTimeoutError("2400 s")
    assert client.status("h3image_t2i", "fc-1")["status"] == "TIMED_OUT"
    state["calls"]["fc-1"] = m.exception.OutputExpiredError()
    assert client.status("h3image_t2i", "fc-1") is None
    state["calls"]["fc-1"] = RuntimeError("CUDA error")
    failed = client.status("h3image_t2i", "fc-1")
    assert failed["status"] == "FAILED" and "CUDA error" in failed["error"]
    state["calls"]["fc-1"] = m.exception.ConnectionError("no route")
    with pytest.raises(ModalError):
        client.status("h3image_t2i", "fc-1")

    assert client.health("h3image_t2i") == {"jobs": {"inQueue": 2, "inProgress": 1}, "workers": {"running": 1}}
    client.cancel("h3image_t2i", "fc-1")
    assert state["cancelled"] == ["fc-1"] and state["dict"]["fc-1"]["status"] == "CANCELLED"
    state["calls"]["fc-1"] = RuntimeError("cancelled")
    assert client.status("h3image_t2i", "fc-1")["status"] == "CANCELLED"


# ---------------------------------------------------------------- routing and caps


def providers_of(ctx, job_ids):
    with ctx.sessions() as s:
        return {j: (p, a) for j, p, a in s.execute(
            select(Job.id, Job.provider, Attempt.provider).join(Attempt, Attempt.job_id == Job.id)
            .where(Job.id.in_(job_ids))).all()}


def test_runpod_and_modal_render_in_parallel_with_their_own_caps(make_ctx):
    ctx = make_ctx(max_active_renders=1, modal_max_active_renders=1, **MODAL)
    client = TestClient(create_app(ctx))
    _, key = new_project(ctx, "wide", max_active=5)
    rp = [submit(client, key, f"rp-{i}").json()["id"] for i in range(2)]
    body = {"operation_id": "md-0", "kind": "t2v", "provider": "modal",
            "params": {"prompt": "a lighthouse", "num_frames": 124, "width": 320, "height": 192}}
    md = client.post("/v1/jobs", json=body, headers={"Authorization": f"Bearer {key}"})
    assert md.status_code == 201 and md.json()["provider"] == "modal"

    admitted = scheduler.tick(ctx)
    assert sorted(a.provider.value for a in admitted) == ["modal", "runpod"]  # one per provider, at the same time
    assert [e for e, _ in ctx.runpod.runs] == ["fasth3-t2v"] and [e for e, _ in ctx.modal.runs] == ["fasth3_t2v"]
    assert providers_of(ctx, [md.json()["id"]]) == {md.json()["id"]: ("modal", "modal")}
    assert scheduler.tick(ctx) == []  # RunPod's cap is full; the second RunPod job waits, Modal has no work

    # The Modal worker claims with its FunctionCall id, like a RunPod worker with its job id.
    with ctx.sessions() as s:
        att = s.scalars(select(Attempt).where(Attempt.provider == "modal")).one()
    claim = client.post(f"/worker/v1/attempts/{att.id}/claim",
                        json={"runpod_job_id": "fc-1", "worker_id": "ta-123", "model_revision": "mock-rev"},
                        headers={"Authorization": f"Bearer {sign_attempt(SECRET.encode(), att.id, att.fence)}"})
    assert claim.json()["go"] is True
    assert rp  # second RunPod job is still queued
    # Same operation id with another provider is a different request.
    again = client.post("/v1/jobs", json={**body, "provider": "runpod"}, headers={"Authorization": f"Bearer {key}"})
    assert again.status_code == 409


def test_unconfigured_provider_is_refused_at_submit(make_ctx):
    ctx = make_ctx()  # no MODAL_ENDPOINT_*
    client = TestClient(create_app(ctx))
    _, key = new_project(ctx)
    body = {"operation_id": "x", "kind": "t2v", "provider": "modal",
            "params": {"prompt": "a", "num_frames": 124, "width": 320, "height": 192}}
    r = client.post("/v1/jobs", json=body, headers={"Authorization": f"Bearer {key}"})
    assert r.status_code == 422 and "modal" in r.json()["detail"]


# ---------------------------------------------------------------- compat facade


def png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (32, 16), (10, 200, 30)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_compat_modal_video_routes(make_ctx):
    ctx = make_ctx(**MODAL)
    new_project(ctx, name="dv-test", max_active=2)
    client = TestClient(create_compat_app(ctx, project_name="dv-test"))
    assert client.get("/modal/v1/model_info").json()["provider"] == "modal"
    modal_job = client.post("/modal/v1/videos", json={"prompt": "a fox", "width": 320, "height": 192}).json()["id"]
    runpod_job = client.post("/v1/videos", json={"prompt": "a fox", "width": 320, "height": 192}).json()["id"]
    scheduler.tick(ctx)
    assert len(ctx.modal.runs) == 1 and len(ctx.runpod.runs) == 1
    assert ctx.modal.runs[0][1]["job_id"] == modal_job and ctx.runpod.runs[0][1]["job_id"] == runpod_job
    assert client.get(f"/modal/v1/videos/{modal_job}").json()["status"] == "queued"
    assert client.delete(f"/modal/v1/videos/{modal_job}").json()["status"] == "failed"  # cancelled
    assert ctx.modal.cancels == ["fc-1"] and ctx.runpod.cancels == []


def test_compat_modal_image_endpoints(make_ctx):
    ctx = make_ctx(**MODAL, **IMAGES)
    new_project(ctx, name="dv-test")
    client = TestClient(create_compat_app(ctx, project_name="dv-test"))
    job_id = client.post("/runpod/v2/modal-image-t2i/run",
                         json={"input": {"prompt": "a lighthouse", "size": "1024x768", "seed": 1}}).json()["id"]
    assert client.get(f"/runpod/v2/image-t2i/status/{job_id}").status_code == 404  # a Modal job, not RunPod's
    scheduler.tick(ctx)
    (endpoint, job_input), = ctx.modal.runs
    assert endpoint == "h3image_t2i" and job_input["size"] == "1024x768" and ctx.runpod.runs == []
    ctx.modal.statuses["fc-1"] = {"id": "fc-1", "status": "COMPLETED", "executionTime": 7000,
                                  "output": {"image": base64.b64encode(png()).decode(), "mime": "image/png"}}
    done = client.get(f"/runpod/v2/modal-image-t2i/status/{job_id}").json()
    assert done["status"] == "COMPLETED" and base64.b64decode(done["output"]["image"]) == png()
    assert client.get("/runpod/v2/modal-image-edit/health").json()["jobs"]["inQueue"] == 1


# ---------------------------------------------------------------- dashboard


def test_dashboard_lists_both_providers_and_streams_modal_logs(make_ctx):
    ctx = make_ctx(admin_api_key="admin-test-key", modal_workspace="me", **MODAL, **IMAGES)
    client = TestClient(create_app(ctx))
    rp = client.get("/admin/v1/runpod", headers=ADMIN).json()["endpoints"]
    assert list(rp) == ["t2v", "omni", "image t2i", "image edit",
                        "modal t2v", "modal omni", "modal image t2i", "modal image edit"]
    assert rp["modal t2v"]["provider"] == "modal" and rp["modal t2v"]["endpoint_id"] == "fasth3_t2v"
    assert rp["modal t2v"]["url"].startswith("https://modal.com/apps/me/") and "health" in rp["modal t2v"]
    assert rp["t2v"]["provider"] == "runpod"

    _, key = new_project(ctx)
    body = {"operation_id": "logs", "kind": "t2v", "provider": "modal",
            "params": {"prompt": "a", "num_frames": 124, "width": 320, "height": 192}}
    job = client.post("/v1/jobs", json=body, headers={"Authorization": f"Bearer {key}"}).json()
    scheduler.tick(ctx)
    ctx.modal.logs["fc-1"] = ["loading model", "rendering 8 steps\nstep 1/8"]
    r = client.get(f"/admin/v1/jobs/{job['id']}/logs", headers=ADMIN)
    assert r.status_code == 200 and "rendering 8 steps" in r.text and "step 1/8" in r.text
    overview = client.get("/admin/v1/overview", headers=ADMIN).json()
    assert overview["providers"]["modal"]["active"] == 1 and overview["providers"]["runpod"]["active"] == 0
    assert overview["jobs"][0]["provider"] == "modal"
    det = client.get(f"/admin/v1/jobs/{job['id']}", headers=ADMIN).json()
    assert det["attempts"][0]["provider"] == "modal"
    assert submit(client, key, "rp").json()["provider"] == "runpod"


def test_compat_listener_with_modal_as_default(make_ctx):
    ctx = make_ctx(**MODAL)
    new_project(ctx, name="dv-test")
    client = TestClient(create_compat_app(ctx, project_name="dv-test", default_provider="modal"))
    client.post("/v1/videos", json={"prompt": "a fox", "width": 320, "height": 192})
    client.post("/runpod/v1/videos", json={"prompt": "a fox", "width": 320, "height": 192})
    scheduler.tick(ctx)
    # max_active=1, but each provider has its own project lane: both render at once.
    assert len(ctx.modal.runs) == 1 and len(ctx.runpod.runs) == 1
    with ctx.sessions() as s:
        assert sorted(s.scalars(select(Job.provider))) == ["modal", "runpod"]

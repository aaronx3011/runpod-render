"""Admin API and dashboard: disabled without a key, auth, overview counts, job detail."""

from control_support import new_project, submit
from fastapi.testclient import TestClient

from runpod_render.control.api import create_app

ADMIN = {"Authorization": "Bearer admin-test-key"}


def test_admin_disabled_without_key(make_ctx):
    client = TestClient(create_app(make_ctx(admin_api_key="")))
    assert client.get("/admin/v1/overview", headers=ADMIN).status_code == 404


def test_dashboard_page_is_served(make_ctx):
    client = TestClient(create_app(make_ctx(admin_api_key="admin-test-key")))
    r = client.get("/dashboard")
    assert r.status_code == 200 and "Render dashboard" in r.text
    assert "frame-ancestors 'none'" in r.headers["content-security-policy"]


def test_overview_and_detail(make_ctx):
    ctx = make_ctx(admin_api_key="admin-test-key")
    client = TestClient(create_app(ctx))
    assert client.get("/admin/v1/overview").status_code == 401
    assert client.get("/admin/v1/overview", headers={"Authorization": "Bearer nope"}).status_code == 401
    project, key = new_project(ctx, name="alpha")
    _, key2 = new_project(ctx, name="beta")
    job = submit(client, key, "op-1", prompt="a red lighthouse").json()
    submit(client, key2, "op-2", prompt="a blue boat")
    # A project key is not an admin key.
    assert client.get("/admin/v1/overview", headers={"Authorization": f"Bearer {key}"}).status_code == 401

    d = client.get("/admin/v1/overview", headers=ADMIN).json()
    assert d["max_active"] == ctx.settings.max_active_renders and d["active"] == 0
    assert d["status_counts"] == {"queued": 2}
    assert {p["name"]: p["queued"] for p in d["projects"]} == {"alpha": 1, "beta": 1}
    assert [j["prompt"] for j in d["jobs"]] == ["a blue boat", "a red lighthouse"]

    only = client.get(f"/admin/v1/overview?project_id={project.id}", headers=ADMIN).json()
    assert [j["id"] for j in only["jobs"]] == [job["id"]]
    assert client.get("/admin/v1/overview?status=running", headers=ADMIN).json()["jobs"] == []

    det = client.get(f"/admin/v1/jobs/{job['id']}", headers=ADMIN).json()
    assert det["job"]["project"] == "alpha" and det["job"]["params"]["prompt"] == "a red lighthouse"
    assert det["attempts"] == []
    assert client.get(f"/admin/v1/jobs/{job['id']}/download", headers=ADMIN).status_code == 409
    assert client.get("/admin/v1/jobs/job_missing", headers=ADMIN).status_code == 404


def test_runpod_status_and_logs_need_a_worker(make_ctx):
    ctx = make_ctx(admin_api_key="admin-test-key")
    client = TestClient(create_app(ctx))
    rp = client.get("/admin/v1/runpod", headers=ADMIN).json()
    assert list(rp["endpoints"]) == ["t2v", "omni"]
    assert rp["endpoints"]["t2v"]["health"]["workers"] == {"idle": 0, "running": 0}
    _, key = new_project(ctx)
    job = submit(client, key, "op-logs").json()
    r = client.get(f"/admin/v1/jobs/{job['id']}/logs", headers=ADMIN)
    assert r.status_code == 409  # nobody has claimed it yet
    assert client.get(f"/admin/v1/jobs/{job['id']}/logs").status_code == 401


def test_dashboard_also_watches_the_image_endpoints(make_ctx):
    ctx = make_ctx(admin_api_key="admin-test-key", runpod_endpoint_image_t2i="h3-image-t2i",
                   runpod_endpoint_image_edit="h3-image-edit")
    client = TestClient(create_app(ctx))
    rp = client.get("/admin/v1/runpod", headers=ADMIN).json()["endpoints"]
    assert list(rp) == ["t2v", "omni", "image t2i", "image edit"]
    assert rp["image edit"]["endpoint_id"] == "h3-image-edit" and "health" in rp["image edit"]
    overview = client.get("/admin/v1/overview", headers=ADMIN).json()
    assert list(overview["endpoints"]) == ["t2v", "omni", "image t2i", "image edit"]

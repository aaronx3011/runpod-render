# runpod-render

Modal-like batch video rendering for FastVideo's FastH3 models on **RunPod Serverless**:
a CPU control plane accepts and schedules jobs, GPU workers render bounded tasks, R2 holds
the results, and RunPod's model cache keeps the weights next to the GPUs.

```
Clients ─► control plane (FastAPI + Postgres + scheduler)        src/runpod_render/control/
              │ POST /run (only when the project's lane is free, ≤7 active)
              ▼
        RunPod endpoint fasth3-t2v / fasth3-omni ─► worker       src/runpod_render/worker/
              ▲ claim → progress → complete (signed, fenced)       │
              └────────────────────────────────────────────────── ▼
                                         R2: outputs/{project}/{job}/{attempt}/video.mp4 + manifest.json
```

The same workers also run on **Modal**, side by side: each job picks its provider, each provider has its own caps,
and the dashboard shows both. See [`docs/modal.md`](docs/modal.md). What both charge, by day, is on the
dashboard's Spending page ([`docs/spending.md`](docs/spending.md)).

Beside FastH3, a **hyper-realistic / 2K workflow** runs on B200s: `real` (Singularity + Realism LoRA 768p drafts
with audio), then `real2k` / `fast2k` (NVIDIA's Open-H3-Regenerate-2K to 2560x1440, or 1440x2560 for vertical drafts). See
[`docs/realistic-2k.md`](docs/realistic-2k.md).

All cross-process payloads are in [`src/runpod_render/contracts`](src/runpod_render/contracts/models.py).

## Layout

| Path | What |
|---|---|
| `src/runpod_render/contracts/` | Wire models (worker input, callbacks, manifest, client API) and signed attempt tokens |
| `src/runpod_render/worker/` | GPU-agnostic runtime (claim → render → upload → complete), mock generator; FastVideo generator + image in `worker/` (#485) |
| `src/runpod_render/control/` | Control plane: schema, API, scheduler, reconciler (#489, #491) |
| `src/runpod_render/devstack/` | Fake RunPod queue API (with fault injection) and the end-to-end smoke test |
| `src/runpod_render/control/modal_backend.py` | Modal client with the RunPod client's interface |
| `modal_workers/app.py` | The four endpoints as Modal Functions (same worker images), weights Volume |
| `devstack/compose.yaml` | Local Postgres, moto S3 (R2 stand-in), fake RunPod running the mock worker |

## Local development (no GPU, no accounts)

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
docker compose -f devstack/compose.yaml up -d --build
docker compose -f devstack/compose.yaml run --rm smoke     # prints SMOKE OK
docker compose -f devstack/compose.yaml down
```

Host ports (loopback only): Postgres `55432`, S3 `59000`, fake RunPod `58000`, control API `58080`
(override with `RR_PG_PORT`, `RR_S3_PORT`, `RR_RUNPOD_PORT`, `RR_API_PORT`).

Control plane: see [`src/runpod_render/control/README.md`](src/runpod_render/control/README.md). With the
stack up, `pip install -e ".[dev,control]"` and `pytest` also runs the control plane tests against it
(they skip when Postgres/S3 are not reachable). Full stack including the real control plane:

```bash
docker compose -f devstack/compose.yaml --profile control up -d --build
docker compose -f devstack/compose.yaml --profile control run --rm smoke-full   # prints SMOKE-FULL OK
```

## Environments

| | API + scheduler (+ dashboards) | Postgres | CI/CD | GPU workers |
|---|---|---|---|---|
| dev | self-hosted runner machine, behind Cloudflare Tunnel | separate dev database machine, private network only | GitHub-hosted (tests) + self-hosted runner (deploy) | RunPod Serverless |
| prod | Hetzner VPS | Hetzner VPS | same | RunPod Serverless |

The self-hosted runner never builds or runs CUDA/GPU code. The worker image is built on GitHub-hosted
runners (see `worker/README.md`).

Configuration comes from the environment; see [`.env.example`](.env.example). Never commit `.env`.
This repository is public: no secrets, hostnames of private machines or credentials in commits.

## CI/CD

- `ci` (every push and pull request, GitHub-hosted): ruff, pytest, dev-stack smoke test.
- `deploy-control` (push to `main` touching the control plane, or manual): on the self-hosted runner,
  builds `deploy/control/Dockerfile`, runs migrations and restarts the API + scheduler with
  `deploy/control/compose.yaml`, waiting for `/healthz`. Needs `~/.config/runpod-render/control.env`
  on that machine ([template](deploy/control/control.env.example)).
- `runner-check` (manual): confirms the self-hosted runner works.
- `kernel-wheel` (manual, GitHub-hosted): compiles `fastvideo-kernel` once for the FastVideo commit and GPU
  arch in [`worker/pins.env`](worker/pins.env) and attaches the wheel to a GitHub release.
- `worker-image` (push to `main` touching the worker, or manual; GitHub-hosted): thin build of
  `worker/Dockerfile` on RunPod's PyTorch image plus that wheel, pushed as
  `ghcr.io/aaronx3011/runpod-render-worker:<git sha>`.

Dev Postgres: run `deploy/database/compose.yaml` by hand on the database machine (see its header).

Runner setup: the runner is a container; copy `scripts/runner/` to the runner machine and follow the header of
`scripts/runner/compose.yaml`.
The self-hosted runner must never run pull request code; `job-guard.sh` refuses anything but `main`.

## Key rules

- Jobs are idempotent on `(project, operation_id, params)`; the project comes from authentication.
- One active render per project, `MAX_ACTIVE_RENDERS` (7) globally across both endpoints.
- A `/run` that times out marks the attempt **uncertain**; it is reconciled, never blindly resubmitted.
- Workers must **claim** an attempt before rendering; a stale fencing token is refused.
- Upload video + manifest first, then report completion.

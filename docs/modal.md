# Modal, side by side with RunPod

Every RunPod endpoint also runs on [Modal](https://modal.com). Both providers are live at the same time: each job
says where it renders, each provider has its own global caps and its own project lanes, and the dashboard shows
both. Nothing about RunPod changed.

| Job kind | RunPod endpoint | Modal Function (app `render-modal`) | Worker image (same on both) |
|---|---|---|---|
| `t2v` FastH3 | `RUNPOD_ENDPOINT_T2V` | `fasth3_t2v` | `ghcr.io/aaronx3011/runpod-render-worker` |
| `omni` FastH3 Omni (Ref2VA) | `RUNPOD_ENDPOINT_OMNI` | `fasth3_omni` | same |
| `t2i` MiniMax-H3-Image | `RUNPOD_ENDPOINT_IMAGE_T2I` | `h3image_t2i` | `ghcr.io/aaronx3011/runpod-render-h3image` |
| `edit` MiniMax-H3-Image | `RUNPOD_ENDPOINT_IMAGE_EDIT` | `h3image_edit` | same |

GPU: RTX PRO 6000 (96 GB) on both. Modal list price about $3.39 per GPU-hour plus CPU/RAM, billed per second
including cold start (checked 2026-12). Containers scale to zero after 180 s idle.

Why not B200 for FastH3 (benchmarked 2026-12-10, 5 s 1344x768): a B200 renders about 2x faster (t2v 66 s vs
141 s warm, Omni 29 s vs 60 s) but costs 2.2x per second ($7.49 vs $3.39 per hour), so a clip never costs less
($0.137 vs $0.133 warm t2v, more on cold starts). It also needs a fastvideo-kernel built for sm_100a, and Omni
there runs BF16 attention: the FP4 attention kernels (attn_qat_infer) exist only for sm_120a/sm_121a.

## How it works

```
client ─► control plane ─┬─ provider=runpod ─► RunPod /run  ─► worker ─┐
                         └─ provider=modal  ─► Function.spawn ─► worker ─┤  same code, same callbacks / output
                                   ▲  reconcile: RunPod /status or FunctionCall.get ◄──────────────┘
```

- `jobs.provider` / `attempts.provider` (migration 0002) record the provider; the `runpod_*` attempt columns hold
  that provider's endpoint, job id and status (for Modal: Function name, FunctionCall id).
- `control/modal_backend.py` (`ModalClient`) answers in RunPod's shapes (`run`, `status`, `health`, `cancel`), so
  the scheduler, reconciler, compat facade and dashboard treat both the same. The same safety rule holds: a call
  Modal may have accepted is UNCERTAIN, never resubmitted.
- `modal_workers/app.py` runs the unchanged RunPod workers on Modal: video Functions call `WorkerRuntime.handle`
  (claim with the FunctionCall id, render, upload to the presigned URLs, complete); image Functions call the
  h3image handler and return the image. A Modal Dict (`render-modal-calls`) records started/finished times, which
  give IN_PROGRESS and RunPod-style `delayTime` / `executionTime`.
- Weights: Volume `render-hf-cache`, Hugging Face hub layout, at the same pinned revisions as RunPod
  (`MODELS` in `modal_workers/app.py` must equal `MODEL_REVISION_T2V` / `MODEL_REVISION_OMNI`).

## Choosing the provider

- Public API: `POST /v1/jobs` with `"provider": "modal"` (default `"runpod"`). A provider without an endpoint for
  the kind is refused with 422. The provider is part of the idempotency key's parameters.
- Compat API (DreamVerse):
  - video: the `fastvideo` listener (18090) renders on RunPod, the `fastvideo-modal` listener (18091, same API,
    `--provider modal`) on Modal. On either one, `/runpod/v1/videos` and `/modal/v1/videos` pick explicitly.
  - images: `/runpod/v2/image-t2i|image-edit` render on RunPod, `/runpod/v2/modal-image-t2i|modal-image-edit` on Modal.

## Caps and lanes

| | RunPod | Modal |
|---|---|---|
| video global cap | `MAX_ACTIVE_RENDERS` (7) | `MODAL_MAX_ACTIVE_RENDERS` (7) |
| image global cap | `MAX_ACTIVE_IMAGES` (2) | `MODAL_MAX_ACTIVE_IMAGES` (2) |
| project lane | `projects.max_active` per family | its own, same size |

So one project can render on both at once. `max_containers` in `modal_workers/app.py` (7 video, 2 image) is the
hard stop on Modal's side; keep it equal to the control plane's Modal caps.

## Compile cache (FastH3)

A new container's first render compiles kernels: on an RTX PRO 6000 about 450 s for t2v (mostly torch.compile of
the VAE) and 190 s for Omni, against 140 s / 60 s once warm. `fasth3_t2v` and `fasth3_omni` keep the
torch.compile (inductor), Triton and FlashInfer caches on local disk (`COMPILE_ENV`) and carry them between
containers as one archive per worker image, GPU and kind on the Volume: `/cache/compile/<image tag>-<gpu>-<kind>.tar`.
A container unpacks it before loading the model and, after a job that compiled something new (more than 1 MiB),
writes a new archive under a temporary name, renames it over the old one and commits the Volume. Measured
2026-12-10: the first render on a fresh container drops to about 265 s (t2v) and 135 s (Omni); the archives are
about 90 MB and 30 MB, restored in 1-2 s.

- The CUDA driver's PTX JIT cache (`~/.nv`, ~150 MB a container) is not carried: it missed on every new
  container, even on the same driver version, and only grew.
- A cache directory directly on the Volume does not work: FlashInfer keeps a log file open in it, and Volume
  reload/commit refuse while files are open.
- A new worker image tag starts a new archive (compiled code is only valid for one torch/CUDA/kernel build);
  old archives can be deleted from `/cache/compile/` by hand.
- Restore and save failures are logged and ignored: the worst case is compiling again.

## Setup

1. Weights, once (CPU only, about 265 GB; folders the workers never load are skipped):
   `modal run modal_workers/app.py::prepare` (or `--only t2v|omni|image`).
2. Deploy: `modal deploy modal_workers/app.py`. Redeploy after changing the image tags or pins.
3. Control plane, in `~/.config/runpod-render/control.env` (template: `deploy/control/control.env.example`):
   ```
   MODAL_TOKEN_ID=...            # a token for the control plane: modal token new / dashboard → Settings → API tokens
   MODAL_TOKEN_SECRET=...
   MODAL_ENDPOINT_T2V=fasth3_t2v
   MODAL_ENDPOINT_OMNI=fasth3_omni
   MODAL_ENDPOINT_IMAGE_T2I=h3image_t2i
   MODAL_ENDPOINT_IMAGE_EDIT=h3image_edit
   MODAL_WORKSPACE=<workspace>   # dashboard links
   CONTROL_COMPAT_MODAL_BIND=<vpn-ip>:18091
   ```
   then deploy the control plane (merge to `main` → `deploy-control`, which also runs migration 0002).
4. Smoke test (paid, one image, no control plane): `modal run modal_workers/app.py` writes `modal-smoke.png`.

## Dashboard

The endpoint table lists RunPod and Modal endpoints (Modal ones link to the app page), the tiles show active jobs
and caps per provider, the job list tags each job with its provider, and the worker log of a Modal job streams the
FunctionCall's log (kept after the container stops, unlike RunPod's).

## Lessons carried over from the earlier Modal DreamVerse setup

- Modal containers do not see the deploying shell's environment: every setting is a constant in
  `modal_workers/app.py` or an explicit `env=` of the Function.
- Weights are prepared on CPU into a Volume and read offline (`HF_HUB_OFFLINE=1`); a GPU never downloads.
- `retries=0` and single attempts: a paid render is never repeated behind the control plane's back.
- After an unexpected failure the container stops taking inputs (`stop_fetching_inputs`), so a CUDA error does not
  poison the next job.
- To stop all Modal spending at once: `modal app stop render-modal` (interrupts running jobs). `modal billing` shows
  usage.

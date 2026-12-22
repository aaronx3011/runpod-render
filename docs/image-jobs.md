# MiniMax-H3-Image jobs through the control plane

Status: in progress (task coordinator: runpod-render, "Image jobs through the control plane").

## Why

DreamVerse used to call the two MiniMax-H3-Image RunPod endpoints (`h3-image-t2i`, `h3-image-edit`)
directly, so image generations never reached the control plane: no row in the dashboard's job list, no
stored result, no prompt history. The dashboard only showed the endpoints' health.

## Shape

Image jobs become ordinary control-plane jobs with two new kinds, `t2i` and `edit`. What differs from
video jobs is how an attempt runs and settles:

| | video (`t2v`, `omni`) | image (`t2i`, `edit`) |
|---|---|---|
| worker | FastH3 worker, claims and calls back | `h3image` worker, no callbacks (unchanged) |
| inputs | presigned R2 URLs | reference images inlined as base64 in `/run` (stored in R2 as uploads) |
| output | worker uploads `video.mp4` + `manifest.json` | the image comes back in RunPod `/status` output; the control plane stores it as `{prefix}/image.png` or `.jpg` |
| running | worker claim | RunPod reports `IN_PROGRESS` |
| settled by | complete callback (reconcile as backup) | reconcile only (scheduler loop, and on demand when the client polls) |

### Lanes

Image jobs have their own lane so a 5-minute video render does not hold an image edit back (and the
other way round). The per-project lane (`projects.max_active`) and the global cap are counted per
family: video kinds against `MAX_ACTIVE_RENDERS`, image kinds against `MAX_ACTIVE_IMAGES` (default 2).

### Client API: a RunPod-shaped facade on the compat API

DreamVerse's `dv-sglang-diffusion` plugin already speaks the RunPod job API (`/run`, `/status`,
`/cancel`, `/health`). The compat API (private, VPN only, project `COMPAT_PROJECT`) gains the same
shape under `/runpod/v2/{endpoint}`, where `endpoint` is `image-t2i` or `image-edit`:

- `POST /runpod/v2/{endpoint}/run` `{"input": {prompt, size, seed, images?}}` -> `{"id", "status": "IN_QUEUE"}`
- `GET /runpod/v2/{endpoint}/status/{id}` -> RunPod statuses; on `COMPLETED` the output is
  `{"image": base64, "mime", "width", "height"}` read back from R2. Polling also reconciles the job's
  active attempt, so a result shows up within one client poll instead of one reconcile interval.
- `POST /runpod/v2/{endpoint}/cancel/{id}`, `GET /runpod/v2/{endpoint}/health`

So DreamVerse switches by configuration: `runpod.apiBase: http://10.8.0.13:18090/runpod/v2`,
`generateEndpoint: image-t2i`, `editEndpoint: image-edit`, and `apiKeyEnv: ''` (no key; the plugin
learns to send none).

### Dashboard

Job list shows `t2i` / `edit` rows with prompt, status and duration. The job detail shows a preview of
the image and a download link (no manifest for image jobs).

## Steps

1. Contracts: `JobKind.T2I`, `JobKind.EDIT`, `IMAGE_KINDS`, `ImageParams` (prompt <= 32000, size,
   seed). Public `/v1/jobs` keeps refusing image kinds (images go through the compat facade).
2. Settings: `endpoint_for` covers image kinds; `MAX_ACTIVE_IMAGES`.
3. Scheduler: per-family lanes; image `/run` input built from the job and its uploads; reconcile marks
   `IN_PROGRESS` as running and settles `COMPLETED` by storing the image.
4. Compat API facade + tests.
5. Admin API/dashboard: image preview, download without a manifest.
6. DreamVerse plugin: optional API key; profile points the cloud model at the facade.
7. Deploy (merge -> deploy-control), then a real t2i and edit from DreamVerse appear in the job list.

Known gap: an image attempt whose `/run` answer was lost (UNCERTAIN without a RunPod id) waits for
the lease work of #491, as video attempts do; the image worker never claims, so nothing settles it sooner.

No database migration: `kind` is `String(10)`, and the result reuses the `result_video_*` columns
(the key's extension says what it is).

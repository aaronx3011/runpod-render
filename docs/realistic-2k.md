# The realistic / 2K workflow

Three job kinds on B200s, beside FastH3 (the fast "animated" look) and MiniMax-H3-Image:

| Stage | Animated (fast) | Hyper-realistic |
|---|---|---|
| 1. Image | `t2i` / `edit` (MiniMax-H3-Image) | same |
| 2. Small video, 1344x768 + audio | `t2v` / `omni` (FastH3, RTX PRO 6000) | `real` (B200) |
| 3. Big video, 2560x1440 (vertical: 1440x2560) + the draft's audio | `fast2k` (B200) | `real2k` (B200) |

- `real`: MiniMax-H3 Ref2VA with the community fine-tune **Singularity v2** as its transformer and fal's **Realism
  People LoRA** merged in (1.0), 50 steps, cuDNN attention. Needs at least one image or video reference (audio
  references are allowed beside them; no continuation clip). It also stores a lossless copy of the draft
  (`draft-lossless.mkv`, RGB + audio) next to `video.mp4`, for the 2K step.
- `real2k`: NVIDIA's **Open-H3-Regenerate-2K** (standard forward) on one draft, with its LoRA plus the Realism LoRA
  (0.8): refine at 768p from noise 0.7, then upscale and refine at 2K from 0.7. Keeps the face of the draft.
- `fast2k`: the same model, one plain 2K pass from 0.7 (NVIDIA's LoRA only). For FastH3 takes.

The worker starts `real` and `real2k` prompts with the Realism LoRA's trigger word `r34l1sm` when a prompt does
not already (clients need not know it). All three render 1344x768, 124 frames (5.2 s); `real` also renders vertical video at 768x1344 (9:16, the same grid turned on its side; MiniMax-H3 supports it). The 2K jobs take either: a landscape draft gives 2560x1440, a vertical one 1440x2560, 121 frames. Open-H3-Regenerate-2K's presets are landscape only, so the worker adds the same grids turned on their side and decides by the draft video itself. A 2K job's width and height are its draft's size (1344x768 or 768x1344); with `source_job_id` they must match the source job, and the compat listener fills them in from it (or, for a draft it does not know, from the orientation of the size the request names). These came out of the tests
of 2026-12-08 (Camila, Yuna): the Singularity + Realism draft with the one-pass 2K Realism refine was the best
result; a film finish (grain, halation, curve) is applied afterwards, outside this service.

## Feeding a 2K job

- `POST /v1/jobs` with `"kind": "real2k"` or `"fast2k"` and either
  - `"source_job_id"`: a completed `real`, `t2v` or `omni` job of the same project. A `real` job is read from its
    lossless copy, the others from their `video.mp4`. Nothing is copied: the job references the stored output.
  - or `"reference_upload_ids"`: exactly one video upload (any 16:9 draft; it is scaled and cropped to 1344x768).
- The 2K job records `source_job_id` (migration 0003); the dashboard links it to its draft.

## Where they run

| Kind | Modal Function (app `render-modal`) | RunPod | Setting |
|---|---|---|---|
| `real` | `h3_real` | not yet (phase 3) | `MODAL_ENDPOINT_REAL` / `RUNPOD_ENDPOINT_REAL` |
| `real2k`, `fast2k` | `h3_upscale_2k` (one Function, both kinds) | not yet | `MODAL_ENDPOINT_2K` / `RUNPOD_ENDPOINT_2K` |

- Caps: their own family `hq`, apart from video and image: `MODAL_MAX_ACTIVE_HQ` (2) and `MAX_ACTIVE_HQ` (2), each
  for real + 2K together; project lanes per family as before. `max_containers` in `modal_workers/app.py` is 2 per
  Function.
- Revisions: the workers report `REAL_MODEL_REVISION` / `UPSCALE_MODEL_REVISION` (contracts); the control plane's
  `MODEL_REVISION_REAL` / `MODEL_REVISION_2K` default to them.
- Code: `src/runpod_render/worker/hq_generator.py` (both generators), `hq_weights.py` (weights layout,
  download and the Singularity conversion). The Modal image is built in `modal_workers/app.py` (`hq_image`: torch
  2.11 / CUDA 13, diffusers at a pinned main commit, NVlabs/Sana's Open-H3-Regenerate-2K code).

## Compat API (DreamVerse)

DreamVerse's client builds URLs from the host only, so each model id has its own listener (private address only):

| Listener | Port | Model id | Task | Job |
|---|---|---|---|---|
| `fastvideo-real` | 18092 | `h3-real` | `ref2va` | `real` |
| `fastvideo-real-2k` | 18093 | `h3-real-2k` | `v2v` | `real2k` |
| `fastvideo-2k` | 18094 | `open-h3-regenerate-2k` | `v2v` | `fast2k` |

`COMPAT_HQ_PROVIDER` (default `modal`) says where they render. A `v2v` request sends the draft as its one
`video_reference`; when those bytes are the video of a completed job of the project, the 2K job uses that job as its
source (so a `real` draft is upscaled from its lossless copy). The output size in the request is ignored.

## Weights (Modal Volume `render-hf-cache`, under `/cache`)

| Folder | What | Size |
|---|---|---|
| `regen2k/` | Open-H3-Regenerate-2K (base MiniMax-H3 diffusers, LoRA, latent upsampler) | ~157 GB |
| `h3sing/` | Singularity v2 as `transformer_ref` + links into `regen2k/base_model`, audio VAE | ~62 GB |
| `loras/` | fal Realism People LoRA | <1 GB |

`modal run modal_workers/app.py::check_hq` lists what is present. A fresh Volume (or RunPod's, phase 3) is filled
with `modal run modal_workers/app.py::prepare_hq` (CPU, `--what regen2k|realism|singularity|all`). The Singularity
conversion checks every tensor against the base MiniMax-H3 transformer (cosine) and refuses a bad mapping.

## Cost and time (Modal B200, list price about $6.25/h, measured on the test runs)

| Job | Cold container | Warm |
|---|---|---|
| `real` | ~1 min load + ~7.5 min render | ~7.5 min, about $0.75 |
| `real2k` | ~1.5 min load + ~2.5 min | ~2.5 min, about $0.30 |
| `fast2k` | ~1.5 min load + ~2 min | ~2 min, about $0.20 |

Containers stay up 120 s after a job (`HQ_SCALEDOWN_S`).

## Setup

1. `modal run modal_workers/app.py::check_hq` (weights present?), then `modal deploy modal_workers/app.py`.
2. Control plane env: `MODAL_ENDPOINT_REAL=h3_real`, `MODAL_ENDPOINT_2K=h3_upscale_2k`, and the three
   `CONTROL_COMPAT_*_BIND` addresses (`deploy/control/control.env.example`). Deploying runs migration 0003.
3. DreamVerse: model entries for `h3-real`, `h3-real-2k` and `open-h3-regenerate-2k` pointing at the three listeners.

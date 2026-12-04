# MiniMax-H3-Image worker (RunPod Serverless)

Text-to-image and image editing with [MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image)
(33B DiT, 6 steps) on SGLang, on one **RTX PRO 6000 Blackwell (96 GB)**. One image, two endpoints:

| Endpoint | `ENDPOINT_TASK` | Takes |
|---|---|---|
| `h3-image-t2i` | `t2i` | prompt, size, seed |
| `h3-image-edit` | `edit` | prompt, size, seed, 1–16 reference images (`<Picture k>` in the prompt) |

SGLang's cookbook measures this card (all components resident, BF16, six steps, warm): 2048×2048 text-to-image
3.4 s, editing 5.6 s; about 16 MP 18–22 s. Peak memory at 4K is about 92 GiB, so one job runs at a time.

Code: [`src/runpod_render/h3image/handler.py`](../src/runpod_render/h3image/handler.py) (input and output
format in its docstring); tests: `tests/test_h3image_handler.py`.

## Start-up

1. Find the `MiniMaxAI/MiniMax-H3-Image` snapshot in the RunPod model cache
   (`/runpod-volume/huggingface-cache/hub`).
2. Compose `/tmp/MiniMax-H3-Image`: symlinks to the original checkpoint (`transformer/`, `vae/`,
   `text_encoder/`, `tokenizer/`, `processor/`, `pdd_*`) and a `model_index.json` whose text encoder points at
   the snapshot's own `text_encoder/` instead of the separate `MiniMaxAI/MiniMax-H3` repo (one endpoint caches
   one repo; the copies are identical).
3. `sglang serve --model-path /tmp/MiniMax-H3-Image --warmup-mode off $SGLANG_ARGS` on localhost, wait for
   `/v1/models`, then take jobs.

## Build

The `h3image-worker` workflow builds on every push to `main` that touches `h3image/` or the handler, and pushes
`ghcr.io/aaronx3011/runpod-render-h3image:<git sha>`. Base: `lmsysorg/sglang:v1.0.0-cu130-runtime`, pinned by
digest in [`pins.env`](pins.env).

## RunPod endpoint settings (both endpoints)

| Setting | Value |
|---|---|
| GPU | RTX PRO 6000 (96 GB) |
| Allowed CUDA versions | 13.0 and newer |
| Model (model caching) | `MiniMaxAI/MiniMax-H3-Image` (about 204 GB: the repo also holds diffusers copies) |
| Container disk | 40 GB |
| Workers | min 0, max per budget |
| Idle timeout | 120–300 s |
| Execution timeout | 900 s |
| FlashBoot | on |
| Env | `ENDPOINT_TASK=t2i` or `ENDPOINT_TASK=edit` |

## Runtime environment

| Env | Default | Meaning |
|---|---|---|
| `ENDPOINT_TASK` | required | `t2i` or `edit`; a job for the other task is refused |
| `SGLANG_ARGS` | `--component-residency all=resident` | Extra `sglang serve` flags. For less memory: component offload (drop the flag), or FP8 DiT + encoder per the SGLang cookbook |
| `MODEL_ID` / `MODEL_REVISION` | `MiniMaxAI/MiniMax-H3-Image` / `refs/main` | Snapshot to load |
| `MODEL_DIR` | unset | Load this ready directory instead (local tests) |
| `HF_CACHE_ROOT` | `/runpod-volume/huggingface-cache/hub` | Model-cache root |
| `OUTPUT_INLINE_MAX_BYTES` | `15000000` | Larger PNGs (base64) come back as quality-95 JPEG |
| `STARTUP_TIMEOUT_S` / `RENDER_TIMEOUT_S` | `1800` / `900` | |

## Limits

RunPod's `/run` takes at most 10 MB of input, so reference images are sent as JPEG (quality 95) by DreamVerse
when the PNGs would not fit. Results are kept 30 minutes after a job completes.

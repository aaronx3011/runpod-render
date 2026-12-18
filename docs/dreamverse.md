# Using DreamVerse with runpod-render

DreamVerse renders through its `@dv/fastvideo` plugin, which talks to a FastVideo server
(`GET /v1/model_info`, `POST /v1/videos`, …). The control plane runs a **FastVideo-compatible
service** that turns those calls into queued jobs on RunPod, so DreamVerse needs only a config
change: point its `baseUrl` at that service. Shots without references go to the t2v endpoint; shots
with references go to the Omni (Ref2VA) endpoint.

```text
DreamVerse (your Mac) ──VPN──> fastvideo compat service (runner machine :18090)
                                  └─> job queue (Postgres) ─> scheduler ─┬─> RunPod fasth3-t2v  ─> R2
                                                                         └─> RunPod fasth3-omni ─> R2
```

## What works today

| | |
|---|---|
| Tasks | text to video (`t2v` / `t2va`) and reference to video (`ref2v` / `ref2va`, FastH3 Omni), both with audio |
| Duration | 5 s (124 frames). The model can do 5–15 s; we cap at 124 frames for now |
| Sizes | width ≤ 1344, height ≤ 768, both multiples of 16 (e.g. 1344×768, 832×480, 768×768) |
| References | `image_reference` / `video_reference` / `audio_reference` as `data:` URLs: up to 9 images, 3 videos, 3 audio clips, 12 in all; audio needs an image or video too. Stored in R2 once per project (same bytes are reused) |
| Auth | none: the service is reachable only on the VPN |

## 1. Check that your Mac can reach it

Connected to the VPN:

```bash
curl -s http://<runner-vpn-ip>:18090/v1/model_info
```

Expected: `{"served_model_name":"fasth3","backend":"runpod-render"}`.

## 2. Add the model to your DreamVerse profile

Edit `~/.local/state/dsh-video-harness/profiles/video-harness/cordis.patch.yml`. In the
`dv-fastvideo` entry, add a `t2v` and a `ref2v` task for `fasth3`:

```yaml
- id: dv-fastvideo
  disabled: false
  config:
    models:
      fasth3:
        t2v:
          baseUrl: http://<runner-vpn-ip>:18090
          task: t2va
          asyncJobs: true          # submit + poll; no long-held HTTP request
          pollIntervalMs: 2000
          displayName: FastH3 (RunPod)
          modelFacts:
            modelId: fasth3
            frameSizes:
              '16:9': { 480p: [832, 480], 768p: [1344, 768] }
              '9:16': { 480p: [480, 832], 768p: [768, 1344] }
              '1:1':  { 480p: [480, 480], 768p: [768, 768] }
            numFramesByDurationSec: { 5: 124 }
            maxReferences: 0
            referenceMediaTypes: {}
        ref2v:
          baseUrl: http://<runner-vpn-ip>:18090
          task: ref2va
          asyncJobs: true
          pollIntervalMs: 2000
          displayName: FastH3 Omni (RunPod)
          modelFacts:
            modelId: fasth3
            frameSizes:
              '16:9': { 480p: [832, 480], 768p: [1344, 768] }
              '9:16': { 480p: [480, 832], 768p: [768, 1344] }
              '1:1':  { 480p: [480, 480], 768p: [768, 768] }
            numFramesByDurationSec: { 5: 124 }
            maxReferences: 12
            referenceMediaTypes: { image: { maxCount: 9 }, video: { maxCount: 3 }, audio: { maxCount: 3 } }
```

Notes:
- Every model renders vertical (9:16) video too, within the same pixel budget as 1344x768: FastH3 t2v and Omni at
  768x1344 or 480x832, `h3-real` at 768x1344, and the 2K entries (`h3-real-2k`, `open-h3-regenerate-2k`) list
  `'9:16': { 1440p: [1440, 2560] }` beside `'16:9': { 1440p: [2560, 1440] }`. A vertical draft gives a vertical 2K
  video; the size DreamVerse asks for only matters when the draft is not a job of this service.

Check the merged config (`DSH_HOME` as `run_harness_local.sh` sets it):

```bash
DSH_HOME="$HOME/.local/state/dsh-video-harness" \
  node --import tsx/esm apps/cli/src/bin.ts --profile video-harness --dump-config | grep -A3 <runner-vpn-ip>
```

## 3. Start DreamVerse and render

Start it as usual (for example `cloud/run_harness_local.sh`; the Vast tunnel warning can be
ignored). Ask for a short scene. Each 5 s shot becomes one job:

- **Dashboard:** `https://<public-control-host>/dashboard`, project `dreamverse`.
  You see the queue, the RunPod worker starting, the timeline and the live worker log.
- **Timing** (measured 2026-11-30, 832×480, 5 s): a shot on a **warm** worker renders in about
  **35 s** (41 s on the GPU in total, about $0.05). The first shot after a quiet period waits for a
  cold start: 2–6 min to get a worker (longer right after a new worker image), then about 30 s to
  load the model and a slower first render (about 4 min, one-time compilation). A worker stays warm
  for 2 minutes after its last shot, so shots of one scene mostly run warm.
- **Omni timing** (measured 2026-11-30, 832×480, 5 s, one image reference): the first render on a
  new worker took 142 s including one-time compilation; the model loads in about 30 s. The very first
  start of the endpoint waited 16 min while RunPod cached the 108 GB model on the host (not billed);
  later cold starts on a host that has it cached skip that.
- **Parallelism:** the `dreamverse` project runs one render at a time (`max_active=1`); other shots
  queue. Raising it also needs the endpoint's max workers raised (RunPod account cap: 5).

## Troubleshooting

| Symptom | Cause |
|---|---|
| `fetch failed` / connection refused | VPN not connected, or the compat service is down (`curl …/v1/model_info`) |
| `FastVideo serves …; modelFacts.modelId is …` | `modelId` must be `fasth3` |
| HTTP 400 `invalid request: params.num_frames` | only 124 frames (5 s) is accepted |
| HTTP 400 `reference-to-video is not configured` | `RUNPOD_ENDPOINT_OMNI` is not set on the control plane |
| HTTP 400 `... references must be data:...;base64 URLs` | only inline references are accepted (no remote URLs or file ids) |
| Job `failed` on the dashboard | open it: the error and the worker log say why |

## Operator notes

- Service: `fastvideo` in `deploy/control/compose.yaml`, bound to `CONTROL_COMPAT_BIND`
  (`<runner-vpn-ip>:18090` on the dev machine); every request acts as project `COMPAT_PROJECT`
  (`dreamverse`). Never route the public proxy to it: it has no authentication.
- Code: `src/runpod_render/control/fastvideo_compat.py`.

# Using DreamVerse with runpod-render

DreamVerse renders through its `@dv/fastvideo` plugin, which talks to a FastVideo server
(`GET /v1/model_info`, `POST /v1/videos`, …). The control plane runs a **FastVideo-compatible
service** that turns those calls into queued jobs on the RunPod endpoint, so DreamVerse needs only
a config change: point its `baseUrl` at that service.

```text
DreamVerse (your Mac) ──VPN──> fastvideo compat service (runner machine :18090)
                                  └─> job queue (Postgres) ─> scheduler ─> RunPod fasth3-t2v ─> R2
```

## What works today

| | |
|---|---|
| Task | text to video, with audio (`t2v` / `t2va`) |
| Duration | 5 s (124 frames). The model can do 5–15 s; we cap at 124 frames for now |
| Sizes | width ≤ 1344, height ≤ 768, both multiples of 16 (e.g. 1344×768, 832×480, 768×768) |
| References / `ref2v` / Omni | not yet: needs the Omni endpoint (task #488). Requests with references get HTTP 400 |
| Auth | none: the service is reachable only on the VPN |

## 1. Check that your Mac can reach it

Connected to the VPN:

```bash
curl -s http://<runner-vpn-ip>:18090/v1/model_info
```

Expected: `{"served_model_name":"fasth3","backend":"runpod-render"}`.

## 2. Add the model to your DreamVerse profile

Edit `~/.local/state/dsh-video-harness/profiles/video-harness/cordis.patch.yml`. In the
`dv-fastvideo` entry, add a `t2v` task for `fasth3` (keep any other entries you use):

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
              '1:1':  { 480p: [480, 480], 768p: [768, 768] }
            numFramesByDurationSec: { 5: 124 }
            maxReferences: 0
            referenceMediaTypes: {}
```

Notes:
- Portrait (9:16) is left out on purpose: our height limit is 768.
- If your patch already has a `ref2v` entry pointing at the Vast tunnel (`127.0.0.1:18000`), it can
  stay for reference-based shots; only `t2v` goes to RunPod.

Check the merged config:

```bash
node --import tsx/esm apps/cli/src/bin.ts --profile video-harness --dump-config | grep -A3 <runner-vpn-ip>
```

## 3. Start DreamVerse and render

Start it as usual (for example `cloud/run_harness_local.sh`; the Vast tunnel warning can be
ignored for `t2v`). Ask for a short scene. Each 5 s shot becomes one job:

- **Dashboard:** `https://<public-control-host>/dashboard`, project `dreamverse`.
  You see the queue, the RunPod worker starting, the timeline and the live worker log.
- **Timing** (measured 2026-11-30, 832×480, 5 s): a shot on a **warm** worker renders in about
  **35 s** (41 s on the GPU in total, about $0.05). The first shot after a quiet period waits for a
  cold start: 2–6 min to get a worker (longer right after a new worker image), then about 30 s to
  load the model and a slower first render (about 4 min, one-time compilation). A worker stays warm
  for 2 minutes after its last shot, so shots of one scene mostly run warm.
- **Parallelism:** the `dreamverse` project runs one render at a time (`max_active=1`); other shots
  queue. Raising it also needs the endpoint's max workers raised (RunPod account cap: 5).

## Troubleshooting

| Symptom | Cause |
|---|---|
| `fetch failed` / connection refused | VPN not connected, or the compat service is down (`curl …/v1/model_info`) |
| `FastVideo serves …; modelFacts.modelId is …` | `modelId` must be `fasth3` |
| HTTP 400 `invalid request: params.num_frames` | only 124 frames (5 s) is accepted |
| HTTP 400 `references are not supported yet` | a `ref2v`/reference shot was routed here; Omni is not deployed yet |
| Job `failed` on the dashboard | open it: the error and the worker log say why |

## Operator notes

- Service: `fastvideo` in `deploy/control/compose.yaml`, bound to `CONTROL_COMPAT_BIND`
  (`<runner-vpn-ip>:18090` on the dev machine); every request acts as project `COMPAT_PROJECT`
  (`dreamverse`). Never route the public proxy to it: it has no authentication.
- Code: `src/runpod_render/control/fastvideo_compat.py`.

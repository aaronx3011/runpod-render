#!/bin/bash
# Register on first start (needs RUNNER_TOKEN), then run. The registration lives in a volume, so
# restarts and recreations reuse it and the token is not needed again.
set -euo pipefail
cd /opt/actions-runner
if [ ! -f .runner ]; then
  : "${RUNNER_TOKEN:?set RUNNER_TOKEN (registration token, valid 1 hour) for the first start}"
  ./config.sh --unattended --replace \
    --url "https://github.com/${REPO:-aaronx3011/runpod-render}" \
    --token "$RUNNER_TOKEN" \
    --name "${RUNNER_NAME:-runpod-render-dev}" \
    --labels "${RUNNER_LABELS:-lesbian}" \
    --work /work
fi
unset RUNNER_TOKEN
exec ./run.sh

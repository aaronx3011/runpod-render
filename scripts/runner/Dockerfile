# Self-hosted GitHub Actions runner for this repository, as a container on the dev machine.
# It drives the host Docker daemon through the mounted socket (builds the CPU control-plane image
# and runs deploy/control/compose.yaml); it never builds or runs CUDA/GPU code.
# DOCKER_GID must match the group id of the host's /var/run/docker.sock.
ARG RUNNER_VERSION=2.338.0
FROM docker:27-cli AS docker-cli

FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
  && apt-get install -y -qq --no-install-recommends ca-certificates curl git jq \
  && rm -rf /var/lib/apt/lists/*
COPY --from=docker-cli /usr/local/bin/docker /usr/local/bin/docker
COPY --from=docker-cli /usr/local/libexec/docker/cli-plugins/docker-compose /usr/local/libexec/docker/cli-plugins/docker-compose

ARG RUNNER_VERSION
RUN curl -fsSL -o /tmp/runner.tar.gz \
      "https://github.com/actions/runner/releases/download/v${RUNNER_VERSION}/actions-runner-linux-x64-${RUNNER_VERSION}.tar.gz" \
  && mkdir /opt/actions-runner \
  && tar xzf /tmp/runner.tar.gz -C /opt/actions-runner \
  && rm /tmp/runner.tar.gz \
  && /opt/actions-runner/bin/installdependencies.sh \
  && rm -rf /var/lib/apt/lists/*

ARG DOCKER_GID=999
# Same uid as the host user, so the mounted control.env can stay mode 600.
ARG RUNNER_UID=1000
RUN (userdel -r ubuntu 2>/dev/null || true) \
  && groupadd -g "${DOCKER_GID}" hostdocker \
  && useradd -m -s /bin/bash -u "${RUNNER_UID}" runner \
  && usermod -aG hostdocker runner \
  && mkdir -p /work /home/runner/.config/runpod-render \
  && chown -R runner:runner /opt/actions-runner /work /home/runner
COPY --chmod=0755 job-guard.sh /usr/local/bin/job-guard.sh
COPY --chmod=0755 entrypoint.sh /entrypoint.sh
# Refuse anything but push/workflow_dispatch on main of this repository, before any step runs.
ENV ACTIONS_RUNNER_HOOK_JOB_STARTED=/usr/local/bin/job-guard.sh
USER runner
WORKDIR /home/runner
ENTRYPOINT ["/entrypoint.sh"]

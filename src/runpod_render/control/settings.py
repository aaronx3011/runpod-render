"""Control plane configuration, read from the environment (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass, fields

from runpod_render.contracts import (
    HQ_KINDS,
    IMAGE_KINDS,
    REAL_MODEL_REVISION,
    UPSCALE_KINDS,
    UPSCALE_MODEL_REVISION,
    JobKind,
    Provider,
)


class ConfigError(RuntimeError):
    pass


def _env(name: str, default: str | None = None) -> str | None:
    v = os.environ.get(name)
    return v if v not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    database_url: str
    attempt_token_secret: str
    public_base_url: str  # what RunPod workers call back to, e.g. https://render-dev.example.com
    s3_bucket: str
    s3_endpoint_url: str | None = None
    # Endpoint used when presigning, if clients/workers reach S3 at a different address than we do.
    s3_presign_endpoint_url: str | None = None
    s3_region: str = "auto"
    s3_access_key_id: str | None = None
    s3_secret_access_key: str | None = None
    runpod_api_base: str = "https://api.runpod.ai"
    runpod_api_key: str = ""
    # RunPod management API (worker logs for the dashboard); empty disables log streaming.
    runpod_mgmt_base: str = "https://api.runpod.io"
    runpod_endpoint_t2v: str = ""
    runpod_endpoint_omni: str = ""
    # MiniMax-H3-Image endpoints: DreamVerse calls them directly; the dashboard only shows their health.
    runpod_endpoint_image_t2i: str = ""
    runpod_endpoint_image_edit: str = ""
    # The realistic / 2K workflow on B200s (docs/realistic-2k.md): REAL drafts, and one endpoint for REAL2K + FAST2K.
    runpod_endpoint_real: str = ""
    runpod_endpoint_2k: str = ""
    runpod_webhook_secret: str = ""
    # Modal (modal_workers/app.py), side by side with RunPod. The SDK reads MODAL_TOKEN_ID / MODAL_TOKEN_SECRET.
    # Each endpoint is a Function name in MODAL_APP; empty disables that kind on Modal.
    modal_app: str = "render-modal"
    modal_environment: str = ""  # Modal environment of the app; empty: the workspace default
    modal_workspace: str = ""  # only for dashboard links to the Modal app page
    modal_endpoint_t2v: str = ""
    modal_endpoint_omni: str = ""
    modal_endpoint_image_t2i: str = ""
    modal_endpoint_image_edit: str = ""
    modal_endpoint_real: str = ""
    modal_endpoint_2k: str = ""
    # Modal's own caps; RunPod keeps MAX_ACTIVE_RENDERS / MAX_ACTIVE_IMAGES / MAX_ACTIVE_HQ
    modal_max_active_renders: int = 7
    modal_max_active_images: int = 2
    modal_max_active_hq: int = 2
    # Spending page (docs/spending.md): how often the providers' billing is read, and how far back. 0 disables it.
    spend_interval_s: float = 600.0
    spend_backfill_days: int = 180
    modal_billing: bool = False  # a Modal token is present; the SDK reads it itself
    fireworks_api_key: str = ""  # only for its billing numbers
    admin_api_key: str = ""  # bearer key for /admin/v1 and the dashboard; empty disables them
    runpod_timeout_s: float = 10.0
    runpod_execution_timeout_s: int = 1800  # RunPod policy.executionTimeout
    model_revision_t2v: str = ""
    model_revision_omni: str = ""
    model_revision_real: str = REAL_MODEL_REVISION
    model_revision_2k: str = UPSCALE_MODEL_REVISION
    max_active_renders: int = 7
    max_active_images: int = 2  # image jobs have their own global cap (and project lanes), see docs/image-jobs.md
    max_active_hq: int = 2  # REAL / REAL2K / FAST2K together (B200s), see docs/realistic-2k.md
    scheduler_interval_s: float = 2.0
    reconcile_interval_s: float = 15.0
    presign_ttl_s: int = 12 * 3600  # PUT URLs must outlive RunPod queueing + render
    download_ttl_s: int = 3600
    lease_s: int = 600  # claim/progress extend attempt.lease_expires_at by this much (expiry: #491)
    submitting_grace_s: int = 60  # a SUBMITTING row older than this is treated as UNCERTAIN

    @property
    def callback_base_url(self) -> str:
        return f"{self.public_base_url.rstrip('/')}/worker/v1"

    def webhook_url(self, attempt_id: str) -> str | None:
        if not self.runpod_webhook_secret:
            return None
        return f"{self.public_base_url.rstrip('/')}/runpod/webhook/{self.runpod_webhook_secret}?attempt_id={attempt_id}"

    def _endpoints(self, provider: Provider | str) -> dict[JobKind, str]:
        if Provider(provider) == Provider.MODAL:
            return {JobKind.T2V: self.modal_endpoint_t2v, JobKind.OMNI: self.modal_endpoint_omni,
                    JobKind.T2I: self.modal_endpoint_image_t2i, JobKind.EDIT: self.modal_endpoint_image_edit,
                    JobKind.REAL: self.modal_endpoint_real, JobKind.REAL2K: self.modal_endpoint_2k,
                    JobKind.FAST2K: self.modal_endpoint_2k}
        return {JobKind.T2V: self.runpod_endpoint_t2v, JobKind.OMNI: self.runpod_endpoint_omni,
                JobKind.T2I: self.runpod_endpoint_image_t2i, JobKind.EDIT: self.runpod_endpoint_image_edit,
                JobKind.REAL: self.runpod_endpoint_real, JobKind.REAL2K: self.runpod_endpoint_2k,
                JobKind.FAST2K: self.runpod_endpoint_2k}

    def endpoint_for(self, kind: JobKind, provider: Provider | str = Provider.RUNPOD) -> str:
        ep = self._endpoints(provider)[JobKind(kind)]
        if not ep:
            name = "RunPod endpoint" if Provider(provider) == Provider.RUNPOD else "Modal function"
            raise ConfigError(f"no {name} configured for kind {kind}")
        return ep

    def providers_for(self, kind: JobKind) -> list[Provider]:
        """The providers that serve this kind, RunPod first."""
        return [p for p in Provider if self._endpoints(p)[JobKind(kind)]]

    @property
    def dashboard_endpoints(self) -> dict[str, tuple[Provider, str]]:
        """Every endpoint the dashboard watches, by label, in display order; unset ones are absent.

        RunPod labels are the kind ("t2v", "image t2i"); Modal labels carry a "modal " prefix. REAL2K and FAST2K
        share one endpoint, shown once as "2k".
        """
        labels = {JobKind.T2V: "t2v", JobKind.OMNI: "omni", JobKind.T2I: "image t2i", JobKind.EDIT: "image edit",
                  JobKind.REAL: "real", JobKind.REAL2K: "2k"}
        out: dict[str, tuple[Provider, str]] = {}
        for provider in Provider:
            prefix = "" if provider == Provider.RUNPOD else f"{provider.value} "
            for kind, ep in self._endpoints(provider).items():
                if ep and kind in labels:
                    out[prefix + labels[kind]] = (provider, ep)
        return out

    def model_revision_for(self, kind: JobKind) -> str:
        if kind in IMAGE_KINDS:
            return ""  # the image endpoints pin their model in the RunPod console (h3image/pins.env)
        if kind == JobKind.REAL:
            return self.model_revision_real
        if kind in UPSCALE_KINDS:
            return self.model_revision_2k
        return self.model_revision_t2v if kind == JobKind.T2V else self.model_revision_omni

    def max_active_for(self, kind: JobKind | str, provider: Provider | str = Provider.RUNPOD) -> int:
        """The global cap of the kind's family (video, image or hq) on one provider."""
        kind = JobKind(kind)
        modal = Provider(provider) == Provider.MODAL
        if kind in IMAGE_KINDS:
            return self.modal_max_active_images if modal else self.max_active_images
        if kind in HQ_KINDS:
            return self.modal_max_active_hq if modal else self.max_active_hq
        return self.modal_max_active_renders if modal else self.max_active_renders

    @classmethod
    def from_env(cls, **overrides) -> Settings:
        fallback_rev = _env("MODEL_REVISION", "")
        values: dict = {
            "database_url": _env("DATABASE_URL"),
            "attempt_token_secret": _env("ATTEMPT_TOKEN_SECRET"),
            "public_base_url": _env("PUBLIC_BASE_URL", "http://localhost:8080"),
            "s3_bucket": _env("S3_BUCKET", "runpod-render"),
            "s3_endpoint_url": _env("S3_ENDPOINT_URL"),
            "s3_presign_endpoint_url": _env("S3_PRESIGN_ENDPOINT_URL"),
            "s3_region": _env("S3_REGION", "auto"),
            "s3_access_key_id": _env("S3_ACCESS_KEY_ID"),
            "s3_secret_access_key": _env("S3_SECRET_ACCESS_KEY"),
            "runpod_api_base": _env("RUNPOD_API_BASE", "https://api.runpod.ai"),
            "runpod_api_key": _env("RUNPOD_API_KEY", ""),
            "runpod_mgmt_base": _env("RUNPOD_MGMT_BASE", "https://api.runpod.io"),
            "runpod_endpoint_t2v": _env("RUNPOD_ENDPOINT_T2V", ""),
            "runpod_endpoint_omni": _env("RUNPOD_ENDPOINT_OMNI", ""),
            "runpod_endpoint_image_t2i": _env("RUNPOD_ENDPOINT_IMAGE_T2I", ""),
            "runpod_endpoint_image_edit": _env("RUNPOD_ENDPOINT_IMAGE_EDIT", ""),
            "runpod_endpoint_real": _env("RUNPOD_ENDPOINT_REAL", ""),
            "runpod_endpoint_2k": _env("RUNPOD_ENDPOINT_2K", ""),
            "runpod_webhook_secret": _env("RUNPOD_WEBHOOK_SECRET", ""),
            "modal_app": _env("MODAL_APP", "render-modal"),
            "modal_environment": _env("MODAL_ENVIRONMENT", ""),
            "modal_workspace": _env("MODAL_WORKSPACE", ""),
            "modal_endpoint_t2v": _env("MODAL_ENDPOINT_T2V", ""),
            "modal_endpoint_omni": _env("MODAL_ENDPOINT_OMNI", ""),
            "modal_endpoint_image_t2i": _env("MODAL_ENDPOINT_IMAGE_T2I", ""),
            "modal_endpoint_image_edit": _env("MODAL_ENDPOINT_IMAGE_EDIT", ""),
            "modal_endpoint_real": _env("MODAL_ENDPOINT_REAL", ""),
            "modal_endpoint_2k": _env("MODAL_ENDPOINT_2K", ""),
            "modal_billing": bool(_env("MODAL_TOKEN_ID") and _env("MODAL_TOKEN_SECRET")),
            "fireworks_api_key": _env("FIREWORKS_API_KEY", ""),
            "admin_api_key": _env("ADMIN_API_KEY", ""),
            "model_revision_t2v": _env("MODEL_REVISION_T2V", fallback_rev),
            "model_revision_omni": _env("MODEL_REVISION_OMNI", fallback_rev),
            "model_revision_real": _env("MODEL_REVISION_REAL", REAL_MODEL_REVISION),
            "model_revision_2k": _env("MODEL_REVISION_2K", UPSCALE_MODEL_REVISION),
        }
        numeric = {
            "runpod_timeout_s": ("RUNPOD_TIMEOUT_S", float),
            "runpod_execution_timeout_s": ("RUNPOD_EXECUTION_TIMEOUT_S", int),
            "max_active_renders": ("MAX_ACTIVE_RENDERS", int),
            "max_active_images": ("MAX_ACTIVE_IMAGES", int),
            "max_active_hq": ("MAX_ACTIVE_HQ", int),
            "modal_max_active_renders": ("MODAL_MAX_ACTIVE_RENDERS", int),
            "modal_max_active_images": ("MODAL_MAX_ACTIVE_IMAGES", int),
            "modal_max_active_hq": ("MODAL_MAX_ACTIVE_HQ", int),
            "scheduler_interval_s": ("SCHEDULER_INTERVAL_S", float),
            "reconcile_interval_s": ("RECONCILE_INTERVAL_S", float),
            "spend_interval_s": ("SPEND_INTERVAL_S", float),
            "spend_backfill_days": ("SPEND_BACKFILL_DAYS", int),
            "presign_ttl_s": ("PRESIGN_TTL_S", int),
            "download_ttl_s": ("DOWNLOAD_TTL_S", int),
            "lease_s": ("LEASE_S", int),
            "submitting_grace_s": ("SUBMITTING_GRACE_S", int),
        }
        for key, (env, conv) in numeric.items():
            raw = _env(env)
            if raw is not None:
                values[key] = conv(raw)
        values.update(overrides)
        missing = [k for k in ("database_url", "attempt_token_secret") if not values.get(k)]
        if missing:
            raise ConfigError(f"missing required settings: {', '.join(m.upper() for m in missing)}")
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in values.items() if k in known})

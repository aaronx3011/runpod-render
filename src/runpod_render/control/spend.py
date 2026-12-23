"""What the GPU and model providers charged, by hour (docs/spending.md).

`SpendCollector` runs as a thread beside the scheduler and copies each provider's own billing numbers into
`spend_hourly`. Nothing here is computed from render times: Modal and RunPod report the charge itself, and
Fireworks reports usage priced with the account's prices.

  each cycle:  re-read the last RECENT days of every provider (providers correct recent hours), then read older
               weeks until SPEND_BACKFILL_DAYS are covered, slowly: Modal limits how often its report is read.
A window is replaced in one transaction, so a failed read never leaves a half-empty day; a provider that fails
keeps its old rows and records the error in `spend_sync`, and the others go on.

Hours are UTC. `summarize` groups them into days of the reader's time zone.
"""

from __future__ import annotations

import logging
import threading
from collections import defaultdict
from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

import httpx
from sqlalchemy import delete, func, select, text
from sqlalchemy.orm import Session

from runpod_render.contracts import JobStatus

from .context import Context
from .db import Job, SpendHour, SpendSync, utcnow
from .settings import Settings

log = logging.getLogger("runpod_render.spend")

SPEND_LOCK_KEY = 0x72720003  # xact lock: one writer of spend_* at a time
RECENT = timedelta(days=3)
CHUNK = timedelta(days=7)  # Modal's limit for one hourly report; RunPod allows 30 days
HOUR = timedelta(hours=1)

Row = tuple[datetime, str, Decimal]  # UTC hour, item, USD


class SpendError(RuntimeError):
    """A provider's billing could not be read. The message is shown on the dashboard: never put a key in it."""


def _hour(value: str | datetime) -> datetime:
    dt = datetime.fromisoformat(value) if isinstance(value, str) else value
    dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return dt.replace(minute=0, second=0, microsecond=0)


def _z(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------- providers


RUNPOD_ITEMS = {"serverlessAmount": "Serverless GPUs", "gpuCloudAmount": "GPU pods", "cpuCloudAmount": "CPU pods",
                "storageAmount": "Storage", "runpodEndpointAmount": "Public endpoints"}


class RunPodSpend:
    """RunPod's account billing (GraphQL). It is per product, not per endpoint: RunPod returns no endpoint id."""

    name = "runpod"

    def __init__(self, base_url: str, api_key: str, *, transport: httpx.BaseTransport | None = None) -> None:
        self.url = base_url.rstrip("/") + "/graphql"
        self.http = httpx.Client(timeout=30, transport=transport, headers={"Authorization": f"Bearer {api_key}"})

    def _query(self, query: str) -> dict:
        try:
            r = self.http.post(self.url, json={"query": query})
            body = r.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise SpendError(f"RunPod billing: {type(exc).__name__}") from None
        if body.get("errors") or not (body.get("data") or {}).get("myself"):
            msg = (body.get("errors") or [{}])[0].get("message") or f"HTTP {r.status_code}"
            raise SpendError(f"RunPod billing: {msg}"[:300])
        return body["data"]["myself"]

    def fetch(self, start: datetime, end: datetime) -> list[Row]:
        d = self._query(f'{{ myself {{ billing(input: {{granularity: HOURLY, startDate: "{_z(start)}", '
                        f'endDate: "{_z(end)}"}}) {{ summary {{ time {" ".join(RUNPOD_ITEMS)} }} }} }} }}')
        return [(_hour(s["time"]), item, Decimal(str(s[key])))
                for s in d["billing"]["summary"] for key, item in RUNPOD_ITEMS.items() if s.get(key)]

    def balance(self) -> Decimal | None:
        value = self._query("{ myself { clientBalance } }").get("clientBalance")
        return None if value is None else Decimal(str(value))


class ModalSpend:
    """Modal's workspace billing report, one item per app. The SDK reads MODAL_TOKEN_ID / MODAL_TOKEN_SECRET."""

    name = "modal"

    def __init__(self, report: Callable | None = None) -> None:
        self._report = report

    def fetch(self, start: datetime, end: datetime) -> list[Row]:
        try:
            if self._report is None:
                import modal
                self._report = modal.Workspace.from_context().billing.report
            items = self._report(start=start, end=end, resolution="h")
        except Exception as exc:  # noqa: BLE001 - the SDK raises many types; all mean "not read"
            raise SpendError(f"Modal billing: {type(exc).__name__}: {exc}"[:300]) from None
        return [(_hour(i.interval_start), i.description or i.object_id, Decimal(i.cost)) for i in items if i.cost]

    def balance(self) -> None:
        return None  # Modal does not report one


class FireworksSpend:
    """Fireworks serverless text generation, one item per model.

    An account-wide hourly query needs an exact filter, so the models used in the window are listed first (by
    day) and each is then read by hour.
    """

    name = "fireworks"

    def __init__(self, api_key: str, *, base_url: str = "https://api.fireworks.ai",
                 transport: httpx.BaseTransport | None = None) -> None:
        self.http = httpx.Client(base_url=base_url, timeout=60, transport=transport,
                                 headers={"Authorization": f"Bearer {api_key}"})
        self._account: str | None = None

    def _call(self, method: str, path: str, **kw) -> dict:
        try:
            r = self.http.request(method, path, **kw)
            body = r.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise SpendError(f"Fireworks billing: {type(exc).__name__}") from None
        if r.status_code >= 400:
            msg = body.get("message") if isinstance(body, dict) else None
            raise SpendError(f"Fireworks billing: HTTP {r.status_code} {msg or ''}".strip()[:300])
        return body

    def _rows(self, start: datetime, end: datetime, group_by: list[str], **extra) -> list[tuple[dict, Decimal]]:
        if self._account is None:
            accounts = self._call("GET", "/v1/accounts").get("accounts") or []
            if not accounts:
                raise SpendError("Fireworks billing: the key has no account")
            self._account = accounts[0]["name"]
        body = {"startTime": _z(start), "endTime": _z(end), "scope": "ACCOUNT", "groupBy": group_by, **extra}
        out = []
        while True:
            page = self._call("POST", f"/v1/{self._account}/usageCosts:query", json=body)
            for row in page.get("rows") or []:
                m = row.get("subtotal") or {}
                if m.get("currencyCode", "USD") != "USD":
                    raise SpendError(f"Fireworks billing: unexpected currency {m['currencyCode']}")
                out.append((row["dimensions"], Decimal(m.get("units") or 0) + Decimal(m.get("nanos") or 0) / 10**9))
            if not page.get("nextPageToken"):
                return out
            body["pageToken"] = page["nextPageToken"]

    def fetch(self, start: datetime, end: datetime) -> list[Row]:
        by_model: dict[str, Decimal] = defaultdict(Decimal)
        rows: list[Row] = []
        for dims, usd in self._rows(start, end, ["DAY", "MODEL"]):
            if dims.get("model"):
                by_model[dims["model"]] += usd
            elif usd:  # usage without a public model name cannot be filtered: keep it on its day
                rows.append((_hour(dims["startTime"]), "Other models", usd))
        for model, total in by_model.items():
            if total:
                rows += [(_hour(d["startTime"]), model.rsplit("/", 1)[-1], usd)
                         for d, usd in self._rows(start, end, ["HOUR"], filter={"model": model}) if usd]
        return rows

    def balance(self) -> None:
        return None


def build_providers(s: Settings) -> list:
    out: list = []
    if s.modal_billing:
        out.append(ModalSpend())
    if s.runpod_api_key and s.runpod_mgmt_base:
        out.append(RunPodSpend(s.runpod_mgmt_base, s.runpod_api_key))
    if s.fireworks_api_key:
        out.append(FireworksSpend(s.fireworks_api_key))
    return out


# ---------------------------------------------------------------- collector


class SpendCollector:
    def __init__(self, ctx: Context, providers: list | None = None, *, backfill_pause_s: float = 20.0) -> None:
        self.ctx = ctx
        self.backfill_pause_s = backfill_pause_s
        self.providers = build_providers(ctx.settings) if providers is None else providers

    def start(self, stop: threading.Event) -> threading.Thread | None:
        if self.ctx.settings.spend_interval_s <= 0 or not self.providers:
            log.info("spending is not collected (SPEND_INTERVAL_S=0 or no provider configured)")
            return None
        t = threading.Thread(target=self._run, args=(stop,), name="spend", daemon=True)
        t.start()
        return t

    def _run(self, stop: threading.Event) -> None:
        log.info("collecting spending from %s", ", ".join(p.name for p in self.providers))
        while not stop.is_set():
            self.collect(stop)
            stop.wait(self.ctx.settings.spend_interval_s)

    def collect(self, stop: threading.Event | None = None, now: datetime | None = None) -> None:
        """One cycle. Never raises: a provider's failure is recorded and the next one runs."""
        stop = stop or threading.Event()
        healthy = []
        for p in self.providers:
            try:
                self._read_recent(p, now or utcnow())
                healthy.append(p)
            except Exception as exc:  # noqa: BLE001 - recorded, retried next cycle
                msg = str(exc) if isinstance(exc, SpendError) else type(exc).__name__
                log.warning("spending of %s not updated: %s", p.name, msg)
                try:
                    self._mark(p.name, last_error=msg)
                except Exception:
                    log.exception("could not record the spending error of %s", p.name)
        for p in healthy:
            try:
                self._backfill(p, now or utcnow(), stop)
            except Exception as exc:  # noqa: BLE001 - current numbers are fine; covered_from shows how far it got
                log.warning("older spending of %s not read, continuing next cycle: %s", p.name,
                            exc if isinstance(exc, SpendError) else type(exc).__name__)

    def _read_recent(self, p, now: datetime) -> None:
        with self.ctx.sessions() as s:
            sync = s.get(SpendSync, p.name)
            covered, last_ok = (sync.covered_from, sync.last_ok_at) if sync else (None, None)
        end = _hour(now) + HOUR  # the current hour, as far as the provider knows it
        # After an outage longer than RECENT, start where the last good read ended.
        start = min(end - RECENT, _hour(last_ok) - RECENT) if last_ok else end - RECENT
        hi = end
        while hi > start:  # newest first, in windows the providers accept
            lo = max(start, hi - CHUNK)
            self._replace(p, lo, hi)
            hi = lo
        covered = min(covered, start) if covered else start
        self._mark(p.name, last_error=None, last_ok_at=now, covered_from=covered, balance_usd=p.balance())

    def _backfill(self, p, now: datetime, stop: threading.Event) -> None:
        with self.ctx.sessions() as s:
            covered = s.get(SpendSync, p.name).covered_from
        target = _hour(now) + HOUR - timedelta(days=self.ctx.settings.spend_backfill_days)
        while covered > target and not stop.wait(self.backfill_pause_s):
            lo = max(target, covered - CHUNK)
            self._replace(p, lo, covered)
            covered = lo
            self._mark(p.name, covered_from=covered)

    def _replace(self, p, start: datetime, end: datetime) -> None:
        amounts: dict[tuple[datetime, str], Decimal] = defaultdict(Decimal)
        for hour, item, usd in p.fetch(start, end):
            if start <= hour < end:
                amounts[(hour, item[:200])] += usd
        with self.ctx.sessions.begin() as s:
            s.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": SPEND_LOCK_KEY})
            s.execute(delete(SpendHour).where(SpendHour.provider == p.name, SpendHour.hour >= start,
                                              SpendHour.hour < end))
            s.add_all(SpendHour(provider=p.name, hour=h, item=i, amount_usd=usd) for (h, i), usd in amounts.items())

    def _mark(self, provider: str, **values) -> None:
        with self.ctx.sessions.begin() as s:
            s.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": SPEND_LOCK_KEY})
            row = s.get(SpendSync, provider)
            if row is None:
                row = SpendSync(provider=provider)
                s.add(row)
            for k, v in values.items():
                setattr(row, k, v)


# ---------------------------------------------------------------- report

BUCKETS = ("hour", "day", "week", "month")


def _bucket_start(d: datetime, bucket: str) -> datetime:
    """Local start of the bucket holding the local time `d`."""
    if bucket == "hour":
        return d.replace(minute=0, second=0, microsecond=0)
    day = d.date()
    if bucket == "week":
        day -= timedelta(days=day.weekday())  # weeks start on Monday
    elif bucket == "month":
        day = day.replace(day=1)
    return datetime.combine(day, time(), d.tzinfo)


def _bucket_keys(start: datetime, end: datetime, bucket: str, tz: ZoneInfo) -> list[str]:
    """Every bucket from start to end, so days without charges show as zero."""
    keys: list[str] = []
    t = start.astimezone(UTC)
    while t < end:
        key = _key(t.astimezone(tz), bucket)
        if not keys or keys[-1] != key:
            keys.append(key)
        t += HOUR
    return keys


def _key(local: datetime, bucket: str) -> str:
    start = _bucket_start(local, bucket)
    return start.isoformat(timespec="minutes") if bucket == "hour" else start.date().isoformat()


def summarize(session: Session, first: date, last: date, tz: ZoneInfo, bucket: str) -> dict:
    """Spending of the local days first..last, both included, and the total of the same number of days before."""
    start = datetime.combine(first, time(), tz)
    end = datetime.combine(last + timedelta(days=1), time(), tz)
    prev_start = datetime.combine(first - (last - first) - timedelta(days=1), time(), tz)

    rows = session.execute(select(SpendHour.provider, SpendHour.hour, SpendHour.item, SpendHour.amount_usd)
                           .where(SpendHour.hour >= start, SpendHour.hour < end)).all()
    zero = Decimal(0)
    providers: dict[str, Decimal] = defaultdict(Decimal)
    items: dict[tuple[str, str], Decimal] = defaultdict(Decimal)
    series: dict[str, dict[str, Decimal]] = {k: defaultdict(Decimal) for k in _bucket_keys(start, end, bucket, tz)}
    for provider, hour, item, usd in rows:
        providers[provider] += usd
        items[(provider, item)] += usd
        series[_key(hour.astimezone(tz), bucket)][provider] += usd

    previous = session.scalar(select(func.coalesce(func.sum(SpendHour.amount_usd), 0))
                              .where(SpendHour.hour >= prev_start, SpendHour.hour < start))
    syncs = list(session.scalars(select(SpendSync).order_by(SpendSync.provider)))
    renders = dict(session.execute(select(Job.provider, func.count()).where(
        Job.status == JobStatus.COMPLETED.value, Job.finished_at >= start, Job.finished_at < end)
        .group_by(Job.provider)).all())
    # The comparison is only fair when every provider's history reaches the earlier period.
    comparable = bool(syncs) and all(x.covered_from and x.covered_from <= prev_start for x in syncs)
    return {
        "from": first.isoformat(), "to": last.isoformat(), "tz": tz.key, "bucket": bucket, "currency": "USD",
        "total": float(sum(providers.values(), zero)),
        "previous_total": float(previous) if comparable else None,
        "by_provider": {k: float(v) for k, v in providers.items()},
        "renders": renders,
        "items": [{"provider": p, "item": i, "amount": float(v)}
                  for (p, i), v in sorted(items.items(), key=lambda kv: -kv[1])],
        "series": [{"start": k, "amounts": {p: float(v) for p, v in a.items()}, "total": float(sum(a.values(), zero))}
                   for k, a in series.items()],
        "sources": [{"provider": x.provider, "updated_at": x.last_ok_at.isoformat() if x.last_ok_at else None,
                     "covered_from": x.covered_from.isoformat() if x.covered_from else None, "error": x.last_error,
                     "balance": float(x.balance_usd) if x.balance_usd is not None else None} for x in syncs],
    }

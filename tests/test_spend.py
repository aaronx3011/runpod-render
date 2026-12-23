"""Spending: provider readers, the collector (windows, backfill, failures) and /admin/v1/spend."""

import json
import threading
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from itertools import pairwise
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from runpod_render.control.api import create_app
from runpod_render.control.db import SpendHour, SpendSync
from runpod_render.control.settings import Settings
from runpod_render.control.spend import (
    FireworksSpend,
    ModalSpend,
    RunPodSpend,
    SpendCollector,
    SpendError,
    build_providers,
    summarize,
)

ADMIN = {"Authorization": "Bearer admin-test-key"}
NOW = datetime(2026, 12, 23, 3, 20, tzinfo=UTC)
CARACAS = ZoneInfo("America/Caracas")  # UTC-4


def at(text):
    return datetime.fromisoformat(text).replace(tzinfo=UTC)


class FakeProvider:
    """Charges from a dict; records the windows it was asked for."""

    def __init__(self, name, rows, balance=None):
        self.name, self.rows, self._balance, self.windows, self.error = name, rows, balance, [], None

    def fetch(self, start, end):
        self.windows.append((start, end))
        if self.error:
            raise self.error
        return [(h, i, Decimal(a)) for h, i, a in self.rows if start <= h < end]

    def balance(self):
        return self._balance


def stored(ctx, provider=None):
    with ctx.sessions() as s:
        q = select(SpendHour).order_by(SpendHour.hour, SpendHour.item)
        return [(r.hour.astimezone(UTC), r.item, r.amount_usd) for r in s.scalars(q)
                if provider in (None, r.provider)]


# ---------------------------------------------------------------- readers


def test_runpod_reads_hourly_products_and_balance():
    seen = []

    def handler(req):
        seen.append((str(req.url), req.headers["authorization"], json.loads(req.content)["query"]))
        if "clientBalance" in seen[-1][2]:
            return httpx.Response(200, json={"data": {"myself": {"clientBalance": 53.41}}})
        return httpx.Response(200, json={"data": {"myself": {"billing": {"summary": [
            {"time": "2026-12-23T00:00:00.000Z", "serverlessAmount": 1.42, "storageAmount": 0.0023, "gpuCloudAmount": 0,
             "cpuCloudAmount": 0, "runpodEndpointAmount": None}]}}}})

    p = RunPodSpend("https://api.runpod.io/", "secret", transport=httpx.MockTransport(handler))
    rows = p.fetch(at("2026-12-20T00:00"), at("2026-12-23T04:00"))
    assert rows == [(at("2026-12-23T00:00"), "Serverless GPUs", Decimal("1.42")),
                    (at("2026-12-23T00:00"), "Storage", Decimal("0.0023"))]
    assert p.balance() == Decimal("53.41")
    url, auth, query = seen[0]
    assert url == "https://api.runpod.io/graphql" and auth == "Bearer secret"
    assert 'granularity: HOURLY, startDate: "2026-12-20T00:00:00Z", endDate: "2026-12-23T04:00:00Z"' in query


@pytest.mark.parametrize("response", [
    httpx.Response(200, json={"errors": [{"message": "Granularity must be DAILY"}]}),
    httpx.Response(401, json={"data": {"myself": None}}), httpx.Response(502, text="<html>")])
def test_runpod_errors_are_reported_without_the_key(response):
    p = RunPodSpend("https://x", "secret", transport=httpx.MockTransport(lambda r: response))
    with pytest.raises(SpendError) as e:
        p.fetch(NOW, NOW)
    assert "RunPod billing" in str(e.value) and "secret" not in str(e.value)


def test_modal_reads_one_item_per_app():
    calls = []

    def report(**kw):
        calls.append(kw)
        return [SimpleNamespace(object_id="ap-1", description="render-modal", interval_start=at("2026-12-23T01:00"),
                                cost=Decimal("1.74670758")),
                SimpleNamespace(object_id="ap-2", description="", interval_start=at("2026-12-23T01:00"), cost=Decimal("0.5")),
                SimpleNamespace(object_id="ap-3", description="idle", interval_start=at("2026-12-23T01:00"), cost=Decimal(0))]

    rows = ModalSpend(report).fetch(at("2026-12-20T00:00"), at("2026-12-23T04:00"))
    assert rows == [(at("2026-12-23T01:00"), "render-modal", Decimal("1.74670758")),
                    (at("2026-12-23T01:00"), "ap-2", Decimal("0.5"))]
    assert calls[0]["resolution"] == "h"

    def broken(**kw):
        raise RuntimeError("no network")
    with pytest.raises(SpendError, match="Modal billing: RuntimeError"):
        ModalSpend(broken).fetch(NOW, NOW)


def fireworks_row(start, nanos, model=None, units="0", currency="USD"):
    return {"dimensions": {"startTime": start, "model": model or ""},
            "subtotal": {"currencyCode": currency, "units": units, "nanos": nanos}}


def test_fireworks_lists_models_then_reads_each_by_hour():
    model = "accounts/fireworks/models/deepseek-v4p1-flash-1017"
    bodies = []

    def handler(req):
        if req.method == "GET":
            return httpx.Response(200, json={"accounts": [{"name": "accounts/me"}]})
        assert req.url.path == "/v1/accounts/me/usageCosts:query"
        body = json.loads(req.content)
        bodies.append(body)
        if body["groupBy"] == ["DAY", "MODEL"]:
            return httpx.Response(200, json={"rows": [fireworks_row("2026-12-23T00:00:00Z", 65_000_000, model),
                                                      fireworks_row("2026-12-23T00:00:00Z", 1_000_000),
                                                      fireworks_row("2026-12-23T00:00:00Z", 0, "accounts/f/models/free")]})
        if "pageToken" not in body:
            return httpx.Response(200, json={"rows": [fireworks_row("2026-12-23T00:00:00Z", 47_176_140)], "nextPageToken": "n"})
        return httpx.Response(200, json={"rows": [fireworks_row("2026-12-23T01:00:00Z", 500_000_000, units="2")]})

    rows = FireworksSpend("k", transport=httpx.MockTransport(handler)).fetch(at("2026-12-20T00:00"), at("2026-12-23T04:00"))
    assert rows == [(at("2026-12-23T00:00"), "Other models", Decimal("0.001")),
                    (at("2026-12-23T00:00"), "deepseek-v4p1-flash-1017", Decimal("0.04717614")),
                    (at("2026-12-23T01:00"), "deepseek-v4p1-flash-1017", Decimal("2.5"))]
    assert [b["groupBy"] for b in bodies] == [["DAY", "MODEL"], ["HOUR"], ["HOUR"]]  # nothing asked for the free model
    assert bodies[1]["filter"] == {"model": model} and bodies[1]["scope"] == "ACCOUNT"


def test_fireworks_errors():
    def handler(req):
        return httpx.Response(429, json={"message": "usage cost query is too large"})
    with pytest.raises(SpendError, match="HTTP 429 usage cost query is too large"):
        FireworksSpend("k", transport=httpx.MockTransport(handler)).fetch(NOW, NOW)

    def euros(req):
        if req.method == "GET":
            return httpx.Response(200, json={"accounts": [{"name": "accounts/me"}]})
        return httpx.Response(200, json={"rows": [fireworks_row("2026-12-23T00:00:00Z", 1, "m", currency="EUR")]})
    with pytest.raises(SpendError, match="EUR"):
        FireworksSpend("k", transport=httpx.MockTransport(euros)).fetch(NOW, NOW)


def test_only_configured_providers_are_read(monkeypatch):
    base = {"database_url": "x", "attempt_token_secret": "x", "public_base_url": "x", "s3_bucket": "x"}
    assert build_providers(Settings(**base)) == []
    s = Settings(**base, runpod_api_key="k", modal_billing=True, fireworks_api_key="k")
    assert [p.name for p in build_providers(s)] == ["modal", "runpod", "fireworks"]
    for k, v in {"DATABASE_URL": "x", "ATTEMPT_TOKEN_SECRET": "x", "MODAL_TOKEN_ID": "a", "MODAL_TOKEN_SECRET": "b",
                 "FIREWORKS_API_KEY": "f", "SPEND_INTERVAL_S": "0"}.items():
        monkeypatch.setenv(k, v)
    env = Settings.from_env()
    assert env.modal_billing and env.fireworks_api_key == "f" and env.spend_interval_s == 0


# ---------------------------------------------------------------- collector


def test_collect_backfills_once_then_only_rereads_recent_days(make_ctx):
    ctx = make_ctx(spend_backfill_days=30)
    p = FakeProvider("modal", [(at("2026-12-23T00:00"), "app", "4.6"), (at("2026-12-01T10:00"), "app", "1.5"),
                               (at("2026-10-01T10:00"), "app", "99")], balance=Decimal("12.5"))
    c = SpendCollector(ctx, [p], backfill_pause_s=0)
    c.collect(now=NOW)
    assert stored(ctx) == [(at("2026-12-01T10:00"), "app", Decimal("1.5")), (at("2026-12-23T00:00"), "app", Decimal("4.6"))]
    assert all(b - a <= timedelta(days=7) for a, b in p.windows)
    ordered = sorted(p.windows)
    assert ordered[0][0] == at("2026-12-23T04:00") - timedelta(days=30) and ordered[-1][1] == at("2026-12-23T04:00")
    assert all(a[1] == b[0] for a, b in pairwise(ordered))  # no gap, no overlap

    # Second cycle: the current hour went up, and history is not read again.
    p.windows, p.rows[0] = [], (at("2026-12-23T00:00"), "app", "5.1")
    c.collect(now=NOW + timedelta(minutes=10))
    assert p.windows == [(at("2026-12-20T03:00"), at("2026-12-23T04:00"))]
    assert stored(ctx)[-1][2] == Decimal("5.1") and len(stored(ctx)) == 2
    with ctx.sessions() as s:
        sync = s.get(SpendSync, "modal")
        assert sync.balance_usd == Decimal("12.5") and sync.last_error is None


def test_a_failing_provider_keeps_its_rows_and_does_not_stop_the_others(make_ctx):
    ctx = make_ctx(spend_backfill_days=3)
    bad = FakeProvider("runpod", [(at("2026-12-22T10:00"), "Storage", "2")])
    good = FakeProvider("modal", [(at("2026-12-22T10:00"), "app", "3")])
    c = SpendCollector(ctx, [bad, good], backfill_pause_s=0)
    c.collect(now=NOW)
    bad.error, good.rows = SpendError("RunPod billing: HTTP 500"), [(at("2026-12-22T10:00"), "app", "4")]
    c.collect(now=NOW + timedelta(hours=1))
    assert stored(ctx, "runpod") == [(at("2026-12-22T10:00"), "Storage", Decimal(2))]
    assert stored(ctx, "modal") == [(at("2026-12-22T10:00"), "app", Decimal(4))]
    with ctx.sessions() as s:
        assert s.get(SpendSync, "runpod").last_error == "RunPod billing: HTTP 500"
        assert s.get(SpendSync, "runpod").last_ok_at == NOW

    # An unexpected exception may hold anything (a URL, a key): only its type is kept.
    bad.error = ValueError("key=secret")
    c.collect(now=NOW + timedelta(hours=2))
    with ctx.sessions() as s:
        assert s.get(SpendSync, "runpod").last_error == "ValueError"

    # Back after 20 days: everything since the last good read is read again.
    bad.error, bad.windows = None, []
    c.collect(now=NOW + timedelta(days=20))
    assert min(a for a, _ in bad.windows) == at("2026-12-20T03:00")
    with ctx.sessions() as s:
        assert s.get(SpendSync, "runpod").last_error is None


def test_an_interrupted_backfill_continues(make_ctx):
    ctx = make_ctx(spend_backfill_days=30)
    p = FakeProvider("modal", [])
    stop = threading.Event()
    stop.set()
    SpendCollector(ctx, [p], backfill_pause_s=0).collect(stop, now=NOW)
    assert len(p.windows) == 1  # the recent days are always read
    SpendCollector(ctx, [p], backfill_pause_s=0).collect(now=NOW)
    assert min(a for a, _ in p.windows) == at("2026-12-23T04:00") - timedelta(days=30)


def test_a_rate_limited_backfill_keeps_current_numbers_and_resumes(make_ctx):
    ctx = make_ctx(spend_backfill_days=30)

    class Limited(FakeProvider):
        def fetch(self, start, end):
            if len(self.windows) == 2:
                self.windows.append(None)
                raise SpendError("Modal billing: Rate limit exceeded")
            return super().fetch(start, end)

    limited, other = Limited("modal", []), FakeProvider("runpod", [])
    c = SpendCollector(ctx, [limited, other], backfill_pause_s=0)
    c.collect(now=NOW)
    with ctx.sessions() as s:
        assert s.get(SpendSync, "modal").last_error is None and s.get(SpendSync, "modal").last_ok_at == NOW
        assert s.get(SpendSync, "modal").covered_from == at("2026-12-13T04:00")
        assert s.get(SpendSync, "runpod").covered_from == at("2026-11-23T04:00")
    c.collect(now=NOW)
    with ctx.sessions() as s:
        assert s.get(SpendSync, "modal").covered_from == at("2026-11-23T04:00")


def test_the_thread_is_off_without_providers_or_interval(make_ctx):
    stop = threading.Event()
    assert SpendCollector(make_ctx(), []).start(stop) is None
    assert SpendCollector(make_ctx(spend_interval_s=0), [FakeProvider("modal", [])]).start(stop) is None
    p = FakeProvider("modal", [])
    t = SpendCollector(make_ctx(spend_interval_s=60, spend_backfill_days=1), [p]).start(stop)
    stop.set()
    t.join(5)
    assert not t.is_alive()


# ---------------------------------------------------------------- report


@pytest.fixture
def spent(make_ctx):
    """Charges around a Caracas midnight (04:00 UTC)."""
    ctx = make_ctx(admin_api_key="admin-test-key")
    rows = [("modal", "2026-12-22T03:00", "app", "10"),  # still 21 Dec in Caracas
            ("modal", "2026-12-22T04:00", "app", "1"), ("modal", "2026-12-23T00:00", "app", "4.60308935"),
            ("runpod", "2026-12-23T03:00", "Storage", "0.25"),  # 23:00 on 22 Dec
            ("runpod", "2026-12-23T04:00", "Storage", "7")]  # 23 Dec
    with ctx.sessions.begin() as s:
        s.add_all(SpendHour(provider=p, hour=at(h), item=i, amount_usd=Decimal(a)) for p, h, i, a in rows)
        s.add(SpendSync(provider="modal", covered_from=at("2026-06-01T00:00"), last_ok_at=NOW))
    return ctx


def test_days_follow_the_readers_time_zone(spent):
    with spent.sessions() as s:
        d = summarize(s, date(2026, 12, 20), date(2026, 12, 22), CARACAS, "day")
        utc = summarize(s, date(2026, 12, 22), date(2026, 12, 22), ZoneInfo("UTC"), "day")
    assert [(x["start"], x["total"]) for x in d["series"]] == [
        ("2026-12-20", 0), ("2026-12-21", 10), ("2026-12-22", pytest.approx(5.85308935))]
    assert d["total"] == pytest.approx(15.85308935) and d["by_provider"]["runpod"] == 0.25
    assert d["items"][0] == {"provider": "modal", "item": "app", "amount": pytest.approx(15.60308935)}
    assert utc["total"] == 11


def test_buckets_and_the_period_before(spent):
    with spent.sessions() as s:
        hours = summarize(s, date(2026, 12, 22), date(2026, 12, 22), CARACAS, "hour")
        weeks = summarize(s, date(2026, 12, 20), date(2026, 12, 23), CARACAS, "week")
        months = summarize(s, date(2026, 11, 30), date(2026, 12, 23), CARACAS, "month")
        assert len(hours["series"]) == 24 and hours["series"][20] == {
            "start": "2026-12-22T20:00-04:00", "amounts": {"modal": 4.60308935}, "total": 4.60308935}
        assert hours["previous_total"] == 10
        assert [x["start"] for x in weeks["series"]] == ["2026-12-14", "2026-12-21"]
        assert [(x["start"], x["total"] > 0) for x in months["series"]] == [("2026-11-01", False), ("2026-12-01", True)]
        s.get(SpendSync, "modal").covered_from = at("2026-12-22T00:00")
        assert summarize(s, date(2026, 12, 22), date(2026, 12, 22), CARACAS, "day")["previous_total"] is None


def test_a_day_with_a_clock_change_has_every_hour(spent):
    with spent.sessions() as s:
        d = summarize(s, date(2026, 11, 1), date(2026, 11, 1), ZoneInfo("America/New_York"), "hour")
    assert len(d["series"]) == 25 and len({x["start"] for x in d["series"]}) == 25


def test_spend_api(spent):
    client = TestClient(create_app(spent))
    url = "/admin/v1/spend?from=2026-12-22&to=2026-12-22&tz=America/Caracas"
    assert client.get(url).status_code == 401
    d = client.get(url, headers=ADMIN).json()
    assert d["total"] == pytest.approx(5.85308935) and d["bucket"] == "day" and d["sources"][0]["provider"] == "modal"
    assert len(client.get("/admin/v1/spend", headers=ADMIN).json()["series"]) == 30
    for bad in ("tz=Mars/Base", "tz=../../etc/passwd", "from=2026-12-23&to=2026-12-22", "from=2024-01-01&to=2026-12-22",
                "from=2026-12-01&to=2026-12-22&bucket=hour", "bucket=year", "from=nope", "to=9999-12-31", "to=0001-01-01"):
        assert client.get("/admin/v1/spend?" + bad, headers=ADMIN).status_code == 422, bad
    page = client.get("/dashboard").text
    assert 'id="tabSpend"' in page and "/admin/v1/spend?" in page

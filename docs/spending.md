# Spending page

`/dashboard#spending` shows what the GPU and model providers charged: a total, a chart and a table by hour, day,
week or month, for a preset or any time frame up to a year. Days are in the browser's time zone.

| Provider | Source | Detail | Needs |
|---|---|---|---|
| Modal | workspace billing report, hourly | per app | `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` |
| RunPod | account billing (GraphQL), hourly | per product (serverless, storage, pods), and the balance left | `RUNPOD_API_KEY` |
| Fireworks | `usageCosts:query`, hourly | per serverless text model | `FIREWORKS_API_KEY` |

A provider without its key is left out. These are account totals, so they include work that did not go through
this control plane. They are the providers' own numbers, before credits, taxes and invoice discounts. Fireworks
training and dedicated deployments are not included. RunPod does not say which endpoint a charge belongs to.

The scheduler process reads them in a thread (`spend.py`) every `SPEND_INTERVAL_S` (600 s; 0 turns it off). Each
cycle re-reads the last 3 days, because recent hours are corrected later, and the first one reads back
`SPEND_BACKFILL_DAYS` (180), one week every 20 s because Modal limits how often its report can be read. If a provider cannot be read, its earlier numbers stay and the page shows the error.

API: `GET /admin/v1/spend?from=2026-12-01&to=2026-12-22&tz=America/Caracas&bucket=day` with the admin key.
Tables: `spend_hourly`, `spend_sync` (migration 0004).

# Dellivery TMS Python Client

Resilient Python client for the Dellivery TMS sandbox API, built with rate limiting, retries, SQLite pre-send idempotency, and zero raw API key persistence.

## Features

- **Per-request Bearer auth & secret safety**: Pass `api_key` at client init or per request; raw keys are redacted from logs/exceptions and never stored in SQLite (only SHA-256 key hashes are persisted).
- **Rate limiting & `429` handling**: Enforces max 30 requests/minute per API key and obeys `Retry-After` headers.
- **Retries with backoff**: Retries `5xx`, `408`, timeouts, and dropped connections with exponential backoff + jitter.
- **Pre-send SQLite idempotency**: Generates and persists `Idempotency-Key` in SQLite before any write request, reuses it across retries, duplicate calls, and restarts, and marks exhausted writes `UNKNOWN` for safe resumption via `resume_write()`.
- **NDR pagination & domain validation**: Paginates `GET /v1/ndr` until `next_page` is `None` and validates IST re-attempt dates, slots, and pincodes.

## Requirements

- Python `>= 3.11`
- `httpx >= 0.28`

Install in editable mode if desired:

```bash
pip install -e .
```

## Quick Usage

```python
from dellivery_tms import TMSClient

client = TMSClient(
    base_url="https://example-tms.invalid",
    db_path="tms_idempotency.db",
)

# Read paginated NDR events (passing API key per request)
page = client.list_ndr(status="open", page=1, per_page=50, api_key="<your-api-key>")

# Schedule an idempotent re-attempt (IST date: today to +3 days, not Sunday)
result = client.reattempt(
    awb="AWB1001",
    date="2026-12-24",
    slot="morning",
    note="Customer requested morning slot",
    attempt_no=1,
    api_key="<your-api-key>",
)
```

## Running the Offline Test Suite

All tests run offline against a local `ThreadingHTTPServer` fake TMS (`tests/fake_tms.py`) and never hit the real sandbox:

```bash
python -m unittest discover -s tests -v
```

## Documentation

See [`CLIENT_GUIDE.md`](CLIENT_GUIDE.md) for a plain-English explanation of each module and how the reliability mechanisms work.

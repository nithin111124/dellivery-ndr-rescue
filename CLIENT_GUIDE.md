# Dellivery TMS Python Client — Plain-English Guide

This guide explains what each file in `dellivery_tms/` does and how the client keeps courier deliveries safe when the Dellivery TMS API is slow, flaky, or drops responses.

---

## 1. What Each File Does

| File | Plain-English Role |
|---|---|
| `dellivery_tms/__init__.py` | Exports the main `TMSClient`, result/status classes, and error types so callers can import directly from `dellivery_tms`. |
| `dellivery_tms/exceptions.py` | Defines clear error types so your app knows whether a call failed because of a bad input (`TMSValidationError`), a missing key (`TMSConfigError`), an auth problem (`TMSAuthError`), rate limits (`TMSRateLimitError`), or an uncertain write (`TMSUnknownOutcomeError`). |
| `dellivery_tms/security.py` | Turns API keys into one-way SHA-256 hashes (`hash_api_key`) for storage and rate limiting, and attaches a log filter (`RedactingFilter`) that strips `Bearer ...` tokens and known API keys from logs and error messages. |
| `dellivery_tms/models.py` | Holds clean data structures (`WriteStatus`, `WriteRecord`, `WriteResult`, `NDRPage`) and checks business rules before calling the server (6-digit pincode, valid delivery slot, and IST re-attempt date rules). |
| `dellivery_tms/rate_limiter.py` | Makes sure each API key stays within **30 requests per 60 seconds** using a thread-safe sliding window, and parses `Retry-After` headers (seconds or HTTP-date) when the server returns `429`. |
| `dellivery_tms/storage.py` | Manages a local SQLite database (in WAL mode) that saves every write's `Idempotency-Key` **before** any HTTP request leaves your machine, and tracks whether each write is `PENDING`, `CONFIRMED`, `UNKNOWN`, or `FAILED_DEFINITE`. |
| `dellivery_tms/client.py` | Ties everything together in `TMSClient`: handles per-request API keys, rate limiting, retries with backoff, NDR pagination, all 11 Dellivery TMS endpoints, lost-response safety, and resuming `UNKNOWN` writes. |

---

## 2. How the Reliability Mechanisms Work

### A. Per-Request API Key & Zero Key Exposure (`security.py`)
- You can set a default `api_key` on `TMSClient(...)` or pass `api_key=...` on each method call. Every authenticated request sends `Authorization: Bearer <key>`.
- If no key is provided, the client raises `TMSConfigError` (a `ValueError`) immediately before making any network call.
- **Never storing or logging raw keys**:
  - Whenever SQLite or the rate limiter needs to tell tenants/keys apart, it hashes the key with SHA-256 (`sha256:<hex>`). You cannot reverse that hash back to the API key.
  - A `RedactingFilter` is attached to `dellivery_tms`, `httpx`, `httpcore`, and root loggers so `Bearer <token>` and any registered key are replaced with `[REDACTED]` even when `DEBUG` logging is turned on.
  - `create_sandbox_tenant()` returns the new key to your caller in memory, registers it for redaction, and never writes it to SQLite.

### B. Rate Limiting & `429 Retry-After` (`rate_limiter.py`)
- Dellivery allows **30 requests per minute per API key**.
- `RateLimiter` keeps a separate timestamp queue per `sha256` key hash, guarded by a thread lock. Key A hitting 30 requests does not block Key B.
- If 30 requests already happened inside the last 60 seconds, request #31 waits until the oldest timestamp slides past the 60-second mark.
- If the server still responds with `429 Too Many Requests` and a `Retry-After` header (either a number like `4.5` or an HTTP timestamp), the limiter records a cooldown on that key hash so both the retry and any other thread using that key wait until the cooldown passes.

### C. Retrying `5xx` Errors and Timeouts (`client.py`)
- When the server returns `500`/`502`/`503`/`504`/`408`, or when the network times out or drops the TCP connection, the client retries up to `max_retries` times with exponential backoff (`backoff_base * 2^attempt` plus a small random jitter).
- Deterministic `4xx` errors like `400`, `401`, `403`, `404`, and `422` are **not** retried because repeating the same bad input will not fix it. On writes, those are marked `FAILED_DEFINITE` in SQLite.

### D. NDR Pagination (`client.py`)
- `list_ndr(status=..., page=1, per_page=50, awb=...)` fetches a single page (`NDRPage`).
- `iter_ndr(...)` and `list_all_ndr(...)` keep requesting `next_page` until `next_page` is `None`. A cycle guard stops immediately if a buggy server ever points `next_page` back to a page already visited.

### E. Pre-Send SQLite Idempotency & No Double-Booking (`storage.py`, `client.py`)
Couriers get penalized if the same shipment re-attempt is booked twice. Here is how the client prevents double-booking:
1. **Fingerprint the action**: Before sending any write (`reattempt`, `update_address`, `switch_payment_mode`, `mark_rto`, `opt_out`, `register_webhook`, `create_sandbox_ndr`), the client builds a SHA-256 `action_fingerprint` from 5 things:
   `(tenant_key, awb, attempt_no, action_type, canonical_json_body)`
   Using canonical JSON (`sort_keys=True`) means dictionary key order differences never accidentally create a second write.
2. **Save before sending**: Inside a `BEGIN IMMEDIATE` SQLite transaction, the client creates a unique UUID `idempotency_key`, saves the row with `status = 'PENDING'`, and **commits to disk before sending any HTTP request**.
3. **Reuse everywhere**:
   - Every retry sends the exact same `Idempotency-Key` header.
   - If your app crashes or restarts (`new TMSClient` pointing at the same `.db` file) and asks for the same action again, SQLite finds the saved row and reuses the exact same `idempotency_key`.
   - If the action was already `CONFIRMED`, calling it a second time returns the saved `WriteResult` (`replayed_from_cache=True`) with that same `idempotency_key` without mutating the server again.
   - Changing any of the 5 inputs (e.g., `attempt_no=2`, a different `slot`, another `awb`, or another tenant) creates a new fingerprint and a new `Idempotency-Key`.

### F. Lost Write Responses & `UNKNOWN` Recovery (`storage.py`, `client.py`)
Suppose the TMS server receives `POST /v1/shipments/AWB100/reattempt`, schedules the re-attempt, and then the connection drops or times out before the HTTP `200` response reaches your client:
1. The client **never** reports success on a lost response or timeout. Only a real `2xx` HTTP response marks the SQLite row `CONFIRMED`.
2. Within the same call, the client retries using the **exact same `Idempotency-Key`**. On the TMS server, that key matches the already-completed reschedule, so the server returns the original confirmation without booking a second re-attempt.
3. If all retries fail (for instance, the network is completely down), the client marks the SQLite row `UNKNOWN`—not `CONFIRMED` and not `FAILED_DEFINITE`—and raises `TMSUnknownOutcomeError(idempotency_key=..., action_fingerprint=...)`.
4. Later (even after an app restart), you can call `client.list_unknown_writes()` and `client.resume_write(idempotency_key)` (or re-run the exact same write call). The client sends the original `Idempotency-Key` and body so the server either completes the write or safely replays the original confirmation.

### G. Business Validation Rules (`models.py`, `client.py`)
- **Re-attempt dates (IST)**: Converted to `IST` (`UTC+05:30`), the date must be between today and 3 days ahead, and cannot fall on a Sunday.
- **Slots**: Must be `"morning"`, `"afternoon"`, or `"evening"`.
- **Pincode pre-check**: `update_address(..., check_serviceability=True)` checks `GET /v1/pincodes/{pincode}` first so unserviceable pincodes are caught cleanly before sending an address write.

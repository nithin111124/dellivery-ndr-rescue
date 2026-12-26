# Architecture & Data Model

## 1. System Diagram

```mermaid
flowchart LR
  Customer["Customer Browser (/c/{chat_token})"] -->|"GET/POST messages"| App["FastAPI App (ndr_agent/app.py)"]
  Ops["Ops User (/ops)"] -->|"Cookie auth + 3s live poll"| App
  Eval["Eval Harness (/api/eval/*)"] -->|"In-memory TMS key"| App
  Telnyx["Telnyx Webhook (/telnyx/webhook)"] -->|"Ed25519 signed events"| App

  App --> Engine["ConversationEngine (ndr_agent/engine.py)"]
  Outreach["OutreachWorker (ndr_agent/outreach.py)"] -->|"2h reminder + 2h ops handoff"| Engine
  Outreach -->|"Optional 1-way reminder"| Voice["TelnyxVoiceClient (ndr_agent/voice.py)"]

  Engine -->|"PII-masked text only"| LLM["GeminiExtractor + Fallback Model (ndr_agent/llm.py)"]
  Engine -->|"Pre-send Idempotency + 30 rpm"| TMS["TMSClient (dellivery_tms/client.py)"]
  TMS -->|"HTTPS Bearer + Idempotency-Key"| DelliveryAPI["Dellivery TMS API"]

  Engine --> Store["SQLite / Postgres Store (ndr_agent/storage.py)"]
  Outreach --> Store
  TMS --> IdemStore["Idempotency Store (dellivery_tms/storage.py)"]
```

---

## 2. Data Model

Defined in [ndr_agent/storage.py](ndr_agent/storage.py) (SQLite locally, Postgres when `DATABASE_URL` is set) and [dellivery_tms/storage.py](dellivery_tms/storage.py):

### `conversations`
- `conversation_id` (`TEXT PRIMARY KEY`)
- `awb` (`TEXT NOT NULL`), `attempt_no` (`INTEGER NOT NULL`), `phone_hash` (`TEXT NOT NULL`)
- `state` (`TEXT NOT NULL`: `AWAITING_SLOT`, `AWAITING_ADDRESS`, `AWAITING_CITY`, `AWAITING_REFUSAL_CHOICE`, `AWAITING_COD_CHOICE`, `AWAITING_CONFIRMATION`, `CONFIRMED`, `OPTED_OUT`, `NEEDS_OPS`, `CLOSED_POLITELY`)
- `language` (`TEXT`, default `'en'`), `reason_code` (`TEXT`, default `'CUSTOMER_NOT_REACHABLE'`), `brand` (`TEXT`, default `''`)
- `pending_action`, `proposed_date`, `proposed_slot`, `proposed_line1`, `proposed_landmark`, `proposed_city`, `proposed_pincode`, `proposed_rto_reason`
- `ndr_city`, `ndr_pincode`, `ndr_attempted_at`
- `idempotency_key`, `action_fingerprint`
- `needs_ops` (bool/int), `human_takeover` (bool/int), `last_customer_reply_at`, `chat_token`, `started_by` (`'eval'` or `'outreach'`)
- `created_at`, `updated_at`

### `conversation_messages`
- `id` (`PRIMARY KEY`), `conversation_id` (`TEXT NOT NULL`), `role` (`'assistant' | 'customer' | 'ops'`), `content` (`TEXT NOT NULL`), `created_at`

### `shipment_events`
- `id` (`PRIMARY KEY`), `awb` (`TEXT NOT NULL`), `conversation_id` (`TEXT`), `event_type` (`TEXT NOT NULL`), `details_json` (`TEXT NOT NULL`), `created_at`

### `opted_out_phones`
- `phone_hash` (`TEXT PRIMARY KEY`), `awb` (`TEXT NOT NULL`), `reason` (`TEXT NOT NULL`), `created_at`

### `outreach_jobs`
- `PRIMARY KEY (awb, attempt_no)`
- `conversation_id`, `phone_hash`, `status`, `initial_sent_at`, `reminder_sent_at`, `ops_flagged_at`, `voice_called_at`

### `outreach_cursor`
- `id` (`INTEGER PRIMARY KEY`), `next_page`, `last_total_pages`, `full_pass_done`, `updated_at`

### `telnyx_webhook_events`
- `dedup_key` (`TEXT PRIMARY KEY`), `event_type`, `call_control_id`, `created_at`

### `idempotent_writes` (`dellivery_tms/storage.py`)
- `action_fingerprint` (`TEXT PRIMARY KEY` — SHA-256 of tenant key hash, AWB, `attempt_no`, `action_type`, canonical body)
- `idempotency_key` (`TEXT NOT NULL UNIQUE`), `tenant_key` (hashed key), `awb`, `attempt_no`, `action_type`, `endpoint`, `request_body_json`
- `status` (`'PENDING' | 'CONFIRMED' | 'UNKNOWN' | 'FAILED_DEFINITE'`), `attempts_count`, `http_status`, `response_json`, `last_error`, `created_at`, `updated_at`

---

## 3. Key Trade-offs

1. **Web chat (`/c/{chat_token}`) instead of live WhatsApp:** Avoids WhatsApp Business API onboarding/template approval delays during a pilot while keeping the exact same `ConversationEngine`, 4-language UX, and ops takeover flow. Switching later only requires an adapter calling `engine.start_conversation` / `engine.handle_message`.
2. **Rules decide; LLM only interprets:** Gemini returns structured JSON (`intent`, relative `day_offset`/`weekday`, `slot`). Python enforces IST date bounds (today to +3 days, no Sundays), pincode `valid` + `serviceable` + city-prefix checks, `STOP`/abuse guards, and explicit confirmation before any TMS write. Deterministic fallbacks also handle clear replies when Gemini is down.
3. **Fixed per-language templates instead of free-form LLM text:** Prevents hallucinations, unapproved refund/discount promises, and inconsistent tone across `en`, `hinglish`, `hi`, and `ta`. Trade-off: replies are less conversational, though brand-level `formal`/`friendly` tone variants are supported.
4. **Postgres in production, SQLite locally:** Using `DATABASE_URL` for Render Postgres preserves conversations, timelines, outreach cursors, and idempotency keys across deploys/restarts, while SQLite lets developers and offline tests run with zero external services.
5. **Rule-based PII detection before LLM calls:** `PIIMasker` and `looks_like_address` run deterministically in Python so phone numbers, names, and structured addresses never reach Gemini or logs. Trade-off: unusual unformatted addresses without street/landmark/pincode cues can miss the pre-LLM guard.
6. **No delivery status in the TMS sandbox:** Sandbox `GET /v1/shipments/{awb}` stops at `REATTEMPT_SCHEDULED` and never simulates `"delivered"`. Rather than fabricating rescue rates, the dashboard labels `Rescued` and `Cost per rescue` as `N/A` (`Not available from sandbox`) and clearly tags `Scheduled %` as a `proxy` and `AI cost` as an `Estimate`.

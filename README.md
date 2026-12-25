# Dellivery NDR Rescue Agent

Automated, multilingual chat agent and ops dashboard that rescues failed Cash-on-Delivery (NDR) shipments before they return to origin (RTO).

**Live URL:** https://dellivery-ndr-rescue-7qv7.onrender.com/ops

---

## 1. The Problem

About **18%** of COD shipments fail on the first delivery attempt (NDR). Manual calling by the ops desk reaches only **~35%** of customers, often after the shipment is already marked for return (costing **INR 150–200** per RTO in two-way freight).

This service contacts customers automatically, handles all 5 NDR reason codes (`CUSTOMER_NOT_REACHABLE`, `ADDRESS_ISSUE`, `FUTURE_DELIVERY_REQUESTED`, `CUSTOMER_REFUSED`, `COD_NOT_READY`) in **English, Hindi, Hinglish, and Tamil**, confirms changes before writing to the TMS, and gives the ops team a password-protected dashboard for escalations and manual takeover.

---

## 2. Architecture

```text
  +----------------------+        30 req/min + Idempotency        +--------------------+
  |  OutreachWorker      | -------------------------------------> | Dellivery TMS API  |
  |  (AUTO_OUTREACH)     | <----- GET /v1/ndr (saved cursor) ---- | (Sandbox / Prod)   |
  +----------------------+                                        +--------------------+
             |                                                              ^
             v                                                              |
  +----------------------+     /c/{token} & /api/eval/*           +--------------------+
  |  SQLite / Postgres   | <------------------------------------> | ConversationEngine |
  |  (conversations,     |                                        | - STOP & abuse     |
  |   messages, events,  |     /ops & /api/ops/*                  | - PII masking      |
  |   idempotency_keys)  | <------------------------------------> | - IST date/pincode |
  +----------------------+     (OPS_PASSWORD + HttpOnly cookie)   | - Fixed templates  |
                                                                  +--------------------+
                                                                            |
                                                                            v (masked text)
                                                                  +--------------------+
                                                                  | GeminiExtractor    |
                                                                  | + LLM_FALLBACK_    |
                                                                  |   MODEL on 429/5xx |
                                                                  +--------------------+
```

---

## 3. Running & Testing

### Install dependencies
```bash
pip install -r requirements.txt
```

### Run the web server locally
```bash
uvicorn ndr_agent.app:create_default_app --factory --host 0.0.0.0 --port 8000
```
- Health check: `GET /health` → `200 {"status": "ok"}`
- Ops Dashboard: `GET /ops` (sign in with `OPS_PASSWORD`)

### Run offline unit tests
All **65** unit tests run offline against a local fake TMS (`tests/fake_tms.py`) and fake LLMs—never touching the live sandbox (**1** of the 65 tests is skipped cleanly when `sample_conversations.jsonl` isn't present):
```bash
python -m unittest discover -s tests -v
```

### Run real-LLM eval scripts (optional)
Requires `LLM_API_KEY` (and `sample_conversations.jsonl` for the sample suites):
```bash
python scripts/eval_en.py
python scripts/eval_custom_25.py
python scripts/eval_all.py
```

---

## 4. Environment Variables (Names Only)

Configure these in `.env` locally or in Render's Environment tab (never commit values):

- `TMS_BASE_URL` — Base URL for the Dellivery TMS API.
- `TMS_API_KEY` — TMS Bearer key used by background `AUTO_OUTREACH`.
- `GEMINI_API_KEY` / `LLM_API_KEY` — Gemini API key for intent/date/slot extraction (`GEMINI_API_KEY` overrides `LLM_API_KEY` if both are set).
- `GEMINI_MODEL` — Primary Gemini model name.
- `LLM_FALLBACK_MODEL` — Optional fallback Gemini model used only on `429`, `5xx`, or timeout.
- `DATABASE_URL` — Postgres connection string (uses local SQLite when unset).
- `NDR_DB_PATH` — Local SQLite file path (default `dellivery_tms.db`).
- `OPS_PASSWORD` — Password protecting `/ops`, `/api/ops/*`, and `/api/shipments/{awb}/timeline`.
- `EVAL_HOOKS_ENABLED` — Set to `true` to enable `/api/eval/*` routes.
- `AUTO_OUTREACH` — Set to `true` to enable background NDR polling (off by default).
- `POLL_INTERVAL_SECONDS` — Seconds between background outreach poll cycles (default `60`).
- `MAX_NEW_PER_CYCLE` — Max new NDR conversations started per outreach cycle (default `20`).
- `REMINDER_WAIT_SECONDS` — Silence wait before sending one reminder (default `7200` / 2h).
- `OPS_HANDOFF_WAIT_SECONDS` — Silence wait after reminder before flagging for ops (default `7200` / 2h).
- `VOICE_ENABLED` — Enable outbound Telnyx voice reminder calls (`false` by default).
- `VOICE_WAIT_SECONDS` — Wait after chat reminder before placing a voice call (default half of `OPS_HANDOFF_WAIT_SECONDS`, capped at `3600`s).
- `VOICE_TEST_NUMBER` — `+E164` test destination number; voice calls dial ONLY this number, never dataset numbers.
- `TELNYX_API_KEY` — Telnyx v2 API key for Call Control.
- `TELNYX_CONNECTION_ID` — Telnyx Call Control App / Connection ID.
- `TELNYX_FROM_NUMBER` — Telnyx outbound `+E164` caller ID.
- `TELNYX_PUBLIC_KEY` — Telnyx Ed25519 public key (base64) for verifying `POST /telnyx/webhook` signatures.

---

## 5. How Outreach, Voice & Eval Hooks Work

- **Automatic Outreach (`AUTO_OUTREACH`):** Polls open NDRs from `GET /v1/ndr`, saves the page cursor in the database (`outreach_cursor`) so it never gets stuck on early pages, and checks the tail pages every cycle after a full pass. Live customer chats always take priority over background polling inside the `30 req/min` TMS rate limit. Opted-out phones are skipped, one reminder is sent after 2 hours of silence, and unanswered chats are flagged for ops 2 hours later.
- **Voice Reminder via Telnyx (`VOICE_ENABLED`):** Off by default. When enabled, triggers one one-way reminder call per `(awb, attempt_no)` after the chat reminder gets no reply and before ops handoff, speaking in the customer's language (`en`, `hinglish`, `hi`, `ta`) to reply in chat (no address, phone, or chat link spoken). Calls dial ONLY `VOICE_TEST_NUMBER`, skip opted-out/resolved/taken-over chats, verify Ed25519 signatures + deduplicate events on `POST /telnyx/webhook`, and can be demoed via `OPS_PASSWORD`-protected `POST /api/ops/shipments/{awb}/voice-call`. If a call fails, ops handoff still runs on time.
- **Eval Hooks (`EVAL_HOOKS_ENABLED=true`):**
  - `POST /api/eval/conversations` starts a conversation for an `awb` using the passed-in `tms_api_key` (kept strictly in memory, never saved to the DB).
  - `POST /api/eval/conversations/{conversation_id}/messages` sends a customer turn through the same `ConversationEngine` used by `/c/{chat_token}` web chat.
- **Per-Brand Config (`ndr_agent/brand_config.py`):** Configure greeting `tone` (`formal` or `friendly`), `allowed_actions`, and `allowed_languages` per brand in one file. Unlisted or invalid entries fall back safely to defaults (with a warning log). Disallowed actions are never offered in chat and route to ops with no TMS write; `STOP` and safety rules cannot be turned off.

---

## 6. Safety Choices

- **No raw secrets stored or logged:** API keys are hashed (SHA-256) in idempotency records and never written to SQLite/Postgres or logs.
- **PII masking:** Phone numbers, names, and addresses are masked before any LLM call or log; opt-out lists store only hashed phone numbers.
- **Code-enforced business rules:** The LLM only extracts structured `intent`, relative `day_offset`/`weekday`, and `slot`. Python validates IST dates (today to +3 days, no Sundays), pincodes (`valid` and `serviceable`), and requires clear confirmation before any TMS write. Replies come strictly from fixed per-language templates.
- **Pre-send idempotency:** Every TMS write generates and saves an `Idempotency-Key` before sending, reuses it across retries/restarts, and marks lost responses `UNKNOWN` until verified via shipment timeline or `resume_write`.
- **Dashboard & chat security:** `/ops` uses `OPS_PASSWORD` with `HttpOnly`, `Secure`, `SameSite=Strict` signed cookies and per-IP failed-login rate limiting (`429`). All web chat and dashboard output is HTML-escaped, and full phone numbers are never displayed.

---

## 7. Eval Results & Limits

- **Offline unit suite:** **65/65** tests pass (`python -m unittest discover -s tests -v`; **1** of the 65 tests is skipped when `sample_conversations.jsonl` isn't present), covering TMS rate limiting, retries, lost-response idempotency, all 5 flows, 4 languages, `LLM_FALLBACK_MODEL`, outreach cursor/reminders, web chat, ops dashboard, Telnyx voice reminders/webhooks, and per-brand config.
- **Live Render + Sandbox verification:** Verified live on `https://dellivery-ndr-rescue-7qv7.onrender.com` across English, Hindi (Devanagari), Tamil, and `ADDRESS_ISSUE` (invalid pincode rejection followed by valid pincode + address update + re-attempt booking).
- **Eval script limits:** `scripts/eval_en.py`, `scripts/eval_all.py`, and `scripts/eval_custom_25.py` test against `sample_conversations.jsonl` and 25 custom English cases. A **277/279** run on `sample_conversations.jsonl` passed **before later changes** (automated outreach, web chat, ops dashboard, slot/date localization, and `LLM_FALLBACK_MODEL`). Because `sample_conversations.jsonl` was used during development to uncover and fix edge cases, accuracy on those samples is not an unbiased held-out benchmark; real accuracy must be measured on unseen pilot traffic.

---

## 8. Known Limitations

- **Delivery status not available from sandbox:** `GET /v1/shipments/{awb}` in the sandbox reports NDR/re-attempt states (e.g., `REATTEMPT_SCHEDULED`) and never simulates final `"delivered"` outcomes. As a result, the Ops Dashboard displays `"Not available from sandbox"` for `Rescued %` and `"Not enough data"` for `Cost per rescue`.
- **Web chat instead of live WhatsApp:** Customer chats run on unguessable `/c/{chat_token}` web links rather than WhatsApp Business API.
- **In-memory key for eval chats:** Eval-started chats keep `tms_api_key` in memory only, so a server restart clears that key (outreach-started chats use `TMS_API_KEY` from the environment).
- **Gemini rate limits:** Free-tier Gemini keys can hit `429` limits; mitigated via `LLM_FALLBACK_MODEL` and deterministic code fallbacks for unambiguous replies.
- **Rule-based address detection:** Pre-LLM address detection (`looks_like_address`) is rule-based (checking pincodes, house numbers, locality/street words, and business + landmark patterns) to avoid false positives on ordinary chat, so unusual unformatted addresses without those cues may not be caught before the LLM.

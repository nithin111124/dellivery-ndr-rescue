# Dellivery NDR Rescue Agent

Automated, multilingual chat agent and ops dashboard that rescues failed Cash-on-Delivery (NDR) shipments before they return to origin (RTO).

- **Live Home:** https://dellivery-ndr-rescue-7qv7.onrender.com/
- **Live Ops Dashboard:** https://dellivery-ndr-rescue-7qv7.onrender.com/ops
- **Architecture & Data Model:** [ARCHITECTURE.md](ARCHITECTURE.md)
- **Eval Report & Cost Math:** [docs/eval.md](docs/eval.md)
- **Discovery Notes:** [docs/discovery.md](docs/discovery.md)

---

## 1. The Problem

About **18%** of COD shipments fail on the first delivery attempt (NDR). Manual calling by the ops desk reaches only **~35%** of customers, often after the shipment is already marked for return (costing **INR 150–200** per RTO in two-way freight).

This service contacts customers automatically, handles all 5 NDR reason codes (`CUSTOMER_NOT_REACHABLE`, `ADDRESS_ISSUE`, `FUTURE_DELIVERY_REQUESTED`, `CUSTOMER_REFUSED`, `COD_NOT_READY`) in **English, Hindi, Hinglish, and Tamil**, confirms changes before writing to the TMS, and gives the ops team a password-protected dashboard for escalations and manual takeover.

---

## 2. Setup & Running Locally

### 1) Install dependencies
```bash
pip install -r requirements.txt
```

### 2) Configure environment
Copy [.env.example](.env.example) to `.env` and fill in your values (never commit `.env`):
```bash
cp .env.example .env
```

### 3) Run the web server
```bash
uvicorn ndr_agent.app:create_default_app --factory --host 0.0.0.0 --port 8000
```
- Home page: `GET /` (overview, links to `/ops` and `/health`, and how to get a customer chat link)
- Health check: `GET /health` or `HEAD /health` → `200 {"status": "ok"}`
- Ops Dashboard: `GET /ops` (sign in with `OPS_PASSWORD`)

### 4) Run offline unit tests
All **76** unit tests run offline against a local fake TMS (`tests/fake_tms.py`) and fake LLMs—never touching the live sandbox (**1** of the 76 tests is skipped cleanly when `sample_conversations.jsonl` isn't present):
```bash
python -m unittest discover -s tests -v
```

### 5) Run real-LLM eval scripts (optional)
Requires `LLM_API_KEY` (or `GEMINI_API_KEY`) and `sample_conversations.jsonl` for the sample suites:
```bash
python scripts/eval_en.py
python scripts/eval_custom_25.py
python scripts/eval_all.py
```

---

## 3. Test Login

To inspect the live Ops Dashboard at https://dellivery-ndr-rescue-7qv7.onrender.com/ops:
- **Password:** password provided in the submission form.
- Once signed in, you can filter conversations (`Needs attention`, `All`, `Active`, `Resolved`, `Abusive closed`), click any AWB to open the right-hand drawer (chat thread, shipment timeline, reply box, and `Take over` / `Release` switch), and open a customer's `/c/{chat_token}` web chat link.

---

## 4. Environment Variables (Names Only)

All variable names are listed in [.env.example](.env.example) (without real values):

- `TMS_BASE_URL` — Base URL for the Dellivery TMS API.
- `TMS_API_KEY` — TMS Bearer key used by background `AUTO_OUTREACH`.
- `GEMINI_API_KEY` / `LLM_API_KEY` — Gemini API key for intent/date/slot extraction (`GEMINI_API_KEY` overrides `LLM_API_KEY` if both are set).
- `GEMINI_MODEL` — Primary Gemini model name (default `gemini-3.5-flash-lite` if unset).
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

## 5. Feature Status (Built / Partial / Not Built)

| Feature | Status | Notes |
| --- | --- | --- |
| Rate-limited TMS client & pre-send idempotency | **Built** | `30 req/min` per key, `Retry-After` on `429`, exponential backoff on `5xx`/timeouts, SHA-256 action fingerprints, `UNKNOWN` recovery. |
| All 5 NDR flows in 4 languages (`en`, `hinglish`, `hi`, `ta`) | **Built** | Fixed templates, IST date/Sunday checks, pincode `valid` + `serviceable` + city mismatch checks, clear confirmation before every TMS write. |
| Safety & post-resolution guards | **Built** | Pre-LLM `STOP`/opt-out (hashed phone), abuse polite close + single post-abuse ops flag, post-resolved cancel/change ops flag, PII masking, address guard. |
| Postgres & SQLite persistence + safe schema upgrades | **Built** | `DATABASE_URL` for Postgres in production, SQLite locally, non-locking migrations. |
| Background outreach (`AUTO_OUTREACH`) | **Built** | Saved page cursor, tail-page checks, 2h reminder + 2h ops handoff, live chats prioritized over polling. |
| Web chat (`/c/{chat_token}`) & Ops Dashboard (`/ops`) | **Built** | Sidebar, KPIs, inline SVG charts, right-hand drawer (chat/timeline/reply/takeover switch), 3s live polling, `HttpOnly`/`Secure`/`SameSite=Strict` cookie + IP rate limit, `GET /` home page. |
| Per-brand config (`ndr_agent/brand_config.py`) | **Built** | Tone (`formal`/`friendly`), allowed actions, allowed languages; `STOP` and safety rules cannot be disabled. |
| Eval hooks (`/api/eval/conversations*`) | **Built** | Enabled via `EVAL_HOOKS_ENABLED=true`; passed-in `tms_api_key` kept in memory only. |
| Outbound voice reminder via Telnyx (`VOICE_ENABLED`) | **Partial** | Signed `POST /telnyx/webhook`, demo trigger route, and one-way multilingual reminder work, but restricted to `VOICE_TEST_NUMBER` only (never dials real customer numbers). |
| Delivery outcome & rescue % tracking | **Partial** | `Scheduled %` proxy and token-based `AI cost` estimate work; `Rescued %` and `Cost per rescue` show `N/A` because sandbox `GET /v1/shipments/{awb}` does not simulate `"delivered"`. |
| Live WhatsApp Business API integration | **Not Built** | Customer conversations run over unguessable `/c/{chat_token}` web links instead of WhatsApp. |
| Two-way conversational voice agent | **Not Built** | Telnyx integration is a one-way reminder asking the customer to reply in chat. |

---

## 6. AI Usage Log & What Was Checked by Hand

- **AI coding tools:** Wrote the application code, tests, and documentation in this repository.
- **Claude chat:** Guided project planning, prompt design, architecture decisions, and code reviews.
- **Gemini in the app:** Runs at runtime via `GeminiExtractor` (`GEMINI_API_KEY` / `LLM_API_KEY`, plus `LLM_FALLBACK_MODEL`) strictly to extract structured `intent`, relative `day_offset`/`weekday`, and `slot` from masked customer text.
- **Checked by hand:**
  - Reviewed implementation plans, diffs, and `.gitignore` before commits; verified `.env`, API keys, `OPS_PASSWORD`, phone numbers, and dataset files stayed out of Git and logs.
  - Tested live Render + TMS sandbox flows manually in the `/c/{chat_token}` web chat and `/ops` dashboard across English, Hindi, Tamil, `ADDRESS_ISSUE` (invalid then valid pincode), post-resolved cancel/change requests, abuse close, and a Telnyx test call to `VOICE_TEST_NUMBER`.
  - Reviewed real-LLM eval outputs (`scripts/eval_en.py`, `scripts/eval_all.py`, `scripts/eval_custom_25.py`) and verified the offline unit test suite passes (**76/76** tests; **1** skipped without `sample_conversations.jsonl`).

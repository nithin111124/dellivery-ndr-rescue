# Dellivery NDR Rescue Pilot — Discovery Summary

## 1. Users
- **Ritu Malhotra (Head of Last-Mile Ops):** Pilot sponsor; tracks RTO rate, rescued shipments, and cost per rescue (< INR 10).
- **Fatima (NDR Desk Lead) & 40-person Gurugram Desk:** Currently call customers from spreadsheets; need a screen to view chats, handle escalations, and take over conversations.
- **Karan (TMS Engineer):** Maintains the legacy TMS API (NDR feed, writes, pincodes, opt-out, payment links).
- **Couriers & COD Customers:** Couriers receive updated run instructions without double-booking; customers get chat outreach in their language.

## 2. Today's Process
About **18%** of COD shipments fail on the first attempt (NDR). The 40-person Gurugram desk calls customers from a spreadsheet and reaches only **~35%**, usually after the courier already marked the shipment for return. Each RTO costs the brand **INR 150–200** in two-way freight, and brands are leaving over RTO rates.

## 3. Success Metrics & Measurement (4-Week Pilot)
*Definition of **rescued**: a shipment **delivered** after our intervention. A scheduled re-attempt alone is not rescued yet.*

| Metric | Target | How It Is Measured |
| :--- | :--- | :--- |
| **RTO Rate** | **31% → < 24%** | Share of pilot-brand NDR shipments ending in RTO vs. delivered in TMS over 4 weeks. |
| **Re-attempt Success** | **> 70%** | Share of rescheduled/updated re-attempts that end in delivery in TMS. |
| **Median Resolve Time** | **< 2 hours** | Median time from failed attempt (`attempted_at`) to confirmed resolution in TMS. |
| **Cost per Rescue** | **< INR 10** | Total AI/LLM and messaging cost divided by **rescued** (delivered) shipments. |

## 4. Scope & Non-Scope

### In Scope — Built Now
- **All 5 NDR flows:** `CUSTOMER_NOT_REACHABLE`, `FUTURE_DELIVERY_REQUESTED`, `ADDRESS_ISSUE` (house/street, landmark, TMS `valid` + `serviceable` pincode check, city mismatch prompt, plus follow-up slot), `CUSTOMER_REFUSED` (confirm once before RTO), and `COD_NOT_READY` (prepaid link or new slot).
- **4 languages with fixed templates:** English, Hindi (Devanagari), Hinglish, and Tamil, with localized dates (`Thu, 24 Dec`) and localized slot labels (`subah`/`सुबह`/`காலை`), polite close on abuse, and off-topic redirect.
- **Safety & validation:** Pre-LLM `STOP` check + hashed-phone opt-out, PII masking before LLM/logs, IST date rules (today–3 days, no Sundays), clear-yes confirmation before any TMS write, `LLM_FALLBACK_MODEL` on `429`/`5xx`/timeout, and deterministic fallback for unambiguous replies.
- **Resilient TMS client:** `30 req/min` per key, `Retry-After` on `429`, `5xx`/timeout backoff, paginated NDR list, pre-send `Idempotency-Key` in SQLite/Postgres, and `UNKNOWN` recovery via timeline/retry + ops flag.
- **Automatic outreach & Web Chat:** Background NDR polling with persistent page cursor (`AUTO_OUTREACH`), 2-hour reminder + 2-hour ops handoff, and mobile-friendly `/c/{chat_token}` web chat.
- **Outbound voice reminder (Telnyx):** `VOICE_ENABLED` off by default; one-way reminder call in the customer's language (`en`, `hinglish`, `hi`, `ta`) after chat reminder silence and before ops handoff, dialing ONLY `VOICE_TEST_NUMBER`, skipping opted-out/resolved/taken-over chats, with Ed25519-signed `POST /telnyx/webhook` deduplication and `OPS_PASSWORD`-protected `POST /api/ops/shipments/{awb}/voice-call` for demos.
- **Per-brand config (`ndr_agent/brand_config.py`):** Single-file per-brand `tone` (`formal`/`friendly`), `allowed_actions`, and `allowed_languages` (unlisted/invalid entries fall back to defaults; disallowed actions are never offered and route to ops with no TMS write; `STOP` and safety rules cannot be disabled).
- **Ops Dashboard (`/ops`):** `OPS_PASSWORD`-protected (`HttpOnly`/`Secure`/`SameSite=Strict` cookie + failed-login rate limit), `"Needs attention"` filter first, conversation view, takeover/release/reply, IST shipment timeline, and timeline-based metrics (showing `re-attempt scheduled` separately from `rescued`, actual Gemini token cost estimates, and `"Not available from sandbox"` for delivery status).

### In Scope — Planned (Post-Sandbox / Production)
- **Live delivery outcome sync:** Measure `Rescued %` and `Cost per rescue` once connected to production TMS `"delivered"` status events (not emitted by sandbox).
- **Held-out evaluation:** Measure accuracy on unseen pilot conversations (outside `sample_conversations.jsonl` used during development).

### Non-Scope (Out of Scope)
- **Promises:** never offer refunds, discounts, or free delivery.
- **Sunday deliveries** or re-attempts more than 3 days ahead.
- **Live WhatsApp/SMS** integration (web chat only for pilot) and rollout beyond pilot brands.

## 5. Risks & Fixes
| Risk | Fix |
| :--- | :--- |
| **AI misunderstands a reply & books wrong slot** | Repeat date and slot back and require a clear `"yes"` before writing; ops can take over in `/ops`. |
| **Flaky TMS (`5xx`), `30 req/min` limit, dropped webhooks** | Poll `GET /v1/ndr` (`50`/page) with saved cursor; enforce `30 req/min` per key (live chats first), obey `Retry-After`, retry `5xx`/timeouts with backoff. |
| **Double-booking couriers on retries** | Persist `Idempotency-Key` in SQLite/Postgres *before* sending; mark lost writes `UNKNOWN` until confirmed via timeline or retry. |
| **Bad / unserviceable pincodes** | Check `GET /v1/pincodes/{pincode}` (`valid` + `serviceable`) and ask for city if pincode prefix differs before writing. |
| **PII in third-party AI logs** | Mask phones, names, and addresses before LLM calls/logs; store only hashed phones; never show full phones in `/ops`. |
| **AI promising discounts/refunds** | LLM extracts fields only; Python code controls all rules and replies. |
| **Messaging opted-out customers** | Check `STOP` in code before LLM, call TMS `opt-out`, and block by hashed phone. |

## 6. Assumptions
- **Reminder timing (assumptions):** Wait **2 hours** *(assumption)* after initial outreach, send **one** reminder, wait another **2 hours** *(assumption)*, then hand off to the ops team.
- **Web chat instead of real WhatsApp:** Pilot chats run via `/c/{chat_token}` web chat rather than live WhatsApp Business API.
- **Rule-based address detection:** Pre-LLM address detection is rule-based (relying on structural cues such as house numbers, pincodes, locality/street terms, or business + landmark patterns) and can miss unusual unformatted addresses.
- **Sandbox parity:** Sandbox TMS endpoints, limits, and `Idempotency-Key` behavior match the pilot TMS (except final `"delivered"` status, which the sandbox does not simulate).

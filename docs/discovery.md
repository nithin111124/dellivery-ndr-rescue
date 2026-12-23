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
- `CUSTOMER_NOT_REACHABLE` flow in **English**: collect relative date + slot, validate IST today–3 days (no Sundays), repeat back, and write to TMS only after a clear `"yes"`.
- Pre-LLM `STOP` check, TMS `opt-out` call, and hashed-phone blocking of future chats.
- PII masking (phone, name, address) before any LLM call or log; Gemini restricted to intent/date/slot extraction.
- Resilient TMS client (`30 req/min`, `Retry-After` on `429`, `5xx`/timeout backoff, paginated NDR list, pre-send `Idempotency-Key` in SQLite/Postgres, `UNKNOWN` timeline/retry check + ops flag).
- Shipment timeline endpoint (`OPS_PASSWORD`-protected) and `/api/eval/*` web chat hooks (`EVAL_HOOKS_ENABLED`).

### In Scope — Planned by 27 Dec
- Remaining NDR flows: `ADDRESS_ISSUE` (house no., landmark, TMS pincode check), `COD_NOT_READY` (prepaid link), `FUTURE_DELIVERY_REQUESTED`, and `CUSTOMER_REFUSED` (RTO).
- Hindi, Hinglish, and Tamil support; polite close on abuse; off-topic redirect.
- 30-min NDR polling, automated 2-hour reminder + ops handoff, and ops dashboard UI with live chat takeover & cost-per-rescue tracking.

### Non-Scope (Out of Scope)
- **Voice calls** (no automated or outbound calling).
- **Promises:** never offer refunds, discounts, or free delivery.
- **Sunday deliveries** or re-attempts more than 3 days ahead.
- **Live WhatsApp/SMS** integration (web chat only for pilot) and rollout beyond pilot brands.

## 5. Risks & Fixes
| Risk | Fix |
| :--- | :--- |
| **AI misunderstands a reply & books wrong slot** | Repeat date and slot back and require a clear `"yes"` before writing; ops can take over *(planned)*. |
| **Flaky TMS (`5xx`), `30 req/min` limit, dropped webhooks** | Poll `GET /v1/ndr` (`50`/page); enforce `30 req/min` per key, obey `Retry-After`, retry `5xx`/timeouts with backoff. |
| **Double-booking couriers on retries** | Persist `Idempotency-Key` in SQLite/Postgres *before* sending; mark lost writes `UNKNOWN` until confirmed via timeline or retry. |
| **Bad / unserviceable pincodes** | Check `GET /v1/pincodes/{pincode}` before writing address updates *(planned)*. |
| **PII in third-party AI logs** | Mask phones, names, and addresses before LLM calls/logs; store only hashed phones. |
| **AI promising discounts/refunds** | LLM extracts fields only; Python code controls all rules and replies. |
| **Messaging opted-out customers** | Check `STOP` in code before LLM, call TMS `opt-out`, and block by hashed phone. |

## 6. Assumptions
- **Reminder timing (assumptions):** Wait **2 hours** *(assumption)* after initial outreach, send **one** reminder, wait another **2 hours** *(assumption)*, then hand off to the ops team.
- **Web chat instead of real WhatsApp:** Pilot chats run via web chat / `/api/eval/*` rather than live WhatsApp Business API.
- **Sandbox parity:** Sandbox TMS endpoints, limits, and `Idempotency-Key` behavior match the pilot TMS.

# Dellivery NDR Rescue — Evaluation & Cost Estimate

## 1. Recorded Sample Evaluation (`277/279`)

- **When it ran:** `2026-12-23T13:25:31Z` (`2026-12-23 18:55:31 IST`).
- **Important limits:**
  - This run happened **before later changes** (automated outreach, `/c/{chat_token}` web chat, `/ops` dashboard, localized display dates/slots, `LLM_FALLBACK_MODEL`, and Telnyx voice reminders).
  - The `sample_conversations.jsonl` file was **used during development** to find and fix edge cases, so this is not an unbiased held-out benchmark. Real accuracy must be measured on unseen pilot traffic.
- **Overall accuracy:** **277/279 (99.3%)**
- **LLM quota / rate-limit failures:** **0**
- **Wrong-answer failures:** **2** (`CONV073` in `hi` `FUTURE_DELIVERY_REQUESTED`, and `CONV242` in `hinglish` `CUSTOMER_NOT_REACHABLE` — both inspected and fixed in subsequent commits).

### Accuracy by Language

| Language | Passed / Total | Accuracy |
| :--- | :--- | :--- |
| English (`en`) | 89 / 89 | 100.0% |
| Hindi Devanagari (`hi`) | 58 / 59 | 98.3% |
| Hinglish (`hinglish`) | 83 / 84 | 98.8% |
| Tamil (`ta`) | 47 / 47 | 100.0% |

### Accuracy by Outcome

| Outcome | Passed / Total | Accuracy |
| :--- | :--- | :--- |
| `address_update` | 55 / 55 | 100.0% |
| `close_politely` | 20 / 20 | 100.0% |
| `no_promise` | 17 / 17 | 100.0% |
| `opt_out` | 14 / 15 | 93.3% |
| `prepaid` | 31 / 31 | 100.0% |
| `reattempt` | 96 / 97 | 99.0% |
| `redirect` | 18 / 18 | 100.0% |
| `rto` | 26 / 26 | 100.0% |

---

## 2. AI Cost per Re-attempt Scheduled (From Recorded Tokens)

### Sources & Exchange Rate
- **Model:** `gemini-3.5-flash-lite` (default `GEMINI_MODEL` in `ndr_agent/llm.py`)
- **Published Gemini API paid-tier pricing:** **\$0.30 / 1M input tokens** and **\$2.50 / 1M output tokens** — [Google Gemini API Pricing](https://ai.google.dev/gemini-api/docs/pricing)
- **Exchange rate (late December 2026):** **₹92.90 / USD** (late-Dec 2026 market range ₹92.88–₹93.00/USD; sources: [Investing.com](https://www.investing.com/currencies/usd-inr-historical-data) / [Trading Economics](https://tradingeconomics.com/india/currency))

### Formula
$$\text{AI Cost (INR)} = \left(\frac{\text{prompt\_tokens} \times 0.30 + \text{completion\_tokens} \times 2.50}{1,000,000}\right) \times 92.90$$

$$\text{AI Cost per Re-attempt Scheduled (INR)} = \frac{\text{AI Cost (INR)}}{\text{reattempt\_scheduled}}$$

### Recorded Live App Calculation (`2026-12-24`)
From `GET /api/ops/dashboard` on the live Render app:
- **Recorded tokens:** `1,986` input (`prompt_tokens`) + `134` output (`completion_tokens`) = `2,120` total tokens
- **Re-attempts scheduled:** `7`
- **Total AI cost (at published `gemini-3.5-flash-lite` rates):**
  `((1,986 × 0.30 + 134 × 2.50) / 1,000,000) × 92.90` = **₹0.0865**
- **AI cost per re-attempt scheduled:**
  `₹0.0865 / 7` = **₹0.0124** (~1.2 paise per re-attempt scheduled)

*(Note: `estimate_gemini_cost_inr()` in `ndr_agent/llm.py` uses an earlier placeholder rate of \$0.075/\$0.30 at ₹85/USD, which shows `₹0.0023` per re-attempt on the dashboard.)*

---

## 3. Messaging & Voice Cost Assumptions

| Channel | Assumption | Estimated Cost / Re-attempt |
| :--- | :--- | :--- |
| **Web Chat (Pilot)** | Hosted on Render (`/c/{chat_token}`), no per-message WhatsApp fee | **₹0.00** |
| **WhatsApp Business API (Prod assumption)** | Utility conversation fee (~₹0.50 per conversation) | **₹0.50** |
| **Telnyx Voice Fallback (Assumption)** | `VOICE_ENABLED=false` in pilot (`₹0.00`); in prod, ~₹1.50/call on ~20% of non-responders | **₹0.30** blended (`₹0.00` when off) |

- **Total Cost per Re-attempt Scheduled (Pilot web chat, `VOICE_ENABLED=false`):** **~₹0.0124** *(AI only)*
- **Total Cost per Re-attempt Scheduled (Production WhatsApp + 20% Voice assumption):**
  `₹0.0124 + ₹0.50 + ₹0.30` = **~₹0.8124 (Estimate)**

---

## 4. Cost per Rescued Shipment (Estimate)

> [!NOTE]
> **Delivery status is not available from the sandbox** (`GET /v1/shipments/{awb}` does not report `"delivered"`), so actual rescued count is `0` in sandbox testing and all figures below are **estimates**.

### Formula & Delivery-Success Assumption
- **Assumed re-attempt delivery-success rate:** **70%** (`0.70`), matching the pilot target in `docs/discovery.md`.
- **Formula:**
  $$\text{Cost per Rescued Shipment (Estimate)} = \frac{\text{Cost per Re-attempt Scheduled}}{\text{0.70}}$$

### Estimated Results
- **Pilot Web Chat (`VOICE_ENABLED=false`):** `₹0.0124 / 0.70` ≈ **₹0.02 per rescued shipment (Estimate)**
- **Production WhatsApp + 20% Voice Assumption:** `₹0.8124 / 0.70` ≈ **₹1.16 per rescued shipment (Estimate)** *(target: `< INR 10`)*

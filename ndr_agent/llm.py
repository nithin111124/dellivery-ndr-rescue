"""LLM intent/date/slot extractor (Gemini provider + protocol for fake testing)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import time
from typing import Any, Protocol

import httpx

from dellivery_tms.models import VALID_SLOTS


class LLMExtractionError(RuntimeError):
    """Raised when the LLM call fails, times out, or returns invalid output."""


class LLMRateLimitError(LLMExtractionError):
    """Raised when the LLM call fails due to quota exhaustion or 429 rate limits."""


@dataclass(frozen=True)
class ExtractionResult:
    """Structured extraction returned by the LLM (no business decisions)."""

    intent: str
    day_offset: int | None = None
    weekday: str | None = None
    slot: str | None = None
    has_condition: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    model_used: str | None = None


def estimate_gemini_cost_inr(model_name: str | None, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate Gemini API cost in INR from recorded token counts (USD/1M * 85 INR)."""
    name = (model_name or "").lower()
    if "lite" in name:
        usd_in, usd_out = 0.075, 0.30
    else:
        usd_in, usd_out = 0.10, 0.40
    usd = (max(0, prompt_tokens) * usd_in + max(0, completion_tokens) * usd_out) / 1_000_000.0
    return usd * 85.0


class LLMExtractor(Protocol):
    """Protocol for intent, relative date, and slot extraction."""

    def extract(
        self,
        masked_text: str,
        *,
        state: str,
        proposed_date: str | None = None,
        proposed_slot: str | None = None,
    ) -> ExtractionResult:
        ...


_SYSTEM_PROMPT = """You extract structured fields from a customer's message (English, Hindi Devanagari, Roman Hinglish, or Tamil) about a failed parcel delivery.
Return ONLY a JSON object with these exact keys:
- "intent": one of "provide_slot", "confirm_yes", "change_or_condition", "choose_prepaid", "refuse_rto", "provide_address", "abuse", "discount_request", "off_topic", "question"
- "day_offset": integer (0 for today/aaj/आज/இன்று, 1 for tomorrow/kal/कल/நாளை, 2 for day after tomorrow/parso/परसों/நாளை மறுநாள், etc.) or null
- "weekday": lowercase English weekday name ("monday".."sunday") or null
- "slot": one of "morning" (subah/सुबह/காலை), "afternoon" (dopahar/दोपहर/மதியம்), "evening" (shaam/शाम/மாலை), or null
- "has_condition": boolean (true if the customer says "yes" with a condition or change like "yes but Friday" or "haan lekin shaam ko")

Rules:
- Never compute calendar dates; only output day_offset or weekday.
- In a delivery slot request, "kal" / "कल" means tomorrow (day_offset=1) and "parso" / "परसों" means day after tomorrow (day_offset=2).
- Clear unconditional confirmations in any language ("yes", "yes, correct", "ok", "sure", "haan", "ji", "theek hai", "sahi hai", "हाँ", "हाँ, सही है", "जी", "ठीक है", "ஆமா", "ஆம்", "சரி") MUST be intent="confirm_yes" and has_condition=false.
- Anything with a change or "no" ("no", "nahi", "नहीं", "இல்லை", "yes but...", "haan par...", "ஆனால்...") is NOT confirm_yes; use "change_or_condition", "refuse_rto", or "question".
- Requests to pay online / UPI / card / payment link ("pay online", "online bhugtan", "ऑनलाइन भुगतान", "ஆன்லைன்") MUST be intent="choose_prepaid".
- Refusals / "never ordered" / "cancel" / "return" ("nahi mangaya", "ऑर्डर नहीं किया", "ஆர்டர் செய்யவில்லை") MUST be intent="refuse_rto".
- Requests for discount, refund, cashback, or free delivery ("chhoot", "discount", "तल्लूबडी", "தள்ளுபடி") MUST be intent="discount_request".
- Hostile insults or profanity in any language MUST be intent="abuse".
- Unrelated questions (cricket, weather, etc.) MUST be intent="off_topic".
"""


def _parse_extraction_payload(raw: dict[str, Any]) -> ExtractionResult:
    intent = str(raw.get("intent") or "").strip().lower()
    valid_intents = {
        "provide_slot",
        "confirm_yes",
        "change_or_condition",
        "choose_prepaid",
        "refuse_rto",
        "provide_address",
        "abuse",
        "discount_request",
        "off_topic",
        "question",
    }
    if intent not in valid_intents:
        intent = "question"

    day_offset = raw.get("day_offset")
    if isinstance(day_offset, bool) or (day_offset is not None and not isinstance(day_offset, int)):
        try:
            day_offset = int(day_offset)
        except (TypeError, ValueError):
            day_offset = None

    weekday = raw.get("weekday")
    weekday = weekday.strip().lower() if isinstance(weekday, str) and weekday.strip() else None

    slot = raw.get("slot")
    if isinstance(slot, str):
        slot = slot.strip().lower()
        if slot not in VALID_SLOTS:
            slot = None
    else:
        slot = None

    has_condition = bool(raw.get("has_condition", False))
    return ExtractionResult(
        intent=intent,
        day_offset=day_offset,
        weekday=weekday,
        slot=slot,
        has_condition=has_condition,
    )


class GeminiExtractor:
    """Gemini REST API extractor using httpx (never logs or persists API keys)."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        model: str | None = None,
        fallback_model: str | None = None,
        timeout: float = 10.0,
        max_retries: int = 2,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        key = (
            api_key
            if api_key is not None
            else (os.environ.get("GEMINI_API_KEY") or os.environ.get("LLM_API_KEY") or "")
        )
        self._api_key = key.strip()
        self._model = (model or os.environ.get("GEMINI_MODEL") or "gemini-3.5-flash-lite").strip()
        fb = fallback_model if fallback_model is not None else (os.environ.get("LLM_FALLBACK_MODEL") or "")
        fb_clean = fb.strip()
        self._fallback_model = fb_clean if (fb_clean and fb_clean != self._model) else None
        self._timeout = float(timeout)
        self._max_retries = int(max_retries)
        self._http = httpx.Client(timeout=self._timeout, transport=transport)

    def close(self) -> None:
        self._http.close()

    def extract(
        self,
        masked_text: str,
        *,
        state: str,
        proposed_date: str | None = None,
        proposed_slot: str | None = None,
    ) -> ExtractionResult:
        if not self._api_key:
            raise LLMExtractionError("GEMINI_API_KEY is not configured")

        user_prompt = json.dumps(
            {
                "state": state,
                "proposed_date": proposed_date,
                "proposed_slot": proposed_slot,
                "customer_message": masked_text,
            },
            ensure_ascii=False,
        )
        try:
            return self._call_model(self._model, user_prompt)
        except _FallbackEligibleError as exc:
            if self._fallback_model:
                return self._call_model(self._fallback_model, user_prompt)
            raise exc.cause from exc.cause

    def _call_model(self, model_name: str, user_prompt: str) -> ExtractionResult:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:generateContent"
        )
        payload = {
            "system_instruction": {"parts": [{"text": _SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
            },
        }
        for attempt in range(self._max_retries + 1):
            try:
                resp = self._http.post(
                    url,
                    params={"key": self._api_key},
                    json=payload,
                )
                if resp.status_code == 429 or resp.status_code >= 500:
                    if attempt < self._max_retries:
                        retry_after = resp.headers.get("Retry-After")
                        delay = float(retry_after) if retry_after and retry_after.isdigit() else (2.0 ** attempt) * 2.0
                        time.sleep(min(delay, 15.0))
                        continue
                resp.raise_for_status()
                body = resp.json()
                text = body["candidates"][0]["content"]["parts"][0]["text"]
                parsed = json.loads(text)
                if not isinstance(parsed, dict):
                    raise LLMExtractionError("Gemini returned non-object JSON")
                res = _parse_extraction_payload(parsed)
                usage = body.get("usageMetadata") or {}
                pt = int(usage.get("promptTokenCount") or 0)
                ct = int(usage.get("candidatesTokenCount") or 0)
                tt = int(usage.get("totalTokenCount") or (pt + ct))
                return ExtractionResult(
                    intent=res.intent,
                    day_offset=res.day_offset,
                    weekday=res.weekday,
                    slot=res.slot,
                    has_condition=res.has_condition,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    total_tokens=tt,
                    model_used=model_name,
                )
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
                if attempt < self._max_retries and not isinstance(exc, httpx.HTTPStatusError):
                    time.sleep((2.0 ** attempt) * 1.0)
                    continue
                if isinstance(exc, httpx.HTTPStatusError):
                    status = exc.response.status_code
                    if status == 429:
                        raise _FallbackEligibleError(LLMRateLimitError("Gemini rate limit / quota exceeded (429)")) from exc
                    if status >= 500:
                        raise _FallbackEligibleError(LLMExtractionError(f"Gemini server error ({status})")) from exc
                    raise LLMExtractionError(f"Gemini request failed: HTTPStatusError") from exc
                if isinstance(exc, httpx.TimeoutException):
                    raise _FallbackEligibleError(LLMExtractionError(f"Gemini request timed out: {type(exc).__name__}")) from exc
                raise LLMExtractionError(f"Gemini request failed: {type(exc).__name__}") from exc
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                raise LLMExtractionError(f"Invalid Gemini response format: {type(exc).__name__}") from exc
        raise LLMExtractionError("Gemini request failed after retries")


class _FallbackEligibleError(Exception):
    """Internal wrapper for 429, 5xx, or timeout errors eligible for LLM_FALLBACK_MODEL."""

    def __init__(self, cause: LLMExtractionError) -> None:
        super().__init__(str(cause))
        self.cause = cause

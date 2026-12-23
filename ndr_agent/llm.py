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


@dataclass(frozen=True)
class ExtractionResult:
    """Structured extraction returned by the LLM (no business decisions)."""

    intent: str
    day_offset: int | None = None
    weekday: str | None = None
    slot: str | None = None
    has_condition: bool = False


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


_SYSTEM_PROMPT = """You extract structured fields from a customer's English message about a failed parcel delivery.
Return ONLY a JSON object with these exact keys:
- "intent": one of "provide_slot", "confirm_yes", "change_or_condition", "choose_prepaid", "refuse_rto", "provide_address", "abuse", "discount_request", "off_topic", "question"
- "day_offset": integer (0 for today, 1 for tomorrow, 2 for day after tomorrow, etc.) or null
- "weekday": lowercase weekday name ("monday".."sunday") or null
- "slot": one of "morning", "afternoon", "evening", or null
- "has_condition": boolean (true if the customer says "yes" with a condition or change like "yes but Friday")

Rules:
- Never compute calendar dates; only output day_offset or weekday.
- Clear unconditional confirmations ("yes", "yes, correct", "confirmed", "ok yes", "sure") MUST be intent="confirm_yes" and has_condition=false.
- Conditional confirmations or changes ("yes but Friday", "yes in the evening") MUST be intent="change_or_condition" and has_condition=true.
- Requests to pay online / UPI / card / payment link MUST be intent="choose_prepaid".
- Refusals / "never ordered" / "cancel it" / "return it" MUST be intent="refuse_rto".
- Requests for a discount, refund, cashback, or free delivery MUST be intent="discount_request".
- Hostile insults or profanity MUST be intent="abuse".
- Unrelated questions (sports, weather, jokes, etc.) MUST be intent="off_topic".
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
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self._model}:generateContent"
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
                return _parse_extraction_payload(parsed)
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
                if attempt < self._max_retries and not isinstance(exc, httpx.HTTPStatusError):
                    time.sleep((2.0 ** attempt) * 1.0)
                    continue
                raise LLMExtractionError(f"Gemini request failed: {type(exc).__name__}") from exc
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                raise LLMExtractionError(f"Invalid Gemini response format: {type(exc).__name__}") from exc
        raise LLMExtractionError("Gemini request failed after retries")

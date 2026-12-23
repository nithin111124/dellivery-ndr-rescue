"""General rule-based Indian address parser (runs locally without LLM)."""

from __future__ import annotations

from dataclasses import dataclass
import re

_PINCODE_LABEL_RE = re.compile(r"(?i)\b(?:pin\s*code|pincode|pin|zip)\s*[:=-]?\s*(\d{4,7})\b")
_PINCODE_TAIL_RE = re.compile(r"(?:^|[\s,;.-])(\d{5,6})\s*[.!]?\s*$")
_PINCODE_ANY_RE = re.compile(r"\b(\d{5,6})\b")

_LANDMARK_RE = re.compile(
    r"(?i)\b(?:landmark|near(?:by)?|opp(?:osite)?(?:\s+to)?|behind|beside|next\s+to|in\s+front\s+of)\s*[:=-]?\s*([^,;\n]+)"
)

_PREFIX_RE = re.compile(
    r"(?i)^(?:"
    r"(?:the\s+)?(?:new|correct(?:ed)?|full|updated)?\s*address\s*(?:is|should\s+be)?\s*[:.-]?\s*"
    r"|house\s*(?:no|number)?\s*(?:is\s+missing)?\s*[.:,-]?\s*"
    r"|it\s+is\s+"
    r"|please\s+(?:update|deliver\s+to)\s+"
    r")+"
)


@dataclass(frozen=True)
class ParsedAddress:
    line1: str | None = None
    landmark: str | None = None
    pincode: str | None = None


def extract_pincode_candidate(text: str) -> str | None:
    """Extract a 4-7 digit pincode candidate if present in text."""
    if not text:
        return None
    m = _PINCODE_LABEL_RE.search(text)
    if m:
        return m.group(1)
    m = _PINCODE_TAIL_RE.search(text)
    if m:
        return m.group(1)
    m = _PINCODE_ANY_RE.search(text)
    if m:
        return m.group(1)
    return None


def looks_like_pincode_correction(text: str) -> bool:
    """True when a short message is mainly providing a corrected pincode."""
    cleaned = text.strip()
    if not cleaned:
        return False
    pin = extract_pincode_candidate(cleaned)
    if not pin:
        return False
    # Short message (< 45 chars) without landmark markers
    return len(cleaned) <= 45 and not _LANDMARK_RE.search(cleaned)


def parse_address_fields(text: str) -> ParsedAddress:
    """Extract line1, landmark, and pincode from a free-form English address message."""
    if not text or not text.strip():
        return ParsedAddress()

    working = text.strip()

    # 1. Extract pincode
    pincode: str | None = None
    m_pin = _PINCODE_LABEL_RE.search(working)
    if m_pin:
        pincode = m_pin.group(1)
        working = working[: m_pin.start()] + " " + working[m_pin.end() :]
    else:
        m_tail = _PINCODE_TAIL_RE.search(working)
        if m_tail:
            pincode = m_tail.group(1)
            working = working[: m_tail.start(1)] + " " + working[m_tail.end(1) :]

    # 2. Extract landmark
    landmark: str | None = None
    m_lm = _LANDMARK_RE.search(working)
    if m_lm:
        landmark = m_lm.group(1).strip(" ,.;:-")
        working = working[: m_lm.start()] + " " + working[m_lm.end() :]

    # 3. Clean remaining text for line1
    working = re.sub(r"\s+", " ", working).strip(" ,.;:-")
    # Iteratively strip conversational prefixes like "House no is missing. Full address:"
    for _ in range(3):
        updated = _PREFIX_RE.sub("", working).strip(" ,.;:-")
        if updated == working:
            break
        working = updated

    line1: str | None = None
    # A valid house/street line1 should have at least 4 chars and contain a digit or street separator
    if len(working) >= 4 and (any(ch.isdigit() for ch in working) or "," in working):
        line1 = working

    return ParsedAddress(
        line1=line1 or None,
        landmark=landmark or None,
        pincode=pincode or None,
    )

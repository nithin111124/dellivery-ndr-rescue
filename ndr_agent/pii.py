"""PII masking and one-way phone hashing for safe LLM calls and logging."""

from __future__ import annotations

import hashlib
import re
from typing import Iterable
import unicodedata

_PINCODE_RE = re.compile(r"(?<!\d)\d{6}(?!\d)")
_DIGIT_PHONE_SPAN_RE = re.compile(
    r"(?<!\d)(?:\(?\s*(?:\+?91|0)\s*\)?[\s.\-]*)?(?:[()\s.\-]*\d){10}(?!\d)"
)

_DIGIT_WORDS: dict[str, int] = {
    # English
    "zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    # Hinglish
    "shunya": 0, "sifar": 0, "ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4,
    "paanch": 5, "panch": 5, "chhe": 6, "che": 6, "saat": 7, "sat": 7,
    "aath": 8, "ath": 8, "nau": 9,
    # Hindi Devanagari
    "शून्य": 0, "सिफर": 0, "एक": 1, "दो": 2, "तीन": 3, "चार": 4,
    "पांच": 5, "पाँच": 5, "छह": 6, "छे": 6, "सात": 7, "आठ": 8, "नौ": 9,
    # Tamil
    "பூஜ்ஜியம்": 0, "ஒன்று": 1, "இரண்டு": 2, "மூன்று": 3, "நான்கு": 4,
    "ஐந்து": 5, "ஆறு": 6, "ஏழு": 7, "எட்டு": 8, "ஒன்பது": 9,
}
_MULTIPLIER_WORDS: dict[str, int] = {"double": 2, "triple": 3}
_SPELLED_TOKEN_RE = re.compile(r"[^\s,;.\-()]+")


def _mask_digit_phones(text: str) -> str:
    """Mask 10-digit phones with spaces, hyphens, dots, brackets, or Indian-script digits."""
    norm = normalize_digits(text)

    def _repl(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        if len(digits) == 10 or (len(digits) == 11 and digits.startswith("0")) or (len(digits) == 12 and digits.startswith("91")):
            return "[PHONE]"
        return match.group(0)

    return _DIGIT_PHONE_SPAN_RE.sub(_repl, norm)


def _mask_spelled_digit_sequences(text: str) -> str:
    """Mask spelled-out digit sequences (>= 6 digits) in en, hinglish, hi, and ta."""
    tokens = list(_SPELLED_TOKEN_RE.finditer(text))
    if not tokens:
        return text

    spans_to_mask: list[tuple[int, int]] = []
    i = 0
    while i < len(tokens):
        j = i
        digit_count = 0
        pending_mult = 1
        while j < len(tokens):
            if j > i:
                between = text[tokens[j - 1].end() : tokens[j].start()]
                if not re.fullmatch(r"[\s,;.\-()]*", between):
                    break
            tok = tokens[j].group(0).lower().strip(".,;:-()।!?")
            if tok in _MULTIPLIER_WORDS:
                pending_mult = _MULTIPLIER_WORDS[tok]
                j += 1
                continue
            if tok in _DIGIT_WORDS:
                digit_count += pending_mult
                pending_mult = 1
                j += 1
                continue
            break

        if digit_count >= 6:
            spans_to_mask.append((tokens[i].start(), tokens[j - 1].end()))
            i = j
        else:
            i += 1

    if not spans_to_mask:
        return text
    out: list[str] = []
    last = 0
    for start, end in spans_to_mask:
        out.append(text[last:start])
        out.append("[PHONE]")
        last = end
    out.append(text[last:])
    return "".join(out)


def normalize_digits(text: str) -> str:
    """Convert Unicode/Indian-script decimal digits (Devanagari, Tamil, etc.) to ASCII 0-9."""
    if not text:
        return text
    out: list[str] = []
    for ch in text:
        if ch.isdigit() and not ("0" <= ch <= "9"):
            try:
                out.append(str(unicodedata.digit(ch)))
                continue
            except ValueError:
                pass
        out.append(ch)
    return "".join(out)


def normalize_phone(phone: str) -> str:
    """Normalize an Indian phone number (including Indian-script digits) to 10 digits."""
    ascii_phone = normalize_digits(phone or "")
    digits = re.sub(r"\D", "", ascii_phone)
    if len(digits) > 10 and digits.startswith("91"):
        digits = digits[-10:]
    elif len(digits) > 10 and digits.startswith("0"):
        digits = digits[-10:]
    return digits


def hash_phone(phone: str) -> str:
    """Return a deterministic one-way SHA-256 hash of a normalized phone number."""
    normalized = normalize_phone(phone)
    if not normalized:
        raise ValueError("phone must contain digits")
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


class PIIMasker:
    """Masks customer phone numbers, names, and addresses before LLM calls or logs."""

    def __init__(
        self,
        *,
        name: str | None = None,
        phone: str | None = None,
        address_parts: Iterable[str | None] = (),
    ) -> None:
        self._names: list[str] = []
        if isinstance(name, str) and name.strip():
            full = name.strip()
            self._names.append(full)
            for token in re.split(r"\s+", full):
                if len(token) >= 3:
                    self._names.append(token)
        self._names = sorted(set(self._names), key=len, reverse=True)

        self._phones: list[str] = []
        if isinstance(phone, str) and phone.strip():
            self._phones.append(phone.strip())
            norm = normalize_phone(phone)
            if norm:
                self._phones.append(norm)
        self._phones = sorted(set(self._phones), key=len, reverse=True)

        self._addresses: list[str] = []
        for part in address_parts:
            if isinstance(part, str) and part.strip():
                cleaned = part.strip()
                self._addresses.append(cleaned)
                for chunk in re.split(r"[,;/]+", cleaned):
                    c = chunk.strip()
                    if len(c) >= 4:
                        self._addresses.append(c)
        self._addresses = sorted(set(self._addresses), key=len, reverse=True)

    def mask(self, text: str) -> str:
        """Replace phone numbers, names, and addresses in any script with placeholders."""
        if not text:
            return text
        masked = text

        for ph in self._phones:
            if ph:
                masked = masked.replace(ph, "[PHONE]")
        # Detect phones with spaces/hyphens/dots/brackets in any digit script, plus spelled-out digits
        masked = _mask_digit_phones(masked)
        masked = _mask_spelled_digit_sequences(masked)

        for addr in self._addresses:
            if addr:
                masked = re.sub(re.escape(addr), "[ADDRESS]", masked, flags=re.IGNORECASE)

        for nm in self._names:
            if nm:
                masked = re.sub(re.escape(nm), "[NAME]", masked, flags=re.IGNORECASE)

        masked = _PINCODE_RE.sub("[PINCODE]", normalize_digits(masked) if _PINCODE_RE.search(normalize_digits(masked)) else masked)
        return masked

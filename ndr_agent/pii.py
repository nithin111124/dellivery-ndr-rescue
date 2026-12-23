"""PII masking and one-way phone hashing for safe LLM calls and logging."""

from __future__ import annotations

import hashlib
import re
from typing import Iterable
import unicodedata

_PHONE_RE = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{9}(?!\d)|(?<!\d)\d{10}(?!\d)")
_PINCODE_RE = re.compile(r"(?<!\d)\d{6}(?!\d)")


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
        # Also detect phones written with Indian-script digits
        norm_digits_text = normalize_digits(masked)
        if _PHONE_RE.search(norm_digits_text):
            masked = _PHONE_RE.sub("[PHONE]", norm_digits_text)

        for addr in self._addresses:
            if addr:
                masked = re.sub(re.escape(addr), "[ADDRESS]", masked, flags=re.IGNORECASE)

        for nm in self._names:
            if nm:
                masked = re.sub(re.escape(nm), "[NAME]", masked, flags=re.IGNORECASE)

        masked = _PINCODE_RE.sub("[PINCODE]", normalize_digits(masked) if _PINCODE_RE.search(normalize_digits(masked)) else masked)
        return masked

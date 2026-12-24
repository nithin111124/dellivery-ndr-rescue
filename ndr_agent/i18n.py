"""Language detection and sticky language switching for en, hi, hinglish, ta."""

from __future__ import annotations

import re

SUPPORTED_LANGUAGES = frozenset({"en", "hi", "hinglish", "ta"})

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")

# Bare neutral tokens that must NEVER switch the conversation language
_NEUTRAL_RE = re.compile(
    r"^\s*(?:ok|okay|yes|yeah|yep|yup|sure|no|stop|confirm|confirmed|thanks|thank\s+you|[0-9\u0966-\u096F\u0BE6-\u0BEF\s.,!?-]+)\s*$",
    re.IGNORECASE,
)

# Common Roman-Hindi (Hinglish) words
_HINGLISH_WORDS = frozenset(
    {
        "haan", "han", "ji", "nahi", "nahin", "mat", "kal", "parso", "aaj",
        "subah", "shaam", "sham", "dopahar", "dopehar", "raat",
        "bhaiya", "bhai", "paas", "pas", "samne", "saamne", "peeche",
        "galat", "sahi", "theek", "thik", "chahiye", "chaiye",
        "kya", "kyun", "kyu", "kab", "kahan", "kaun", "kaise",
        "mein", "ko", "ka", "ki", "ke", "se", "pe", "par", "hai", "hain", "ho", "tha", "thi",
        "karo", "kar", "kijiye", "bhejo", "bhej", "aao", "aana", "aaiye", "ghar",
        "pagal", "bekar", "bakwas", "ruko", "band", "do", "de", "lena", "dena",
        "mera", "meri", "mere", "hum", "main", "tum", "aap", "lekin", "magar", "aur",
        "nakad", "paise", "paisa", "online", "batao", "bataye", "jeeta",
    }
)

# English loanwords commonly used inside Hinglish/Hindi/Tamil messages
_LOANWORDS = frozenset(
    {
        "address", "delivery", "cod", "pincode", "pin", "landmark", "slot",
        "morning", "mrng", "afternoon", "aftn", "evening", "evng", "eve", "cancel", "order", "parcel",
        "packet", "shipment", "prepaid", "online", "payment", "link",
        "refund", "discount", "flat", "sector", "road", "street", "near",
        "ok", "okay", "yes", "no", "stop", "please", "pls", "sorry",
    }
)


def normalize_preferred_language(lang: str | None) -> str:
    """Normalize NDR preferred_language to a supported code, defaulting to 'en'."""
    if not isinstance(lang, str):
        return "en"
    cleaned = lang.strip().lower()
    if cleaned in SUPPORTED_LANGUAGES:
        return cleaned
    if cleaned.startswith("hi"):
        return "hi"
    if cleaned.startswith("ta"):
        return "ta"
    return "en"


def detect_language_update(text: str, current_lang: str) -> str:
    """Follow customer's language only on a clear signal; never switch on bare 'ok'/'STOP'/loanwords."""
    if not text or not text.strip():
        return current_lang
    if _NEUTRAL_RE.match(text):
        return current_lang

    # 1. Script detection (strongest signal)
    if len(_DEVANAGARI_RE.findall(text)) >= 2:
        return "hi"
    if len(_TAMIL_RE.findall(text)) >= 2:
        return "ta"

    # 2. Roman script analysis
    tokens = re.findall(r"[a-zA-Z]+", text.lower())
    if not tokens:
        return current_lang

    hinglish_hits = sum(1 for t in tokens if t in _HINGLISH_WORDS)
    if hinglish_hits >= 1:
        return "hinglish"

    # Switch to English only on a clear English signal (non-loanword English words >= 2)
    non_loan_en = [t for t in tokens if t not in _LOANWORDS]
    if current_lang != "en" and len(non_loan_en) >= 3:
        return "en"

    return current_lang

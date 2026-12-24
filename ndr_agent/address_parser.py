"""General rule-based multilingual Indian address parser (runs locally without LLM)."""

from __future__ import annotations

from dataclasses import dataclass
import re

from .pii import normalize_digits

_PINCODE_LABEL_RE = re.compile(
    r"(?i)(?:\b(?:pin\s*code|pincode|pin|zip)\b|पिन\s*कोड|पिनकोड|பின்\s*கோடு|பின்கோடு)\s*[:=-]?\s*(\d{4,7})"
)
_PINCODE_TAIL_RE = re.compile(r"(?:^|[\s,;.-])(\d{5,6})\s*[.।!]?\s*$")
_PINCODE_ANY_RE = re.compile(r"\b(\d{5,6})\b")

_LANDMARK_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:landmark|near(?:by)?|opp(?:osite)?(?:\s+to)?|behind|beside|next\s+to|in\s+front\s+of)\b\s*[:=-]?\s*([^,;।\n]+)"
    r"|([^,;।\n]+?)\s+(?:के\s+पास|के\s+सामने|के\s+पीछे|के\s+बगल\s+में|ke\s+paas|ke\s+pas|ke\s+samne|ke\s+saamne|ke\s+peeche)"
    r"|([^,;।\n]+?)\s+(?:அருகில்|அருகே|எதிரில்|பக்கத்தில்)"
    r"|(?:लैंडमार्क|अடையாளம்|அடையாளம்)\s*[:=-]?\s*([^,;।\n]+)"
    r")"
)

_PREFIX_RE = re.compile(
    r"(?i)^(?:"
    r"(?:the\s+)?(?:new|correct(?:ed)?|full|updated)?\s*address\s*(?:is|should\s+be|galat\s+hai)?\s*[:.-]?\s*"
    r"|house\s*(?:no|number)?\s*(?:is\s+missing)?\s*[.:,-]?\s*"
    r"|(?:मेरा\s+|नया\s+|सही\s+)?पता\s*(?:गलत\s+है|यह\s+है|है)?\s*[:।.-]?\s*"
    r"|(?:என்\s+|புதிய\s+|சரியான\s+)?முகவரி\s*(?:தவறு|இதுதான்)?\s*[:.-]?\s*"
    r"|address\s+galat\s+hai\s*[.:,-]?\s*"
    r"|it\s+is\s+"
    r"|please\s+(?:update|deliver\s+to)\s+"
    r")+"
)

_ADDRESS_HINT_RE = re.compile(
    r"(?i)\b(?:flat|house|plot|sector|lane|street|road|rd|apartments?|apt|tower|building|bldg|wing|floor|room|"
    r"nagar|colony|nivas|niwas|vihar|enclave|marg|chowk|bazaar|bazar|cross|phase|block|society|residency|complex|"
    r"heights|villa|chawl|gali|mohalla|gaon|village|office|shop|dukaan|dukan|store|showroom|mall|hospital|school|"
    r"temple|mandir|masjid|station|metro|gate|pillar|pincode|pin\s*code|landmark|near(?:by)?|behind|opp(?:osite)?|"
    r"beside|in\s+front\s+of|ke\s+paas|ke\s+pas|ke\s+samne|ke\s+saamne|ke\s+peeche|ke\s+piche|ke\s+bagal)\b"
    r"|पता|मकान|फ्लैट|गली|सेक्टर|पिन\s*कोड|पिनकोड|लैंडमार्क|कॉलोनी|नगर|निवास|विहार|मार्ग|चौक|दुकान|ऑफिस|दफ्तर|भवन|मंजिल|गाँव|गांव|मोहल्ला|के\s+पास|के\s+सामने|के\s+पीछे|के\s+बगल"
    r"|முகவரி|வீடு|தெரு|பின்\s*கோடு|பின்கோடு|அடையாளம்|காலனி|நகர்|நிவாஸ்|சாலை|அலுவலகம்|கடை|அருகில்|அருகே|எதிரில்|பின்னால்|பக்கத்தில்"
)


@dataclass(frozen=True)
class ParsedAddress:
    line1: str | None = None
    landmark: str | None = None
    pincode: str | None = None


def extract_pincode_candidate(text: str) -> str | None:
    """Extract a 4-7 digit pincode candidate (normalizing Indian-script digits)."""
    if not text:
        return None
    norm = normalize_digits(text)
    m = _PINCODE_LABEL_RE.search(norm)
    if m:
        return m.group(1)
    m = _PINCODE_TAIL_RE.search(norm)
    if m:
        return m.group(1)
    m = _PINCODE_ANY_RE.search(norm)
    if m:
        return m.group(1)
    return None


def looks_like_pincode_correction(text: str) -> bool:
    """True when a short message is mainly providing a corrected pincode."""
    cleaned = normalize_digits(text.strip())
    if not cleaned:
        return False
    pin = extract_pincode_candidate(cleaned)
    if not pin:
        return False
    return len(cleaned) <= 45 and not _LANDMARK_RE.search(cleaned)


def looks_like_address(text: str) -> bool:
    """True if text appears to contain an address in any script (never send to LLM)."""
    if not text or not text.strip():
        return False
    norm = normalize_digits(text.strip())
    words = re.findall(r"\S+", norm)
    if _ADDRESS_HINT_RE.search(norm) and (any(ch.isdigit() for ch in norm) or "," in norm or len(words) >= 3):
        return True
    if re.search(r"(?<!\d)\d{6}(?!\d)", norm) and len(words) >= 2:
        return True
    parsed = parse_address_fields(norm)
    return sum(1 for x in (parsed.line1, parsed.landmark, parsed.pincode) if x) >= 2


def parse_address_fields(text: str) -> ParsedAddress:
    """Extract line1, landmark, and pincode from a multilingual address message."""
    if not text or not text.strip():
        return ParsedAddress()

    working = normalize_digits(text.strip())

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

    # 2. Extract landmark (supports English, Hinglish postposition, Hindi, Tamil)
    landmark: str | None = None
    m_lm = _LANDMARK_RE.search(working)
    if m_lm:
        raw_lm = next((g for g in m_lm.groups() if g is not None), "")
        # If postposition matched a leading phrase after comma, take the last comma-chunk
        if m_lm.group(2) or m_lm.group(3):
            chunks = [c.strip() for c in raw_lm.split(",") if c.strip()]
            landmark = chunks[-1] if chunks else raw_lm.strip()
            # Only remove the landmark chunk, keep earlier line1 chunks!
            if len(chunks) > 1:
                kept = ", ".join(chunks[:-1])
                working = working[: m_lm.start()] + " " + kept + " " + working[m_lm.end() :]
            else:
                working = working[: m_lm.start()] + " " + working[m_lm.end() :]
        else:
            landmark = raw_lm.strip(" ,.;:-।")
            working = working[: m_lm.start()] + " " + working[m_lm.end() :]

    # 3. Clean remaining text for line1
    working = re.sub(r"\s+", " ", working).strip(" ,.;:-।")
    for _ in range(3):
        updated = _PREFIX_RE.sub("", working).strip(" ,.;:-।")
        if updated == working:
            break
        working = updated

    line1: str | None = None
    if len(working) >= 4 and (any(ch.isdigit() for ch in working) or "," in working or _ADDRESS_HINT_RE.search(working)):
        line1 = working

    return ParsedAddress(
        line1=line1 or None,
        landmark=(landmark.strip(" ,.;:-।") if landmark else None) or None,
        pincode=pincode or None,
    )

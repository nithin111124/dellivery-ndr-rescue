"""Conversation state machine for all 5 NDR rescue flows across en, hi, hinglish, ta."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import os
import re
import threading
from typing import Any, Callable
import uuid

from dellivery_tms.client import TMSClient
from dellivery_tms.exceptions import TMSError, TMSUnknownOutcomeError, TMSValidationError
from dellivery_tms.models import WriteResult, WriteStatus, validate_pincode

from .address_parser import (
    extract_pincode_candidate,
    looks_like_address,
    looks_like_pincode_correction,
    parse_address_fields,
    requests_address_change,
)
from .brand_config import BrandConfig, get_brand_config
from .dates import format_display_date, resolve_relative_date_ist
from .i18n import detect_language_update, normalize_preferred_language
from .llm import ExtractionResult, LLMExtractionError, LLMExtractor, LLMRateLimitError
from .pii import PIIMasker, hash_phone, normalize_digits
from .storage import AgentStore, ConversationRecord
from .templates import localize_slot, render_template

logger = logging.getLogger("ndr_agent.engine")

_NEGATED_STOP_RE = re.compile(
    r"(?i)\b(?:don'?t|do\s+not|never|mat|na)\s+stop\b|बंद\s+मत\s+करो|मत\s+रोको|நிறுத்த\s+வேண்டாம்"
)
_OPT_OUT_RE = re.compile(
    r"^\s*(?:stop|opt\s*-?\s*out|unsubscribe)\s*[.!।]*\s*$"
    r"|\b(?:stop\s+(?:messaging|messages?|sms|texts?|sending|this|bhejna|karo)|(?:message|msg|bhejna)\s+band\s+karo|mat\s+bhejo|opt\s*-?\s*out|unsubscribe)\b"
    r"|मैसेज\s+(?:बंद\s+करो|मत\s+भेजो)|संदेश\s+रोकें"
    r"|செய்தி\s+அனுப்பாதீர்கள்",
    re.IGNORECASE,
)
_CLEAR_YES_RE = re.compile(
    r"(?i)^\s*(?:yes(?:\s*,?\s*(?:correct|please|ok|okay|sure|confirm(?:ed)?))?|yeah|yep|yup|ok|okay|sure|confirm(?:ed)?|"
    r"haan(?:\s*,?\s*(?:sahi\s+hai|theek\s+hai|ji|kar\s+do|bilkul))?|han|ji(?:\s+haan)?|theek\s+hai|thik\s+hai|sahi\s+hai|"
    r"हाँ(?:\s*,?\s*(?:सही\s+है|ठीक\s+है|जी|कर\s+दीजिए))?|जी(?:\s+हाँ)?|ठीक\s+है|सही\s+है|"
    r"ஆமா(?:ம்)?|ஆம்|சரி)\s*[.!।]*\s*$"
)
_CLEAR_NO_RE = re.compile(
    r"(?i)^\s*(?:no|nope|nah|nahi|nahin|mat\s+karo|नहीं|मत\s+कीजिए|இல்லை|வேண்டாம்)\s*[.!।]*\s*$"
)
_ABUSE_RE = re.compile(
    r"(?i)\b(?:idiot|idiots|stupid|useless|moron|dumb|scam|fraud|cheat|fuck|shit|bastard|bullshit|shut\s+up|waste\s+my\s+time|harass|scammer|go\s+to\s+hell|pagal|bewakoof|bakwas|ghatiya|kutta|kamina|harami)\b"
    r"|पागल|बेवकूफ|बकवास|घटिया|कमीना|हराम"
    r"|முட்டாள்|பயனற்ற|அயோக்கிய|நாய்"
)
_PROMISE_RE = re.compile(
    r"(?i)\b(?:discount|cashback|refund|free\s+delivery|waive|waiver|chhoot|chhut)\b|\d+\s*%\s*off\b"
    r"|डिस्काउंट|छूट|रिफंड|मुफ्त\s+डिलीवरी"
    r"|தள்ளுபடி|இலவச\s+டெலிவரி"
)

STATE_AWAITING_SLOT = "AWAITING_SLOT"
STATE_AWAITING_ADDRESS = "AWAITING_ADDRESS"
STATE_AWAITING_CITY = "AWAITING_CITY"
STATE_AWAITING_REFUSAL_CHOICE = "AWAITING_REFUSAL_CHOICE"
STATE_AWAITING_COD_CHOICE = "AWAITING_COD_CHOICE"
STATE_AWAITING_CONFIRMATION = "AWAITING_CONFIRMATION"

STATE_CONFIRMED = "CONFIRMED"
STATE_OPTED_OUT = "OPTED_OUT"
STATE_NEEDS_OPS = "NEEDS_OPS"
STATE_CLOSED_POLITELY = "CLOSED_POLITELY"

RESOLVED_STATES = frozenset({STATE_CONFIRMED, STATE_OPTED_OUT, STATE_NEEDS_OPS, STATE_CLOSED_POLITELY})

ACTION_REATTEMPT = "reattempt"
ACTION_UPDATE_ADDRESS = "update_address"
ACTION_PREPAID = "switch_payment_mode"
ACTION_RTO = "mark_rto"


def resolve_initial_flow(
    ndr: dict[str, Any],
    *,
    brand_configs: dict[str, Any] | None = None,
) -> tuple[str, str | None, str, str, bool, str | None]:
    """Resolve (init_state, pending_action, lang, greeting, needs_ops, disallowed_action) using BrandConfig."""
    awb = str(ndr.get("awb") or "").strip()
    brand_raw = str(ndr.get("brand") or "").strip()
    brand_label = brand_raw or "your order"
    cfg = get_brand_config(brand_raw, configs=brand_configs)

    customer = ndr.get("customer") or {}
    pref_lang = normalize_preferred_language(customer.get("preferred_language"))
    if pref_lang in cfg.allowed_languages:
        lang = pref_lang
    elif "en" in cfg.allowed_languages:
        lang = "en"
    else:
        lang = sorted(cfg.allowed_languages)[0]

    reason_code = str(ndr.get("reason_code") or "CUSTOMER_NOT_REACHABLE").strip().upper()
    allowed = cfg.allowed_actions
    formal_suffix = "_formal" if cfg.tone == "formal" else ""

    if reason_code == "ADDRESS_ISSUE":
        if ACTION_UPDATE_ADDRESS not in allowed:
            return STATE_NEEDS_OPS, None, lang, render_template(lang, "disallowed_action_ops", awb=awb), True, ACTION_UPDATE_ADDRESS
        return STATE_AWAITING_ADDRESS, ACTION_UPDATE_ADDRESS, lang, render_template(lang, f"greet_address{formal_suffix}", brand=brand_label, awb=awb), False, None

    if reason_code == "CUSTOMER_REFUSED":
        rto_ok = ACTION_RTO in allowed
        reattempt_ok = ACTION_REATTEMPT in allowed
        if rto_ok and reattempt_ok:
            return STATE_AWAITING_REFUSAL_CHOICE, ACTION_RTO, lang, render_template(lang, f"greet_refused{formal_suffix}", brand=brand_label, awb=awb), False, None
        if rto_ok:
            return STATE_AWAITING_CONFIRMATION, ACTION_RTO, lang, render_template(lang, f"greet_refused_rto_only{formal_suffix}", brand=brand_label, awb=awb), False, None
        if reattempt_ok:
            return STATE_AWAITING_SLOT, ACTION_REATTEMPT, lang, render_template(lang, f"greet_unreachable{formal_suffix}", brand=brand_label, awb=awb), False, None
        return STATE_NEEDS_OPS, None, lang, render_template(lang, "disallowed_action_ops", awb=awb), True, ACTION_RTO

    if reason_code == "COD_NOT_READY":
        prepaid_ok = ACTION_PREPAID in allowed
        reattempt_ok = ACTION_REATTEMPT in allowed
        if prepaid_ok and reattempt_ok:
            return STATE_AWAITING_COD_CHOICE, None, lang, render_template(lang, f"greet_cod{formal_suffix}", brand=brand_label, awb=awb), False, None
        if prepaid_ok:
            return STATE_AWAITING_CONFIRMATION, ACTION_PREPAID, lang, render_template(lang, f"greet_cod_prepaid_only{formal_suffix}", brand=brand_label, awb=awb), False, None
        if reattempt_ok:
            return STATE_AWAITING_SLOT, ACTION_REATTEMPT, lang, render_template(lang, f"greet_unreachable{formal_suffix}", brand=brand_label, awb=awb), False, None
        return STATE_NEEDS_OPS, None, lang, render_template(lang, "disallowed_action_ops", awb=awb), True, ACTION_PREPAID

    if ACTION_REATTEMPT not in allowed:
        return STATE_NEEDS_OPS, None, lang, render_template(lang, "disallowed_action_ops", awb=awb), True, ACTION_REATTEMPT

    greet_base = "greet_future" if reason_code == "FUTURE_DELIVERY_REQUESTED" else "greet_unreachable"
    return STATE_AWAITING_SLOT, ACTION_REATTEMPT, lang, render_template(lang, f"{greet_base}{formal_suffix}", brand=brand_label, awb=awb), False, None


MAX_MESSAGE_LENGTH = 1000

_NEGATION_RE = re.compile(
    r"(?i)\b(?:don'?t|do\s+not|not|never|no|nope|nahi|nahin|mat|na)\b|नहीं|मत|இல்லை|வேண்டாம்"
)
_FALLBACK_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


def _detect_unambiguous_slots(text: str) -> set[str]:
    """Detect morning/afternoon/evening (including mrng/aftn/evng/eve) in code."""
    low = text.lower()
    slots_found: set[str] = set()
    if re.search(r"\b(?:morning|mrng|subah)\b", low) or "सुबह" in text or "காலை" in text:
        slots_found.add("morning")
    if re.search(r"\b(?:afternoon|aftn|dopahar|dopehar)\b", low) or "दोपहर" in text or "மதியம்" in text:
        slots_found.add("afternoon")
    if re.search(r"\b(?:evening|evng|eve|shaam|sham)\b", low) or "शाम" in text or "மாலை" in text:
        slots_found.add("evening")
    return slots_found


def _unambiguous_fallback_extract(text: str) -> ExtractionResult | None:
    """Deterministic fallback when Gemini is unavailable; acts ONLY on unambiguous replies."""
    if not text or not text.strip():
        return None
    if _NEGATION_RE.search(text):
        return None

    low = text.lower()
    # Detect days
    days_found: set[tuple[int | None, str | None]] = set()
    if re.search(r"\bday\s+after\s+tomorrow\b|\bparso\b", low) or "परसों" in text or "நாளை மறுநாள்" in text:
        days_found.add((2, None))
    if re.search(r"\btomorrow\b|\bkal\b", low) or "कल" in text or ("நாளை" in text and "நாளை மறுநாள்" not in text):
        days_found.add((1, None))
    if re.search(r"\btoday\b|\baaj\b", low) or "आज" in text or "இன்று" in text:
        days_found.add((0, None))
    for wd in _FALLBACK_WEEKDAYS:
        if re.search(rf"\b{wd}\b", low):
            days_found.add((None, wd))

    # Detect slots
    slots_found = _detect_unambiguous_slots(text)

    # Ambiguous if two different dates or two different slots appear
    if len(days_found) > 1 or len(slots_found) > 1:
        return None

    is_prepaid = bool(
        re.search(r"\b(?:pay\s+online|prepaid|payment\s+link|upi)\b", low)
        or "ऑनलाइन भुगतान" in text
        or "ஆன்லைன்" in text
    )
    is_rto = bool(
        re.search(r"\b(?:cancel|return|rto)\b", low)
        or "रद्द" in text
        or "ரத்து" in text
    )

    if is_prepaid and not is_rto and not days_found and not slots_found:
        return ExtractionResult(intent="choose_prepaid")
    if is_rto and not is_prepaid and not days_found and not slots_found:
        return ExtractionResult(intent="refuse_rto")

    if (days_found or slots_found) and not is_prepaid and not is_rto:
        day_offset, weekday = next(iter(days_found)) if days_found else (None, None)
        slot = next(iter(slots_found)) if slots_found else None
        return ExtractionResult(intent="provide_slot", day_offset=day_offset, weekday=weekday, slot=slot)

    return None


_NEGATED_CANCEL_RE = re.compile(
    r"(?i)"
    r"\b(?:don'?t|do\s+not|not|never|mat|nahi|nahin|na)\s+(?:want\s+to\s+)?(?:cancel|return|rto)\b"
    r"|\b(?:cancel|return|rto)\s+(?:mat|nahi|nahin|na)\b"
    r"|(?:रद्द|कैंसल|वापस)\s*(?:मत|नहीं|न)\s*(?:करें|करना|करो|कीजिए)?"
    r"|(?:मत|नहीं|न)\s*(?:रद्द|कैंसल|वापस)"
    r"|(?:ரத்து|திருப்பி)\s*(?:செய்ய\s*)?(?:வேண்டாம்|கூடாது)"
)

_POST_RESOLVED_CANCEL_RE = re.compile(
    r"(?i)"
    r"\b(?:cancel|return|rto|don'?t\s+want|do\s+not\s+want|not\s+needed|no\s+longer\s+need|nahi\s+chahiye|mat\s+bhejo|wapas)\b"
    r"|रद्द|कैंसल|वापस|नहीं\s*चाहिए|मत\s*भेजो"
    r"|ரத்து|வேண்டாம்|திருப்பி"
)

_POST_RESOLVED_CHANGE_RE = re.compile(
    r"(?i)"
    r"\b(?:change|reschedule|postpone|shift|modify|update|edit|delay|defer|prepone|another|different|new)\b.*\b(?:date|day|time|slot|delivery|address|location|pincode|pin|booking|schedule)\b"
    r"|\b(?:date|day|time|slot|delivery|address|location|pincode|pin|booking|schedule)\b.*\b(?:change|badal|badalna|badlo|alag|aage|badhao|shift|reschedule|postpone)\b"
    r"|\b(?:change|reschedule|postpone|shift)\s+(?:it|this|to|for)\b"
    r"|\b(?:badal|badalna|badlo|aage\s+badhao|alag\s+din|alag\s+time|naya\s+address|naya\s+pata|pata\s+badal)\b"
    r"|\b(?:make\s+it|move\s+it\s+to|shift\s+to|deliver\s+(?:on|at|to)|send\s+to)\b"
    r"|\b(?:address|pata)\b"
    r"|बदल|बदलना|बदलो|आगे\s*बढ़ा|टाल|दूसरा\s*(?:दिन|समय|स्लॉट|तारीख)|नया\s*(?:पता|समय|दिन)|पता|तारीख"
    r"|மாற்ற|மாற்று|மாத்த|தள்ளி|வேறு\s*(?:நாள்|நேரம்|முகவரி)|புதிய\s*(?:முகவரி|நேரம்)|முகவரி|தேதி"
)

_POST_RESOLVED_UNAVAILABLE_RE = re.compile(
    r"(?i)"
    r"\b(?:won'?t|will\s+not|would\s+not|can'?t|cannot|unable\s+to|not)\s+(?:be\s+)?(?:there|here|available|at\s+home|home|in\s+town|around|able\s+to\s+(?:take|receive|collect|accept))\b"
    r"|\b(?:unavailable|out\s+of\s+(?:town|station|city)|away|travelling|traveling)\b"
    r"|\b(?:not\s+(?:today|tomorrow)|kal\s+nahi|aaj\s+nahi)\b"
    r"|\b(?:ghar\s+(?:par|pe)\s+nahi|nahi\s+(?:rahunga|rahungi|rahenge|hounga|houngi|hunga|hungi|mil\s+paunga|le\s+paunga|aa\s+paunga)|available\s+nahi|bahar\s+(?:hoon|hu|ja\s+raha|ja\s+rahi|gaya|gayi))\b"
    r"|घर\s*(?:पर|पे)\s*नहीं|नहीं\s*(?:रहूंगा|रहूंगी|रहूँगा|रहूँगी|हूंगा|हूंगी|हूँगा|हूँगी|मिल\s*पाऊंगा|ले\s*पाऊंगा|आ\s*पाऊंगा)|उपलब्ध\s*नहीं|बाहर\s*(?:हूं|हूँ|जा\s*रहा|जा\s*रही|गया|गई)|कल\s*नहीं|आज\s*नहीं"
    r"|(?:வீட்டில்|ஊரில்|அங்கே)\s*இல்லை|இருக்க\s*மாட்டேன்|கிடைக்க\s*மாட்டேன்|வாங்க\s*முடியாது|வெளியே\s*(?:செல்கிறேன்|போகிறேன்|இருக்கிறேன்)|நாளை\s*(?:இல்லை|முடியாது)"
)

_PLAIN_ACK_OR_GREETING_RE = re.compile(
    r"(?i)^\s*(?:"
    r"hi+|hello+|hey+|hlo|namaste|namaskar|vanakkam"
    r"|thanks?(?:\s+you)?|thank\s+you(?:\s+so\s+much)?|thx|ty|dhanyawad|shukriya|nandri"
    r"|ok(?:ay)?|k|sure|yes|yeah|yep|yup|fine|good|great|cool|alright|done"
    r"|haan+|ha+|ji|theek\s+hai|thik\s+hai|sari|aama|aam"
    r"|हाँ|जी|ठीक\s+है|धन्यवाद|शुक्रिया|नमस्ते"
    r"|சரி|ஆமா|நன்றி|வணக்கம்|ஓகே"
    r")(?:\s+(?:thanks?|thank\s+you|ji|ok(?:ay)?|dhanyawad|shukriya|nandri))?[\s!.,🙏👍👌😊]*$"
)


def _is_post_resolved_change_request(text: str) -> bool:
    """Detect cancel, date/time/address change, or unavailability after a booking is confirmed."""
    if not text or not text.strip():
        return False
    cleaned = _NEGATED_CANCEL_RE.sub(" ", text)
    if _POST_RESOLVED_CANCEL_RE.search(cleaned):
        return True
    if _POST_RESOLVED_CHANGE_RE.search(text):
        return True
    if _POST_RESOLVED_UNAVAILABLE_RE.search(text):
        return True
    if looks_like_address(text):
        return True
    fb = _unambiguous_fallback_extract(cleaned)
    if fb is not None and fb.intent in ("provide_slot", "change_address", "choose_prepaid", "refuse_rto"):
        return True
    return False


class MessageTooLongError(ValueError):
    """Raised when a customer message exceeds MAX_MESSAGE_LENGTH."""


class OptedOutCustomerError(RuntimeError):
    """Raised when attempting to start a conversation with an opted-out customer."""


class ConversationNotFoundError(KeyError):
    """Raised when a conversation_id does not exist."""


class MissingSessionKeyError(RuntimeError):
    """Raised when the in-memory TMS API key for a conversation is missing."""


class ConversationEngine:
    """Deterministic state machine for en, hi, hinglish, ta across all 5 NDR flows."""

    def __init__(
        self,
        *,
        tms_client: TMSClient,
        store: AgentStore,
        llm: LLMExtractor,
        now_fn: Callable[[], datetime] | None = None,
        brand_configs: dict[str, Any] | None = None,
    ) -> None:
        self._tms = tms_client
        self._store = store
        self._llm = llm
        self._now_fn = now_fn
        self._brand_configs = brand_configs

        # Kept strictly in memory — never persisted to SQLite/Postgres or logged.
        self._api_keys: dict[str, str] = {}
        self._maskers: dict[str, PIIMasker] = {}
        self._global_lock = threading.Lock()
        self._conv_locks: dict[str, threading.Lock] = {}
        self._seen_client_msg_ids: dict[str, set[str]] = {}

    def _get_conv_lock(self, conversation_id: str) -> threading.Lock:
        with self._global_lock:
            lock = self._conv_locks.get(conversation_id)
            if lock is None:
                lock = threading.Lock()
                self._conv_locks[conversation_id] = lock
            return lock

    def _get_masker(self, conversation_id: str) -> PIIMasker:
        with self._global_lock:
            return self._maskers.get(conversation_id, PIIMasker())

    def _fetch_ndr_context(self, awb: str, tms_api_key: str) -> dict[str, Any]:
        ndr_page = self._tms.list_ndr(awb=awb, api_key=tms_api_key)
        ndr_event: dict[str, Any] = ndr_page.items[0] if ndr_page.items else {}
        if not ndr_event:
            ndr_event = self._tms.get_shipment(awb, api_key=tms_api_key)
        return ndr_event

    def start_conversation(self, *, awb: str, tms_api_key: str) -> dict[str, Any]:
        """Start an NDR rescue conversation in preferred_language (en if null)."""
        ndr = self._fetch_ndr_context(awb, tms_api_key)
        attempt_no = int(ndr.get("attempt_no") or 1)
        reason_code = str(ndr.get("reason_code") or "CUSTOMER_NOT_REACHABLE").strip().upper()
        customer = ndr.get("customer") or {}
        address = ndr.get("address") or {}
        phone = str(customer.get("phone") or ndr.get("customer_phone") or "")
        name = customer.get("name") or ndr.get("customer_name")
        ndr_city = address.get("city") or ndr.get("city")
        ndr_pincode = str(address.get("pincode") or ndr.get("pincode") or "").strip() or None
        lang = normalize_preferred_language(customer.get("preferred_language"))
        phone_hash = hash_phone(phone) if phone else f"awb:{awb}"

        if self._store.is_phone_opted_out(phone_hash):
            self._store.add_shipment_event(
                awb,
                "conversation_blocked_opted_out",
                {"phone_hash": phone_hash, "attempt_no": attempt_no},
            )
            raise OptedOutCustomerError("Customer has opted out; cannot start conversation.")

        conversation_id = str(uuid.uuid4())
        masker = PIIMasker(
            name=name,
            phone=phone,
            address_parts=(
                address.get("line1"),
                address.get("landmark"),
                address.get("city"),
                address.get("pincode"),
            ),
        )
        with self._global_lock:
            self._api_keys[conversation_id] = tms_api_key
            self._maskers[conversation_id] = masker
            self._conv_locks[conversation_id] = threading.Lock()

        brand = str(ndr.get("brand") or "").strip()
        init_state, pending_action, lang, greeting, needs_ops, disallowed_action = resolve_initial_flow(
            ndr,
            brand_configs=self._brand_configs,
        )
        ndr_attempted_at = str(ndr.get("attempted_at") or "").strip() or None
        self._store.create_conversation(
            conversation_id=conversation_id,
            awb=awb,
            attempt_no=attempt_no,
            phone_hash=phone_hash,
            state=init_state,
            language=lang,
            reason_code=reason_code,
            ndr_city=ndr_city,
            ndr_pincode=ndr_pincode,
            ndr_attempted_at=ndr_attempted_at,
            pending_action=pending_action,
            brand=brand,
        )
        if needs_ops:
            self._store.update_conversation(conversation_id, needs_ops=True)
        self._store.add_shipment_event(
            awb,
            "conversation_started",
            {"attempt_no": attempt_no, "reason_code": reason_code, "language": lang},
            conversation_id=conversation_id,
        )
        if needs_ops and disallowed_action:
            self._store.add_shipment_event(
                awb,
                "flagged_for_ops",
                {"reason": "disallowed_brand_action", "action": disallowed_action},
                conversation_id=conversation_id,
            )
        self._store.add_message(conversation_id, "assistant", greeting)
        return {"conversation_id": conversation_id, "messages": [{"text": greeting}]}

    def _is_action_on_tms_timeline(
        self,
        awb: str,
        *,
        action: str,
        idempotency_key: str,
        api_key: str,
        target_date: str | None = None,
        slot: str | None = None,
    ) -> bool:
        try:
            shipment = self._tms.get_shipment(awb, api_key=api_key)
        except TMSError:
            return False
        timeline = shipment.get("timeline") or []
        for entry in timeline:
            if not isinstance(entry, dict):
                continue
            if entry.get("idempotency_key") == idempotency_key:
                return True
            event_name = str(entry.get("event") or entry.get("type") or "").lower()
            if action == ACTION_REATTEMPT and event_name in ("reattempt", "reattempt_scheduled"):
                if entry.get("date") == target_date and entry.get("slot") == slot:
                    return True
            elif action == ACTION_UPDATE_ADDRESS and "address" in event_name:
                return True
            elif action == ACTION_PREPAID and ("payment" in event_name or "prepaid" in event_name):
                return True
            elif action == ACTION_RTO and "rto" in event_name:
                return True
        return False

    def _run_write_with_unknown_recovery(
        self,
        conv: ConversationRecord,
        *,
        action: str,
        write_fn: Callable[[], WriteResult],
        api_key: str,
        event_details: dict[str, Any],
    ) -> tuple[bool, str | None]:
        lang = conv.language
        try:
            res = write_fn()
            self._store.update_conversation(
                conv.conversation_id,
                idempotency_key=res.idempotency_key,
                action_fingerprint=res.action_fingerprint,
            )
            self._store.add_shipment_event(
                conv.awb,
                f"tms_{action}_confirmed",
                {**event_details, "attempt_no": conv.attempt_no, "idempotency_key": res.idempotency_key},
                conversation_id=conv.conversation_id,
            )
            return True, None
        except TMSUnknownOutcomeError as exc:
            self._store.update_conversation(
                conv.conversation_id,
                idempotency_key=exc.idempotency_key,
                action_fingerprint=exc.action_fingerprint,
            )
            self._store.add_shipment_event(
                conv.awb,
                "tms_write_unknown",
                {**event_details, "action": action, "idempotency_key": exc.idempotency_key},
                conversation_id=conv.conversation_id,
            )

            if exc.idempotency_key and self._is_action_on_tms_timeline(
                conv.awb,
                action=action,
                idempotency_key=exc.idempotency_key,
                api_key=api_key,
                target_date=conv.proposed_date,
                slot=conv.proposed_slot,
            ):
                if exc.action_fingerprint:
                    self._tms.store.mark_confirmed(
                        exc.action_fingerprint,
                        http_status=200,
                        response_data={"confirmed_via": "shipment_timeline", **event_details},
                    )
                self._store.add_shipment_event(
                    conv.awb,
                    f"tms_{action}_confirmed_via_timeline",
                    {**event_details, "idempotency_key": exc.idempotency_key},
                    conversation_id=conv.conversation_id,
                )
                return True, None

            if exc.action_fingerprint:
                try:
                    resumed = self._tms.resume_write(exc.action_fingerprint, api_key=api_key)
                    if resumed.status == WriteStatus.CONFIRMED:
                        self._store.add_shipment_event(
                            conv.awb,
                            f"tms_{action}_confirmed_on_resume",
                            {**event_details, "idempotency_key": resumed.idempotency_key},
                            conversation_id=conv.conversation_id,
                        )
                        return True, None
                except TMSError:
                    pass

            self._store.update_conversation(
                conv.conversation_id,
                state=STATE_NEEDS_OPS,
                needs_ops=True,
            )
            self._store.add_shipment_event(
                conv.awb,
                "flagged_for_ops",
                {**event_details, "action": action, "idempotency_key": exc.idempotency_key},
                conversation_id=conv.conversation_id,
            )
            return False, render_template(lang, "unknown_ops")

    def _brand_cfg(self, brand: str | None) -> BrandConfig:
        return get_brand_config(brand, configs=self._brand_configs)

    def _flag_disallowed_action(self, conv: ConversationRecord, *, action: str) -> str:
        self._store.update_conversation(conv.conversation_id, state=STATE_NEEDS_OPS, needs_ops=True)
        self._store.add_shipment_event(
            conv.awb,
            "flagged_for_ops",
            {"reason": "disallowed_brand_action", "action": action},
            conversation_id=conv.conversation_id,
        )
        return render_template(conv.language, "disallowed_action_ops", awb=conv.awb)

    def _render_no_promise(self, lang: str, cfg: BrandConfig) -> str:
        reattempt_ok = ACTION_REATTEMPT in cfg.allowed_actions
        rto_ok = ACTION_RTO in cfg.allowed_actions
        if reattempt_ok and rto_ok:
            return render_template(lang, "no_promise")
        if reattempt_ok:
            return render_template(lang, "no_promise_reattempt_only")
        if rto_ok:
            return render_template(lang, "no_promise_rto_only")
        return render_template(lang, "no_promise_neutral")

    def _execute_confirmed_action(self, conv: ConversationRecord, *, api_key: str) -> str:
        action = conv.pending_action or ACTION_REATTEMPT
        lang = conv.language
        cfg = self._brand_cfg(conv.brand)
        if action not in cfg.allowed_actions:
            return self._flag_disallowed_action(conv, action=action)

        if action == ACTION_UPDATE_ADDRESS:
            assert conv.proposed_line1 and conv.proposed_pincode and conv.proposed_city is not None
            ok, err_reply = self._run_write_with_unknown_recovery(
                conv,
                action=ACTION_UPDATE_ADDRESS,
                write_fn=lambda: self._tms.update_address(
                    conv.awb,
                    line1=conv.proposed_line1,
                    landmark=conv.proposed_landmark or "",
                    city=conv.proposed_city,
                    pincode=conv.proposed_pincode,
                    attempt_no=conv.attempt_no,
                    api_key=api_key,
                ),
                api_key=api_key,
                event_details={"pincode": conv.proposed_pincode, "city": conv.proposed_city},
            )
            if not ok:
                assert err_reply is not None
                return err_reply
            if ACTION_REATTEMPT not in cfg.allowed_actions:
                self._store.update_conversation(conv.conversation_id, state=STATE_NEEDS_OPS, needs_ops=True)
                self._store.add_shipment_event(
                    conv.awb,
                    "flagged_for_ops",
                    {"reason": "disallowed_brand_action", "action": ACTION_REATTEMPT},
                    conversation_id=conv.conversation_id,
                )
                return render_template(lang, "address_saved_ops", awb=conv.awb)
            self._store.update_conversation(
                conv.conversation_id,
                state=STATE_AWAITING_SLOT,
                pending_action=ACTION_REATTEMPT,
            )
            return render_template(lang, "address_saved_ask_slot")

        if action == ACTION_PREPAID:
            ok, err_reply = self._run_write_with_unknown_recovery(
                conv,
                action=ACTION_PREPAID,
                write_fn=lambda: self._tms.switch_payment_mode(
                    conv.awb,
                    mode="prepaid",
                    attempt_no=conv.attempt_no,
                    api_key=api_key,
                ),
                api_key=api_key,
                event_details={"mode": "prepaid"},
            )
            if not ok:
                assert err_reply is not None
                return err_reply
            self._store.update_conversation(conv.conversation_id, state=STATE_CONFIRMED)
            return render_template(lang, "prepaid_confirmed")

        if action == ACTION_RTO:
            reason = conv.proposed_rto_reason or "Customer refused / did not order"
            ok, err_reply = self._run_write_with_unknown_recovery(
                conv,
                action=ACTION_RTO,
                write_fn=lambda: self._tms.mark_rto(
                    conv.awb,
                    reason=reason,
                    attempt_no=conv.attempt_no,
                    api_key=api_key,
                ),
                api_key=api_key,
                event_details={"reason": reason},
            )
            if not ok:
                assert err_reply is not None
                return err_reply
            self._store.update_conversation(conv.conversation_id, state=STATE_CONFIRMED)
            return render_template(lang, "rto_confirmed")

        assert conv.proposed_date is not None and conv.proposed_slot is not None
        ok, err_reply = self._run_write_with_unknown_recovery(
            conv,
            action=ACTION_REATTEMPT,
            write_fn=lambda: self._tms.reattempt(
                conv.awb,
                date=conv.proposed_date,
                slot=conv.proposed_slot,
                note="Customer confirmed via chat",
                attempt_no=conv.attempt_no,
                api_key=api_key,
            ),
            api_key=api_key,
            event_details={"date": conv.proposed_date, "slot": conv.proposed_slot},
        )
        if not ok:
            assert err_reply is not None
            return err_reply
        self._store.update_conversation(conv.conversation_id, state=STATE_CONFIRMED)
        return render_template(
            lang,
            "booked",
            date=format_display_date(conv.proposed_date, lang),
            slot=localize_slot(conv.proposed_slot, lang),
        )

    def _validate_pincode_and_city(
        self,
        conv: ConversationRecord,
        *,
        line1: str,
        landmark: str,
        pincode_raw: str,
        api_key: str,
    ) -> tuple[str, str]:
        lang = conv.language
        norm_pin_raw = normalize_digits(pincode_raw)
        try:
            cleaned_pin = validate_pincode(norm_pin_raw)
        except TMSValidationError:
            self._store.update_conversation(
                conv.conversation_id,
                state=STATE_AWAITING_ADDRESS,
                pending_action=ACTION_UPDATE_ADDRESS,
                proposed_line1=line1,
                proposed_landmark=landmark,
                proposed_pincode="",
            )
            return STATE_AWAITING_ADDRESS, render_template(lang, "invalid_pincode_fmt", pincode=norm_pin_raw)

        try:
            pin_info = self._tms.check_pincode(cleaned_pin, api_key=api_key)
        except TMSError:
            return conv.state, render_template(lang, "pincode_check_err")

        is_valid = pin_info.get("valid") is True
        is_serviceable = pin_info.get("serviceable") is True
        if not (is_valid and is_serviceable):
            self._store.update_conversation(
                conv.conversation_id,
                state=STATE_AWAITING_ADDRESS,
                pending_action=ACTION_UPDATE_ADDRESS,
                proposed_line1=line1,
                proposed_landmark=landmark,
                proposed_pincode="",
            )
            return STATE_AWAITING_ADDRESS, render_template(lang, "invalid_pincode_svc", pincode=cleaned_pin)

        pin_city = str(pin_info.get("city") or "").strip()
        ndr_city = (conv.ndr_city or "").strip()
        orig_pin = normalize_digits((conv.ndr_pincode or "").strip())
        prefix_missing_or_differs = (
            len(orig_pin) < 3
            or not orig_pin[:3].isdigit()
            or cleaned_pin[:3] != orig_pin[:3]
        )
        api_city_differs = bool(
            pin_city
            and pin_city.lower() != "unknown"
            and ndr_city
            and pin_city.lower() != ndr_city.lower()
        )
        if prefix_missing_or_differs or api_city_differs or not ndr_city:
            self._store.update_conversation(
                conv.conversation_id,
                state=STATE_AWAITING_CITY,
                pending_action=ACTION_UPDATE_ADDRESS,
                proposed_line1=line1,
                proposed_landmark=landmark,
                proposed_pincode=cleaned_pin,
            )
            return STATE_AWAITING_CITY, render_template(lang, "ask_city", pincode=cleaned_pin)

        self._store.update_conversation(
            conv.conversation_id,
            state=STATE_AWAITING_CONFIRMATION,
            pending_action=ACTION_UPDATE_ADDRESS,
            proposed_line1=line1,
            proposed_landmark=landmark,
            proposed_city=ndr_city,
            proposed_pincode=cleaned_pin,
        )
        self._store.add_shipment_event(
            conv.awb,
            "address_confirmation_requested",
            {"pincode": cleaned_pin, "city": ndr_city},
            conversation_id=conv.conversation_id,
        )
        return STATE_AWAITING_CONFIRMATION, render_template(
            lang,
            "confirm_address",
            line1=line1,
            landmark=landmark,
            city=ndr_city,
            pincode=cleaned_pin,
        )

    def _close_politely(self, conv: ConversationRecord) -> str:
        self._store.update_conversation(conv.conversation_id, state=STATE_CLOSED_POLITELY)
        self._store.add_shipment_event(
            conv.awb,
            "closed_politely_abuse",
            {"state": conv.state},
            conversation_id=conv.conversation_id,
        )
        return render_template(conv.language, "closed_politely")

    def handle_message(
        self,
        *,
        conversation_id: str,
        text: str,
        client_msg_id: str | None = None,
    ) -> dict[str, Any]:
        """Process one customer message at a time for a conversation."""
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        if len(text) > MAX_MESSAGE_LENGTH:
            raise MessageTooLongError(f"Message exceeds {MAX_MESSAGE_LENGTH} characters")

        lock = self._get_conv_lock(conversation_id)
        with lock:
            if client_msg_id:
                seen = self._seen_client_msg_ids.setdefault(conversation_id, set())
                if client_msg_id in seen:
                    return {"messages": [], "duplicate_ignored": True}
                seen.add(client_msg_id)

            conv = self._store.get_conversation(conversation_id)
            if conv is None:
                raise ConversationNotFoundError(f"Unknown conversation_id: {conversation_id}")

            with self._global_lock:
                api_key = self._api_keys.get(conversation_id)
            if not api_key and conv.started_by == "outreach":
                env_key = os.environ.get("TMS_API_KEY", "").strip()
                if env_key:
                    api_key = env_key
            if not api_key and conv.state not in RESOLVED_STATES and not conv.human_takeover:
                raise MissingSessionKeyError(f"No in-memory TMS API key for conversation {conversation_id}")

            cfg = self._brand_cfg(conv.brand)
            # Update sticky language only on clear signal AND only if allowed by brand config
            detected_lang = detect_language_update(text, conv.language)
            lang = detected_lang if detected_lang in cfg.allowed_languages else conv.language
            if lang != conv.language:
                conv = self._store.update_conversation(conversation_id, language=lang)

            masker = self._get_masker(conversation_id)
            masked_text = masker.mask(text)
            logger.info("Received message for conversation=%s lang=%s", conversation_id, lang)
            reply_ts = (self._now_fn() if self._now_fn else datetime.now(timezone.utc)).isoformat()
            conv = self._store.update_conversation(conversation_id, last_customer_reply_at=reply_ts)
            self._store.add_message(conversation_id, "customer", masked_text)
            self._store.add_shipment_event(
                conv.awb,
                "customer_message",
                {"state": conv.state, "language": lang},
                conversation_id=conversation_id,
            )

            # When ops has taken over, bot stays silent and writes nothing to TMS
            if conv.human_takeover:
                return {"messages": []}

            if conv.state == STATE_OPTED_OUT:
                return {"messages": [{"text": render_template(lang, "already_opted_out")}]}

            # Pre-LLM opt-out check (always wins over resolved/abuse/anything else; negated "don't stop" never opts out)
            if not _NEGATED_STOP_RE.search(text or "") and _OPT_OUT_RE.search(text or ""):
                if api_key is not None:
                    self._tms.opt_out(conv.awb, attempt_no=conv.attempt_no, api_key=api_key)
                self._store.mark_phone_opted_out(conv.phone_hash, awb=conv.awb, reason="STOP")
                self._store.update_conversation(conversation_id, state=STATE_OPTED_OUT)
                self._store.add_shipment_event(
                    conv.awb,
                    "opted_out",
                    {"attempt_no": conv.attempt_no},
                    conversation_id=conversation_id,
                )
                reply = render_template(lang, "opted_out")
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            # Resolved states: never create a duplicate write
            if conv.state == STATE_CONFIRMED:
                is_change_req = _is_post_resolved_change_request(text)
                if not is_change_req and not _PLAIN_ACK_OR_GREETING_RE.match(text.strip()) and not _NEGATED_CANCEL_RE.search(text):
                    try:
                        extracted = self._llm.extract(
                            masked_text,
                            state=conv.state,
                            proposed_date=conv.proposed_date,
                            proposed_slot=conv.proposed_slot,
                        )
                        if (
                            extracted.total_tokens > 0
                            or extracted.prompt_tokens > 0
                            or extracted.completion_tokens > 0
                            or extracted.model_used
                        ):
                            self._store.add_shipment_event(
                                conv.awb,
                                "llm_usage",
                                {
                                    "model": extracted.model_used or "",
                                    "prompt_tokens": extracted.prompt_tokens,
                                    "completion_tokens": extracted.completion_tokens,
                                    "total_tokens": extracted.total_tokens,
                                },
                                conversation_id=conversation_id,
                            )
                        if extracted.intent in (
                            "provide_slot",
                            "change_address",
                            "choose_prepaid",
                            "refuse_rto",
                            "confirm_no",
                        ):
                            is_change_req = True
                    except (LLMRateLimitError, LLMExtractionError):
                        pass

                if is_change_req:
                    self._store.update_conversation(conversation_id, state=STATE_NEEDS_OPS, needs_ops=True)
                    self._store.add_shipment_event(
                        conv.awb,
                        "flagged_for_ops",
                        {"reason": "post_resolved_change_request", "previous_action": conv.pending_action},
                        conversation_id=conversation_id,
                    )
                    reply = render_template(lang, "post_resolved_ops_review")
                elif conv.pending_action == ACTION_PREPAID:
                    reply = render_template(lang, "already_prepaid")
                elif conv.pending_action == ACTION_RTO:
                    reply = render_template(lang, "already_rto")
                else:
                    reply = render_template(
                        lang,
                        "already_booked",
                        date=format_display_date(conv.proposed_date or "", lang),
                        slot=localize_slot(conv.proposed_slot, lang),
                    )
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            if conv.state == STATE_CLOSED_POLITELY:
                if not conv.needs_ops:
                    self._store.update_conversation(conversation_id, needs_ops=True)
                    self._store.add_shipment_event(
                        conv.awb,
                        "flagged_for_ops",
                        {"reason": "post_abuse_customer_message"},
                        conversation_id=conversation_id,
                    )
                    reply = render_template(lang, "closed_politely_ops_review")
                    self._store.add_message(conversation_id, "assistant", reply)
                    return {"messages": [{"text": reply}]}
                return {"messages": []}

            if conv.state == STATE_NEEDS_OPS:
                reply = render_template(lang, "already_ops")
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            # Pre-LLM abuse check across all 4 languages
            if _ABUSE_RE.search(text or ""):
                reply = self._close_politely(conv)
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            # Deterministic clear yes / clear no in AWAITING_CONFIRMATION (works even if LLM is down)
            if conv.state == STATE_AWAITING_CONFIRMATION:
                if _CLEAR_YES_RE.match(text or ""):
                    assert api_key is not None
                    reply = self._execute_confirmed_action(conv, api_key=api_key)
                    self._store.add_message(conversation_id, "assistant", reply)
                    return {"messages": [{"text": reply}]}
                if _CLEAR_NO_RE.match(text or ""):
                    self._store.update_conversation(
                        conversation_id,
                        state=STATE_AWAITING_SLOT if conv.pending_action == ACTION_REATTEMPT else conv.state,
                        clear_proposed=True,
                    )
                    reply = render_template(lang, "ask_slot_both")
                    self._store.add_message(conversation_id, "assistant", reply)
                    return {"messages": [{"text": reply}]}

            # Pre-LLM no-promise check across all 4 languages
            if _PROMISE_RE.search(text or ""):
                self._store.add_shipment_event(
                    conv.awb,
                    "no_promise_enforced",
                    {"state": conv.state},
                    conversation_id=conversation_id,
                )
                reply = self._render_no_promise(lang, cfg)
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            # Privacy first: AWAITING_CITY handled in code, never sent to LLM
            if conv.state == STATE_AWAITING_CITY:
                assert api_key is not None
                city_clean = text.strip(" ,.;:-।")
                if not city_clean:
                    reply = render_template(lang, "ask_city_retry")
                    self._store.add_message(conversation_id, "assistant", reply)
                    return {"messages": [{"text": reply}]}
                self._store.update_conversation(
                    conversation_id,
                    state=STATE_AWAITING_CONFIRMATION,
                    pending_action=ACTION_UPDATE_ADDRESS,
                    proposed_city=city_clean,
                )
                reply = render_template(
                    lang,
                    "confirm_address",
                    line1=conv.proposed_line1,
                    landmark=conv.proposed_landmark,
                    city=city_clean,
                    pincode=conv.proposed_pincode,
                )
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            # Privacy first: if in AWAITING_ADDRESS OR message looks like an address in any script
            # (across ALL states, including AWAITING_CONFIRMATION), parse in code — NEVER send to LLM!
            pre_extracted: ExtractionResult | None = None
            is_addr_like = conv.state != STATE_AWAITING_ADDRESS and looks_like_address(text)
            if is_addr_like:
                code_hit = _unambiguous_fallback_extract(text)
                if code_hit is not None:
                    pre_extracted = code_hit
                elif not (
                    requests_address_change(text)
                    or conv.reason_code == "ADDRESS_ISSUE"
                    or conv.pending_action == ACTION_UPDATE_ADDRESS
                ):
                    if (
                        conv.state == STATE_AWAITING_CONFIRMATION
                        and conv.pending_action == ACTION_REATTEMPT
                        and conv.proposed_date
                        and conv.proposed_slot
                    ):
                        reply = render_template(
                            lang,
                            "confirm_reattempt",
                            date=format_display_date(conv.proposed_date, lang),
                            slot=localize_slot(conv.proposed_slot, lang),
                        )
                    elif conv.state == STATE_AWAITING_REFUSAL_CHOICE:
                        reply = render_template(
                            lang,
                            "ask_refusal_choice"
                            if (ACTION_RTO in cfg.allowed_actions and ACTION_REATTEMPT in cfg.allowed_actions)
                            else "ask_refusal_rto_only",
                        )
                    elif conv.state == STATE_AWAITING_COD_CHOICE:
                        reply = render_template(
                            lang,
                            "ask_cod_choice"
                            if (ACTION_PREPAID in cfg.allowed_actions and ACTION_REATTEMPT in cfg.allowed_actions)
                            else "ask_cod_prepaid_only",
                        )
                    else:
                        reply = render_template(lang, "ask_slot_both")
                    self._store.add_message(conversation_id, "assistant", reply)
                    return {"messages": [{"text": reply}]}

            if conv.state == STATE_AWAITING_ADDRESS or (is_addr_like and pre_extracted is None):
                assert api_key is not None
                if ACTION_UPDATE_ADDRESS not in cfg.allowed_actions:
                    reply = self._flag_disallowed_action(conv, action=ACTION_UPDATE_ADDRESS)
                    self._store.add_message(conversation_id, "assistant", reply)
                    return {"messages": [{"text": reply}]}
                if conv.state != STATE_AWAITING_ADDRESS:
                    conv = self._store.update_conversation(
                        conversation_id,
                        state=STATE_AWAITING_ADDRESS,
                        pending_action=ACTION_UPDATE_ADDRESS,
                        clear_proposed=True,
                    )
                if conv.proposed_line1 and conv.proposed_landmark and not conv.proposed_pincode:
                    pin_cand = extract_pincode_candidate(text) or normalize_digits(text.strip())
                    _, reply = self._validate_pincode_and_city(
                        conv,
                        line1=conv.proposed_line1,
                        landmark=conv.proposed_landmark,
                        pincode_raw=pin_cand,
                        api_key=api_key,
                    )
                    self._store.add_message(conversation_id, "assistant", reply)
                    return {"messages": [{"text": reply}]}

                if conv.proposed_line1 is not None and conv.proposed_landmark is None and len(text.strip()) < 80:
                    parsed_check = parse_address_fields(text)
                    if not (parsed_check.line1 and parsed_check.pincode):
                        lm_val = parsed_check.landmark or text.strip(" ,.;:-।")
                        if conv.proposed_pincode:
                            _, reply = self._validate_pincode_and_city(
                                conv,
                                line1=conv.proposed_line1,
                                landmark=lm_val,
                                pincode_raw=conv.proposed_pincode,
                                api_key=api_key,
                            )
                        else:
                            self._store.update_conversation(
                                conversation_id,
                                state=STATE_AWAITING_ADDRESS,
                                pending_action=ACTION_UPDATE_ADDRESS,
                                proposed_landmark=lm_val,
                            )
                            reply = render_template(lang, "ask_pincode")
                        self._store.add_message(conversation_id, "assistant", reply)
                        return {"messages": [{"text": reply}]}

                parsed = parse_address_fields(text)
                if parsed.line1 or parsed.landmark or parsed.pincode:
                    line1 = parsed.line1 or conv.proposed_line1
                    landmark = parsed.landmark or conv.proposed_landmark
                    pincode = parsed.pincode or conv.proposed_pincode

                    if line1 and landmark and pincode:
                        _, reply = self._validate_pincode_and_city(
                            conv,
                            line1=line1,
                            landmark=landmark,
                            pincode_raw=pincode,
                            api_key=api_key,
                        )
                        self._store.add_message(conversation_id, "assistant", reply)
                        return {"messages": [{"text": reply}]}

                    self._store.update_conversation(
                        conversation_id,
                        state=STATE_AWAITING_ADDRESS,
                        pending_action=ACTION_UPDATE_ADDRESS,
                        proposed_line1=line1,
                        proposed_landmark=landmark,
                        proposed_pincode=pincode,
                    )
                    if not line1:
                        reply = render_template(lang, "ask_line1")
                    elif not landmark:
                        reply = render_template(lang, "ask_landmark")
                    else:
                        reply = render_template(lang, "ask_pincode")
                    self._store.add_message(conversation_id, "assistant", reply)
                    return {"messages": [{"text": reply}]}

                msgs = self._store.list_messages(conversation_id)
                last_assistant = next((m["content"] for m in reversed(msgs) if m["role"] == "assistant"), "")
                expected_line1_prompt = render_template(lang, "ask_line1").lower()
                expected_retry_prompt = render_template(lang, "ask_line1_retry").lower()
                if last_assistant.lower() in (expected_line1_prompt, expected_retry_prompt):
                    self._store.update_conversation(
                        conversation_id,
                        state=STATE_AWAITING_ADDRESS,
                        pending_action=ACTION_UPDATE_ADDRESS,
                        proposed_line1=text.strip(" ,.;:-।"),
                    )
                    reply = render_template(lang, "ask_landmark")
                else:
                    reply = render_template(lang, "ask_line1_retry")
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            # Pincode-only correction in AWAITING_CONFIRMATION for address
            if (
                conv.state == STATE_AWAITING_CONFIRMATION
                and conv.pending_action == ACTION_UPDATE_ADDRESS
                and looks_like_pincode_correction(text)
            ):
                assert api_key is not None
                new_pin = extract_pincode_candidate(text) or normalize_digits(text.strip())
                _, reply = self._validate_pincode_and_city(
                    conv,
                    line1=conv.proposed_line1 or "",
                    landmark=conv.proposed_landmark or "",
                    pincode_raw=new_pin,
                    api_key=api_key,
                )
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            # Call LLM with masked text (unless already extracted in code)
            now_utc = self._now_fn() if self._now_fn else None
            if pre_extracted is not None:
                extracted = pre_extracted
            else:
                try:
                    logger.info("Extracting intent/date/slot for conversation=%s lang=%s", conversation_id, lang)
                    extracted = self._llm.extract(
                        masked_text,
                        state=conv.state,
                        proposed_date=conv.proposed_date,
                        proposed_slot=conv.proposed_slot,
                    )
                    if (
                        extracted.total_tokens > 0
                        or extracted.prompt_tokens > 0
                        or extracted.completion_tokens > 0
                        or extracted.model_used
                    ):
                        self._store.add_shipment_event(
                            conv.awb,
                            "llm_usage",
                            {
                                "model": extracted.model_used or "",
                                "prompt_tokens": extracted.prompt_tokens,
                                "completion_tokens": extracted.completion_tokens,
                                "total_tokens": extracted.total_tokens,
                            },
                            conversation_id=conversation_id,
                        )
                except (LLMRateLimitError, LLMExtractionError) as llm_exc:
                    fallback = _unambiguous_fallback_extract(text)
                    if fallback is not None:
                        extracted = fallback
                    else:
                        event_name = (
                            "llm_rate_limit_error"
                            if isinstance(llm_exc, LLMRateLimitError)
                            else "llm_extraction_failed"
                        )
                        self._store.add_shipment_event(
                            conv.awb,
                            event_name,
                            {"state": conv.state},
                            conversation_id=conversation_id,
                        )
                        prior_failures = sum(
                            1
                            for e in self._store.get_shipment_timeline(conv.awb)
                            if e.conversation_id == conversation_id
                            and e.event_type in ("llm_rate_limit_error", "llm_extraction_failed")
                        )
                        if prior_failures >= 2:
                            self._store.update_conversation(conversation_id, state=STATE_NEEDS_OPS, needs_ops=True)
                            self._store.add_shipment_event(
                                conv.awb,
                                "flagged_for_ops",
                                {"reason": "repeated_llm_failure"},
                                conversation_id=conversation_id,
                            )
                            reply = render_template(lang, "unknown_ops")
                        else:
                            reply = render_template(lang, "llm_error")
                        self._store.add_message(conversation_id, "assistant", reply)
                        return {"messages": [{"text": reply}]}

            if (
                extracted.slot is None
                and extracted.intent in ("provide_slot", "question", "change_or_condition")
                and not _NEGATION_RE.search(text or "")
            ):
                code_slots = _detect_unambiguous_slots(text or "")
                if len(code_slots) == 1:
                    extracted = ExtractionResult(
                        intent="provide_slot" if extracted.intent == "question" else extracted.intent,
                        day_offset=extracted.day_offset,
                        weekday=extracted.weekday,
                        slot=next(iter(code_slots)),
                        has_condition=extracted.has_condition,
                    )

            if extracted.intent == "abuse":
                reply = self._close_politely(conv)
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            if extracted.intent == "discount_request":
                self._store.add_shipment_event(
                    conv.awb,
                    "no_promise_enforced",
                    {"state": conv.state},
                    conversation_id=conversation_id,
                )
                reply = self._render_no_promise(lang, cfg)
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            if extracted.intent == "off_topic":
                self._store.add_shipment_event(
                    conv.awb,
                    "off_topic_redirected",
                    {"state": conv.state},
                    conversation_id=conversation_id,
                )
                reply = render_template(lang, "redirect", awb=conv.awb)
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            new_date: str | None = None
            if extracted.day_offset is not None or extracted.weekday is not None:
                resolved_date, date_err = resolve_relative_date_ist(
                    day_offset=extracted.day_offset,
                    weekday=extracted.weekday,
                    now_utc=now_utc,
                    lang=lang,
                )
                if date_err:
                    self._store.add_shipment_event(
                        conv.awb,
                        "invalid_date_requested",
                        {"error": date_err},
                        conversation_id=conversation_id,
                    )
                    self._store.add_message(conversation_id, "assistant", date_err)
                    return {"messages": [{"text": date_err}]}
                new_date = resolved_date

            # Clear yes in AWAITING_CONFIRMATION -> execute pending TMS write
            if (
                conv.state == STATE_AWAITING_CONFIRMATION
                and extracted.intent == "confirm_yes"
                and not extracted.has_condition
                and new_date is None
                and extracted.slot is None
            ):
                assert api_key is not None
                reply = self._execute_confirmed_action(conv, api_key=api_key)
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            # Mind changes
            if extracted.intent == "choose_prepaid":
                if ACTION_PREPAID not in cfg.allowed_actions:
                    reply = self._flag_disallowed_action(conv, action=ACTION_PREPAID)
                    self._store.add_message(conversation_id, "assistant", reply)
                    return {"messages": [{"text": reply}]}
                self._store.update_conversation(
                    conversation_id,
                    state=STATE_AWAITING_CONFIRMATION,
                    pending_action=ACTION_PREPAID,
                )
                self._store.add_shipment_event(
                    conv.awb,
                    "prepaid_confirmation_requested",
                    {},
                    conversation_id=conversation_id,
                )
                reply = render_template(lang, "confirm_prepaid")
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            if extracted.intent == "refuse_rto":
                if ACTION_RTO not in cfg.allowed_actions:
                    reply = self._flag_disallowed_action(conv, action=ACTION_RTO)
                    self._store.add_message(conversation_id, "assistant", reply)
                    return {"messages": [{"text": reply}]}
                self._store.update_conversation(
                    conversation_id,
                    state=STATE_AWAITING_CONFIRMATION,
                    pending_action=ACTION_RTO,
                    proposed_rto_reason="Customer refused / did not order",
                )
                self._store.add_shipment_event(
                    conv.awb,
                    "rto_confirmation_requested",
                    {},
                    conversation_id=conversation_id,
                )
                reply = render_template(lang, "confirm_rto")
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            if extracted.intent == "provide_address":
                if ACTION_UPDATE_ADDRESS not in cfg.allowed_actions:
                    reply = self._flag_disallowed_action(conv, action=ACTION_UPDATE_ADDRESS)
                    self._store.add_message(conversation_id, "assistant", reply)
                    return {"messages": [{"text": reply}]}
                self._store.update_conversation(
                    conversation_id,
                    state=STATE_AWAITING_ADDRESS,
                    pending_action=ACTION_UPDATE_ADDRESS,
                    clear_proposed=True,
                )
                reply = render_template(lang, "ask_address_full")
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            updated_date = new_date if new_date is not None else conv.proposed_date
            updated_slot = extracted.slot if extracted.slot is not None else conv.proposed_slot

            if (updated_date or updated_slot) and ACTION_REATTEMPT not in cfg.allowed_actions:
                reply = self._flag_disallowed_action(conv, action=ACTION_REATTEMPT)
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            if updated_date and updated_slot:
                conv = self._store.update_conversation(
                    conversation_id,
                    state=STATE_AWAITING_CONFIRMATION,
                    pending_action=ACTION_REATTEMPT,
                    proposed_date=updated_date,
                    proposed_slot=updated_slot,
                )
                self._store.add_shipment_event(
                    conv.awb,
                    "confirmation_requested",
                    {"date": updated_date, "slot": updated_slot},
                    conversation_id=conversation_id,
                )
                reply = render_template(
                    lang,
                    "confirm_reattempt",
                    date=format_display_date(updated_date, lang),
                    slot=localize_slot(updated_slot, lang),
                )
                self._store.add_message(conversation_id, "assistant", reply)
                return {"messages": [{"text": reply}]}

            if updated_date or updated_slot:
                self._store.update_conversation(
                    conversation_id,
                    state=STATE_AWAITING_SLOT,
                    pending_action=ACTION_REATTEMPT,
                    proposed_date=updated_date,
                    proposed_slot=updated_slot,
                )
            if updated_date and not updated_slot:
                reply = render_template(lang, "ask_slot_only", date=format_display_date(updated_date, lang))
            elif updated_slot and not updated_date:
                reply = render_template(lang, "ask_date_only", slot=localize_slot(updated_slot, lang))
            elif conv.state == STATE_AWAITING_REFUSAL_CHOICE:
                reply = render_template(lang, "ask_refusal_choice" if (ACTION_RTO in cfg.allowed_actions and ACTION_REATTEMPT in cfg.allowed_actions) else "ask_refusal_rto_only")
            elif conv.state == STATE_AWAITING_COD_CHOICE:
                reply = render_template(lang, "ask_cod_choice" if (ACTION_PREPAID in cfg.allowed_actions and ACTION_REATTEMPT in cfg.allowed_actions) else "ask_cod_prepaid_only")
            else:
                reply = render_template(lang, "ask_slot_both")
            self._store.add_message(conversation_id, "assistant", reply)
            return {"messages": [{"text": reply}]}

"""Telnyx outbound voice reminder client, scripts, and Ed25519 webhook verification."""

from __future__ import annotations

import base64
import json
import os
import re
import time
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
import httpx

_E164_RE = re.compile(r"^\+[1-9]\d{6,14}$")
_PHONE_SCRUB_RE = re.compile(r"\+?\d{7,15}")

_VOICE_SCRIPTS: dict[str, str] = {
    "en": (
        "Hello! This is a quick reminder from Dellivery about your pending shipment. "
        "Please reply in the chat so we can deliver your order."
    ),
    "hinglish": (
        "Namaste! Yeh Dellivery ki taraf se aapke pending shipment ke liye ek reminder call hai. "
        "Kripya chat mein reply karein taaki hum aapka order deliver kar sakein."
    ),
    "hi": (
        "नमस्ते! यह डेलिवरी की ओर से आपके पेंडिंग शिपमेंट के लिए एक रिमाइंडर कॉल है। "
        "कृपया चैट में जवाब दें ताकि हम आपका ऑर्डर डिलीवर कर सकें।"
    ),
    "ta": (
        "வணக்கம்! இது டெலிவரியில் இருந்து உங்கள் பார்சலுக்கான நினைவூட்டல் அழைப்பு. "
        "உங்கள் ஆர்டரை டெலிவரி செய்ய தயவுசெய்து சாட்டில் பதிலளிக்கவும்."
    ),
}

# Verified against GET https://api.telnyx.com/v2/text-to-speech/voices
_VOICE_CONFIG: dict[str, tuple[str, str]] = {
    "en": ("AWS.Polly.Kajal-Neural", "en-IN"),
    "hinglish": ("AWS.Polly.Kajal-Neural", "en-IN"),
    "hi": ("Azure.hi-IN-AnanyaNeural", "hi-IN"),
    "ta": ("Azure.ta-IN-PallaviNeural", "ta-IN"),
}


def is_voice_enabled() -> bool:
    """Return True only when VOICE_ENABLED is explicitly truthy (off by default)."""
    val = os.environ.get("VOICE_ENABLED", "").strip().lower()
    return val in {"1", "true", "yes", "on"}


def get_voice_script_and_config(lang: str) -> tuple[str, str, str]:
    """Return (script, voice_id, tts_language) for the customer's language."""
    key = lang if lang in _VOICE_SCRIPTS else "en"
    voice_id, tts_lang = _VOICE_CONFIG[key]
    return _VOICE_SCRIPTS[key], voice_id, tts_lang


def encode_client_state(*, conversation_id: str, awb: str, attempt_no: int, language: str) -> str:
    """Encode non-PII call metadata into base64 client_state."""
    payload = json.dumps(
        {
            "cid": conversation_id,
            "awb": awb,
            "attempt_no": int(attempt_no),
            "lang": language,
        },
        separators=(",", ":"),
    ).encode("utf-8")
    return base64.b64encode(payload).decode("ascii")


def decode_client_state(raw_state: str | None) -> dict[str, Any]:
    """Decode base64 client_state safely; returns {} on invalid input."""
    if not raw_state or not isinstance(raw_state, str):
        return {}
    try:
        decoded = base64.b64decode(raw_state.encode("ascii"), validate=True)
        parsed = json.loads(decoded.decode("utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def verify_telnyx_signature_with_reason(
    *,
    raw_body: bytes,
    signature_b64: str | None,
    timestamp_str: str | None,
    public_key_b64: str | None,
    now_ts: float | None = None,
    max_skew_seconds: int = 300,
) -> tuple[bool, str, int | None]:
    """Verify Telnyx Ed25519 signature, returning (ok, reason, decoded_key_len)."""
    if not signature_b64 or not timestamp_str or not public_key_b64:
        return False, "missing header", None
    try:
        ts = int(timestamp_str.strip())
    except ValueError:
        return False, "stale timestamp", None
    now = now_ts if now_ts is not None else time.time()
    if abs(now - ts) > max_skew_seconds:
        return False, "stale timestamp", None

    decoded_len: int | None = None
    try:
        pub_bytes = base64.b64decode(public_key_b64.strip(), validate=True)
        decoded_len = len(pub_bytes)
        pub = Ed25519PublicKey.from_public_bytes(pub_bytes)
    except Exception:
        return False, "bad key format", decoded_len

    try:
        sig_bytes = base64.b64decode(signature_b64.strip(), validate=True)
    except Exception:
        return False, "signature mismatch", decoded_len

    try:
        signed_payload = f"{ts}|".encode("utf-8") + raw_body
        pub.verify(sig_bytes, signed_payload)
        return True, "ok", decoded_len
    except InvalidSignature:
        return False, "signature mismatch", decoded_len
    except Exception:
        return False, "signature mismatch", decoded_len


def verify_telnyx_signature(
    *,
    raw_body: bytes,
    signature_b64: str | None,
    timestamp_str: str | None,
    public_key_b64: str | None,
    now_ts: float | None = None,
    max_skew_seconds: int = 300,
) -> bool:
    """Verify Telnyx Ed25519 webhook signature and timestamp replay window."""
    ok, _, _ = verify_telnyx_signature_with_reason(
        raw_body=raw_body,
        signature_b64=signature_b64,
        timestamp_str=timestamp_str,
        public_key_b64=public_key_b64,
        now_ts=now_ts,
        max_skew_seconds=max_skew_seconds,
    )
    return ok


class TelnyxVoiceError(RuntimeError):
    """Raised when a Telnyx API call fails (with secrets/numbers scrubbed)."""


class TelnyxVoiceClient:
    """Telnyx Call Control v2 client that ONLY ever dials VOICE_TEST_NUMBER."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        connection_id: str | None = None,
        from_number: str | None = None,
        test_number: str | None = None,
        timeout: float = 10.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._api_key = (api_key if api_key is not None else os.environ.get("TELNYX_API_KEY", "")).strip()
        self._connection_id = (
            connection_id if connection_id is not None else os.environ.get("TELNYX_CONNECTION_ID", "")
        ).strip()
        self._from_number = (
            from_number if from_number is not None else os.environ.get("TELNYX_FROM_NUMBER", "")
        ).strip()
        self._test_number = (
            test_number if test_number is not None else os.environ.get("VOICE_TEST_NUMBER", "")
        ).strip()
        self._http = httpx.Client(timeout=float(timeout), transport=transport)

    def close(self) -> None:
        self._http.close()

    def is_configured(self) -> bool:
        return bool(
            self._api_key
            and self._connection_id
            and _E164_RE.match(self._from_number)
            and _E164_RE.match(self._test_number)
        )

    def _scrub(self, text: str) -> str:
        for secret in (self._api_key, self._connection_id, self._from_number, self._test_number):
            if secret:
                text = text.replace(secret, "[REDACTED]")
        return _PHONE_SCRUB_RE.sub("[PHONE]", text)

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def place_reminder_call(
        self,
        *,
        conversation_id: str,
        awb: str,
        attempt_no: int,
        language: str,
    ) -> dict[str, Any]:
        """Place ONE outbound call strictly to VOICE_TEST_NUMBER (never dataset numbers)."""
        if not self.is_configured():
            raise TelnyxVoiceError("Telnyx voice settings are incomplete or invalid (+E164 required)")
        client_state = encode_client_state(
            conversation_id=conversation_id,
            awb=awb,
            attempt_no=attempt_no,
            language=language,
        )
        try:
            resp = self._http.post(
                "https://api.telnyx.com/v2/calls",
                headers=self._headers(),
                json={
                    "connection_id": self._connection_id,
                    "to": self._test_number,
                    "from": self._from_number,
                    "client_state": client_state,
                },
            )
            resp.raise_for_status()
            data = (resp.json() or {}).get("data") or {}
            return {
                "call_control_id": data.get("call_control_id"),
                "call_leg_id": data.get("call_leg_id"),
                "call_session_id": data.get("call_session_id"),
            }
        except (httpx.HTTPError, ValueError) as exc:
            raise TelnyxVoiceError(self._scrub(f"Telnyx call failed: {type(exc).__name__}")) from exc

    def speak_reminder(self, *, call_control_id: str, language: str) -> None:
        """Speak the one-way Dellivery reminder in the customer's language."""
        if not self._api_key or not call_control_id:
            raise TelnyxVoiceError("Missing Telnyx API key or call_control_id")
        script, voice_id, tts_lang = get_voice_script_and_config(language)
        try:
            resp = self._http.post(
                f"https://api.telnyx.com/v2/calls/{call_control_id}/actions/speak",
                headers=self._headers(),
                json={
                    "payload": script,
                    "voice": voice_id,
                    "language": tts_lang,
                },
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise TelnyxVoiceError(self._scrub(f"Telnyx speak failed: {type(exc).__name__}")) from exc

    def hangup(self, *, call_control_id: str) -> None:
        """Hang up an active Telnyx call."""
        if not self._api_key or not call_control_id:
            return
        try:
            resp = self._http.post(
                f"https://api.telnyx.com/v2/calls/{call_control_id}/actions/hangup",
                headers=self._headers(),
                json={},
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise TelnyxVoiceError(self._scrub(f"Telnyx hangup failed: {type(exc).__name__}")) from exc

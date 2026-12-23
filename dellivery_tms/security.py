"""Security helpers for API key hashing and secret redaction."""

from __future__ import annotations

import hashlib
import logging
import re
import threading
from typing import Any

_BEARER_RE = re.compile(r"(?i)\bBearer\s+([^\s\"',;]+)")
_CHAT_TOKEN_PATH_RE = re.compile(r"(/c/)[A-Za-z0-9_-]{16,}")
_BEARER_BYTES_RE = re.compile(rb"(?i)\bBearer\s+([^\s\"',;]+)")
_JSON_KEY_RE = re.compile(
    r'(?i)("?(?:api_key|apikey|token|authorization)"?\s*[:=]\s*["\']?)([^"\'\s,}]+)(["\']?)'
)
_JSON_KEY_BYTES_RE = re.compile(
    rb'(?i)("?(?:api_key|apikey|token|authorization)"?\s*[:=]\s*["\']?)([^"\'\s,}]+)(["\']?)'
)


def hash_api_key(api_key: str) -> str:
    """Return a deterministic one-way SHA-256 identifier for an API key."""
    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError("api_key must be a non-empty string")
    digest = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


class SecretRegistry:
    """Thread-safe registry of API keys that must never appear in logs or errors."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._secrets: set[str] = set()

    def register(self, secret: str | None) -> None:
        if isinstance(secret, str):
            cleaned = secret.strip()
            if cleaned:
                with self._lock:
                    self._secrets.add(cleaned)

    def snapshot(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._secrets, key=len, reverse=True))

    def scrub(self, text: str) -> str:
        return redact_secrets(text, self.snapshot())

    def scrub_value(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.scrub(value)
        if isinstance(value, bytes):
            return redact_secrets_bytes(value, self.snapshot())
        if isinstance(value, tuple):
            return tuple(self.scrub_value(item) for item in value)
        if isinstance(value, list):
            return [self.scrub_value(item) for item in value]
        if isinstance(value, dict):
            return {self.scrub_value(k): self.scrub_value(v) for k, v in value.items()}
        return value


def redact_secrets(text: str, known_keys: tuple[str, ...] | list[str] | set[str] = ()) -> str:
    """Scrub Bearer tokens, key-value secrets, and registered API keys from text."""
    if not text:
        return text
    result = _BEARER_RE.sub("Bearer [REDACTED]", text)
    result = _CHAT_TOKEN_PATH_RE.sub(r"\1[REDACTED]", result)
    result = _JSON_KEY_RE.sub(r"\1[REDACTED]\3", result)
    for key in sorted(known_keys, key=len, reverse=True):
        if key and key in result:
            result = result.replace(key, "[REDACTED]")
    return result


def redact_secrets_bytes(
    data: bytes, known_keys: tuple[str, ...] | list[str] | set[str] = ()
) -> bytes:
    """Scrub Bearer tokens, key-value secrets, and registered API keys from bytes."""
    if not data:
        return data
    result = _BEARER_BYTES_RE.sub(b"Bearer [REDACTED]", data)
    result = _JSON_KEY_BYTES_RE.sub(rb"\1[REDACTED]\3", result)
    for key in sorted(known_keys, key=len, reverse=True):
        if key:
            key_bytes = key.encode("utf-8", errors="ignore")
            if key_bytes and key_bytes in result:
                result = result.replace(key_bytes, b"[REDACTED]")
    return result


class RedactingFilter(logging.Filter):
    """Logging filter that scrubs registered secrets and Bearer headers in-place."""

    def __init__(self, registry: SecretRegistry) -> None:
        super().__init__()
        self._registry = registry

    def filter(self, record: logging.LogRecord) -> bool:
        if record.args:
            try:
                formatted = record.getMessage()
            except Exception:
                record.msg = self._registry.scrub_value(record.msg)
                record.args = self._registry.scrub_value(record.args)
            else:
                record.msg = self._registry.scrub(formatted)
                record.args = None
        elif isinstance(record.msg, (str, bytes)):
            record.msg = self._registry.scrub_value(record.msg)
        else:
            record.msg = self._registry.scrub(str(record.msg))

        if record.exc_text:
            record.exc_text = self._registry.scrub(record.exc_text)
        return True


_TARGET_LOGGER_PREFIXES = ("dellivery_tms", "httpx", "httpcore")
_KNOWN_LOGGER_NAMES = (
    "",
    "dellivery_tms",
    "dellivery_tms.client",
    "dellivery_tms.storage",
    "dellivery_tms.rate_limiter",
    "httpx",
    "httpx._client",
    "httpcore",
    "httpcore.connection",
    "httpcore.http11",
    "httpcore.http2",
    "httpcore.proxy",
)


def install_log_redaction(registry: SecretRegistry) -> RedactingFilter:
    """Attach a RedactingFilter to client, httpx, httpcore, and root loggers."""
    filt = RedactingFilter(registry)
    logger_names = set(_KNOWN_LOGGER_NAMES)
    for name in list(logging.Logger.manager.loggerDict.keys()):
        if any(name == prefix or name.startswith(f"{prefix}.") for prefix in _TARGET_LOGGER_PREFIXES):
            logger_names.add(name)

    for name in logger_names:
        logger = logging.getLogger(name)
        logger.filters = [f for f in logger.filters if not isinstance(f, RedactingFilter)]
        logger.addFilter(filt)
        for handler in logger.handlers:
            handler.filters = [f for f in handler.filters if not isinstance(f, RedactingFilter)]
            handler.addFilter(filt)
    return filt

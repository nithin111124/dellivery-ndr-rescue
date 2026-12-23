"""Typed exceptions for the Dellivery TMS client."""

from __future__ import annotations


class TMSError(Exception):
    """Base exception for all Dellivery TMS client errors."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        response_body: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.response_body = response_body


class TMSConfigError(TMSError, ValueError):
    """Raised when required client configuration (such as an API key) is missing or invalid."""


class TMSValidationError(TMSError, ValueError):
    """Raised on client-side domain validation failures or HTTP 400/422 responses."""


class TMSAuthError(TMSError):
    """Raised on HTTP 401/403 authentication or authorization failures."""


class TMSNotFoundError(TMSError):
    """Raised on HTTP 404 responses."""


class TMSRateLimitError(TMSError):
    """Raised when HTTP 429 rate-limit retries are exhausted."""


class TMSServerError(TMSError):
    """Raised when HTTP 5xx retries are exhausted on a read or unstored request."""


class TMSTransportError(TMSError):
    """Raised when network/timeout retries are exhausted on a read or unstored request."""


class TMSUnknownOutcomeError(TMSError):
    """Raised when a write request exhausts retries without a confirmed outcome.

    The SQLite idempotency store retains the ``idempotency_key`` and marks the
    operation ``UNKNOWN`` so it can be safely resumed later.
    """

    def __init__(
        self,
        message: str,
        *,
        idempotency_key: str,
        action_fingerprint: str,
        cause: Exception | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message, status_code=status_code)
        self.idempotency_key = idempotency_key
        self.action_fingerprint = action_fingerprint
        self.cause = cause

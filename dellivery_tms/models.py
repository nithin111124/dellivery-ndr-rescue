"""Data models and domain validators for the Dellivery TMS client."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from enum import Enum
from typing import Any

from .exceptions import TMSValidationError

IST = timezone(timedelta(hours=5, minutes=30), name="IST")
VALID_SLOTS = frozenset({"morning", "afternoon", "evening"})
VALID_NDR_STATUSES = frozenset({"open", "closed"})


class WriteStatus(str, Enum):
    """Lifecycle states of an idempotent write recorded in SQLite."""

    PENDING = "PENDING"
    CONFIRMED = "CONFIRMED"
    UNKNOWN = "UNKNOWN"
    FAILED_DEFINITE = "FAILED_DEFINITE"


@dataclass(frozen=True)
class WriteRecord:
    """Persisted SQLite state for one idempotent write operation."""

    action_fingerprint: str
    idempotency_key: str
    tenant_key: str
    awb: str
    attempt_no: int
    action_type: str
    endpoint: str
    request_body_json: str
    status: WriteStatus
    attempts_count: int
    http_status: int | None
    response_json: str | None
    last_error: str | None
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class WriteResult:
    """Result returned to callers after a confirmed or cached write."""

    idempotency_key: str
    action_fingerprint: str
    status: WriteStatus
    http_status: int | None
    data: dict[str, Any]
    attempts_count: int
    replayed_from_cache: bool


@dataclass(frozen=True)
class NDRPage:
    """One page of NDR events returned by ``GET /v1/ndr``."""

    items: list[dict[str, Any]]
    page: int | None
    per_page: int | None
    next_page: int | None
    raw: dict[str, Any]


def validate_awb(awb: str) -> str:
    """Ensure AWB is a non-empty string and return its stripped value."""
    if not isinstance(awb, str) or not awb.strip():
        raise TMSValidationError("awb must be a non-empty string")
    return awb.strip()


def validate_pincode(pincode: str) -> str:
    """Ensure pincode is a 6-digit Indian postal code string."""
    if not isinstance(pincode, str):
        raise TMSValidationError("pincode must be a 6-digit string")
    cleaned = pincode.strip()
    if len(cleaned) != 6 or not cleaned.isdigit():
        raise TMSValidationError(f"Invalid pincode '{cleaned}': expected 6 digits")
    return cleaned


def validate_slot(slot: str) -> str:
    """Validate delivery slot against Dellivery TMS allowed values."""
    if not isinstance(slot, str) or slot not in VALID_SLOTS:
        raise TMSValidationError(
            f"Invalid slot '{slot}': must be one of {sorted(VALID_SLOTS)}"
        )
    return slot


def validate_reattempt_date(
    target_date: str | date,
    *,
    now_utc: datetime | None = None,
) -> str:
    """Validate re-attempt date in IST: today <= date <= today + 3 days, not Sunday."""
    if isinstance(target_date, datetime):
        parsed = target_date.date()
    elif isinstance(target_date, date):
        parsed = target_date
    elif isinstance(target_date, str):
        try:
            parsed = date.fromisoformat(target_date.strip())
        except ValueError as exc:
            raise TMSValidationError(
                f"Invalid reattempt date '{target_date}': expected YYYY-MM-DD"
            ) from exc
    else:
        raise TMSValidationError("reattempt date must be a YYYY-MM-DD string or date")

    reference_utc = now_utc or datetime.now(timezone.utc)
    if reference_utc.tzinfo is None:
        reference_utc = reference_utc.replace(tzinfo=timezone.utc)
    today_ist = reference_utc.astimezone(IST).date()
    max_date_ist = today_ist + timedelta(days=3)

    if parsed < today_ist or parsed > max_date_ist:
        raise TMSValidationError(
            f"Reattempt date {parsed.isoformat()} out of allowed IST range "
            f"[{today_ist.isoformat()}, {max_date_ist.isoformat()}]"
        )
    if parsed.weekday() == 6:
        raise TMSValidationError(
            f"Reattempt date {parsed.isoformat()} falls on a Sunday, which is not allowed"
        )
    return parsed.isoformat()

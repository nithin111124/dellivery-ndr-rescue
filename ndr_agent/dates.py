"""IST date calculation and validation from relative day_offset or weekday."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

IST = timezone(timedelta(hours=5, minutes=30), name="IST")

_WEEKDAYS = {
    "monday": 0,
    "mon": 0,
    "tuesday": 1,
    "tue": 1,
    "tues": 1,
    "wednesday": 2,
    "wed": 2,
    "thursday": 3,
    "thu": 3,
    "thur": 3,
    "thurs": 3,
    "friday": 4,
    "fri": 4,
    "saturday": 5,
    "sat": 5,
    "sunday": 6,
    "sun": 6,
}


def today_in_ist(now_utc: datetime | None = None) -> date:
    """Return today's calendar date in IST (UTC+05:30)."""
    ref = now_utc or datetime.now(timezone.utc)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)
    return ref.astimezone(IST).date()


def resolve_relative_date_ist(
    *,
    day_offset: int | None = None,
    weekday: str | None = None,
    now_utc: datetime | None = None,
) -> tuple[str | None, str | None]:
    """Compute an IST YYYY-MM-DD date from day_offset or weekday, enforcing rules.

    Rules:
    - Must be between today (offset 0) and today + 3 days in IST.
    - Must not fall on a Sunday.
    Returns (iso_date, None) on success or (None, error_message) on rule violation.
    """
    today_ist = today_in_ist(now_utc)
    max_date_ist = today_ist + timedelta(days=3)

    target: date | None = None

    if day_offset is not None:
        if not isinstance(day_offset, int) or isinstance(day_offset, bool):
            return None, "Please give a delivery day between today and 3 days from now."
        target = today_ist + timedelta(days=day_offset)
    elif weekday is not None:
        key = weekday.strip().lower()
        if key not in _WEEKDAYS:
            return None, f"I didn't recognize the day '{weekday}'. Please choose today, tomorrow, or a day within the next 3 days (no Sundays)."
        target_wd = _WEEKDAYS[key]
        delta = (target_wd - today_ist.weekday()) % 7
        target = today_ist + timedelta(days=delta)
    else:
        return None, None

    if target.weekday() == 6:
        return (
            None,
            f"Sorry, we don't deliver on Sundays ({target.isoformat()}). Please pick another day between today ({today_ist.isoformat()}) and {max_date_ist.isoformat()}.",
        )

    if target < today_ist or target > max_date_ist:
        return (
            None,
            f"Sorry, {target.isoformat()} is outside the allowed window. Please pick a day between today ({today_ist.isoformat()}) and {max_date_ist.isoformat()} (no Sundays).",
        )

    return target.isoformat(), None

"""IST date calculation and validation from relative day_offset or weekday."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

from .templates import render_template

IST = timezone(timedelta(hours=5, minutes=30), name="IST")

_WD_EN = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
_MON_EN = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_WD_HI = ("सोम", "मंगल", "बुध", "गुरु", "शुक्र", "शनि", "रवि")
_MON_HI = ("जन", "फर", "मार्च", "अप्रैल", "मई", "जून", "जुल", "अग", "सित", "अक्टू", "नव", "दिस")
_WD_TA = ("திங்கள்", "செவ்வாய்", "புதன்", "வியாழன்", "வெள்ளி", "சனி", "ஞாயிறு")
_MON_TA = ("ஜன", "பிப்", "மார்ச்", "ஏப்", "மே", "ஜூன்", "ஜூலை", "ஆக", "செப்", "அக்", "நவ", "டிச")


def format_display_date(iso_date: str, lang: str = "en") -> str:
    """Format YYYY-MM-DD as 'Thu, 24 Dec' (localized per language)."""
    try:
        d = date.fromisoformat(iso_date)
    except (TypeError, ValueError):
        return iso_date
    if lang == "hi":
        return f"{_WD_HI[d.weekday()]}, {d.day} {_MON_HI[d.month - 1]}"
    if lang == "ta":
        return f"{_WD_TA[d.weekday()]}, {d.day} {_MON_TA[d.month - 1]}"
    return f"{_WD_EN[d.weekday()]}, {d.day} {_MON_EN[d.month - 1]}"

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
    lang: str = "en",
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
            return None, render_template(lang, "invalid_date_fmt")
        target = today_ist + timedelta(days=day_offset)
    elif weekday is not None:
        key = weekday.strip().lower()
        if key not in _WEEKDAYS:
            return None, render_template(lang, "invalid_date_fmt")
        target_wd = _WEEKDAYS[key]
        delta = (target_wd - today_ist.weekday()) % 7
        target = today_ist + timedelta(days=delta)
    else:
        return None, None

    if target.weekday() == 6:
        return (
            None,
            render_template(
                lang,
                "invalid_sunday",
                date=format_display_date(target.isoformat(), lang),
                today=format_display_date(today_ist.isoformat(), lang),
                max_date=format_display_date(max_date_ist.isoformat(), lang),
            ),
        )

    if target < today_ist or target > max_date_ist:
        return (
            None,
            render_template(
                lang,
                "invalid_date_range",
                date=format_display_date(target.isoformat(), lang),
                today=format_display_date(today_ist.isoformat(), lang),
                max_date=format_display_date(max_date_ist.isoformat(), lang),
            ),
        )

    return target.isoformat(), None

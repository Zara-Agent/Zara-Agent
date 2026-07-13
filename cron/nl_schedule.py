"""cron/nl_schedule.py — turn natural-language time phrases (English + Hinglish)
into the reminder DSL (@in .., @at HH:MM, @at ISO, or a 5-field cron string), so
reminders work even when the model passes the user's raw words. Best-effort:
anything it can't read is returned unchanged for the strict parser to reject."""
from __future__ import annotations

import re
from datetime import datetime, timedelta

_UNIT = {
    "m": "m", "min": "m", "mins": "m", "minute": "m", "minutes": "m", "minit": "m",
    "h": "h", "hr": "h", "hrs": "h", "hour": "h", "hours": "h", "ghanta": "h", "ghante": "h",
    "d": "d", "day": "d", "days": "d", "din": "d",
}
_WEEKDAYS = {
    "monday": 1, "mon": 1, "somvar": 1, "tuesday": 2, "tue": 2, "mangalvar": 2,
    "wednesday": 3, "wed": 3, "budhvar": 3, "thursday": 4, "thu": 4, "guruvar": 4,
    "friday": 5, "fri": 5, "shukrvar": 5, "shukravar": 5, "shukrvaar": 5,
    "saturday": 6, "sat": 6, "shanivar": 6,
    "sunday": 0, "sun": 0, "ravivar": 0, "itwar": 0,
}
_PERIOD = {
    "subah": "am", "morning": "am", "dopahar": "pm", "noon": "pm", "afternoon": "pm",
    "shaam": "pm", "evening": "pm", "raat": "pm", "night": "pm",
}


def _extract_time(t):
    """(hour, minute) in 24h from a phrase, or None."""
    period = next((p for w, p in _PERIOD.items() if w in t), None)
    m = re.search(r"(\d{1,2}):(\d{2})\s*(am|pm)?", t)
    if m:
        h, mi, ap = int(m.group(1)), int(m.group(2)), (m.group(3) or period)
    else:
        m = re.search(r"\b(\d{1,2})\s*(am|pm)\b", t)
        if m:
            h, mi, ap = int(m.group(1)), 0, m.group(2)
        else:
            m = re.search(r"\b(\d{1,2})\s*(?:baje|bje|o'?clock)\b", t)
            if m:
                h, mi, ap = int(m.group(1)), 0, period
            else:
                return None
    if ap == "pm" and h < 12:
        h += 12
    if ap == "am" and h == 12:
        h = 0
    return h % 24, mi


def normalize_schedule(s: str) -> str:
    raw = (s or "").strip()
    t = raw.lower()
    if not t:
        return raw
    if t.startswith(("@in", "@at", "@every")):
        return raw
    if len(t.split()) == 5 and re.fullmatch(r"[\d*/,\-\s]+", t):
        return raw  # already a cron expression

    m = re.search(r"\b(?:every|har)\s+(\d+)\s*([a-z]+)", t)
    if m and m.group(2) in _UNIT:
        return f"@every {m.group(1)}{_UNIT[m.group(2)]}"

    m = (re.search(r"\b(?:in|after|baad)\s+(\d+)\s*([a-z]+)", t)
         or re.search(r"\b(\d+)\s*([a-z]+)\s*(?:baad|me|mein|later)\b", t))
    if m and m.group(2) in _UNIT:
        return f"@in {m.group(1)}{_UNIT[m.group(2)]}"

    tm = _extract_time(t)

    if re.search(r"\b(every ?day|har din|har roz|roz|daily|har subah|every morning|"
                 r"har shaam|every evening|har raat|every night)\b", t):
        h, mi = tm or (9, 0)
        return f"{mi} {h} * * *"

    for w, dow in _WEEKDAYS.items():
        if re.search(rf"\b{w}\b", t):
            h, mi = tm or (9, 0)
            return f"{mi} {h} * * {dow}"

    if re.search(r"\b(tomorrow|kal)\b", t):
        h, mi = tm or (9, 0)
        dt = (datetime.now() + timedelta(days=1)).replace(hour=h, minute=mi, second=0, microsecond=0)
        return f"@at {dt.isoformat(timespec='minutes')}"

    if tm:
        return f"@at {tm[0]:02d}:{tm[1]:02d}"

    return raw

"""Sections of the morning briefing."""

from __future__ import annotations

import os
from discord_app.github_watch import _GH_ACCOUNTS, _gh_get
from discord_app.schedules import _dr_load
from discord_app.state import logger


# ── Morning briefing ─────────────────────────────────────────────────────────
def _briefing_weather() -> str:
    """One-line current weather. Single source of truth: core/briefing."""
    try:
        from core.briefing import weather_line
        return weather_line()
    except Exception as e:  # noqa: BLE001
        logger.warning("briefing weather failed: %s", e)
        return ""


def _briefing_reminders_today() -> str:
    import time, datetime
    items = _dr_load()
    now = time.time()
    end = now + 86400
    todays = [r for r in items if r.get("enabled", True)
              and now <= r.get("next_fire", 0) <= end]
    if not todays:
        return ""
    todays.sort(key=lambda r: r.get("next_fire", 0))
    return "\n".join(
        f"• {datetime.datetime.fromtimestamp(r['next_fire']).strftime('%H:%M')} "
        f"— {r.get('text', '')}" for r in todays)


def _briefing_github() -> str:
    # 2026-07-24: two accounts (Owner + zara-agent). Summarize both.
    parts: list[str] = []
    for env_var, label in _GH_ACCOUNTS:
        token = os.environ.get(env_var, "")
        if not token:
            continue
        try:
            r = _gh_get("/notifications", token, {"all": "false", "per_page": 50})
            if r.status_code == 200:
                n = len(r.json())
                if n:
                    parts.append(f"{label}: {n} unread")
                else:
                    parts.append(f"{label}: caught up ✅")
            elif r.status_code in (401, 403):
                parts.append(f"{label}: 401 (token dead)")
        except Exception:  # noqa: BLE001
            parts.append(f"{label}: error")
    if not parts:
        return ""
    return " · ".join(parts)


def _briefing_calendar() -> str:
    """Today's events from a Google Calendar private iCal URL (no OAuth).
    Simple VEVENT parse — non-recurring events for today; UTC times → local."""
    from core.config import CAL_ICAL_URL
    if not CAL_ICAL_URL:
        return ""
    import requests, datetime, re
    try:
        txt = requests.get(CAL_ICAL_URL, timeout=15).text
    except Exception as e:  # noqa: BLE001
        logger.warning("calendar fetch failed: %s", e)
        return ""
    txt = txt.replace("\r\n", "\n").replace("\n ", "")  # unfold folded lines
    today = datetime.date.today()
    events = []
    for block in txt.split("BEGIN:VEVENT")[1:]:
        block = block.split("END:VEVENT")[0]
        ms = re.search(r"\nDTSTART[^:\n]*:([0-9TZ]+)", block)
        if not ms:
            continue
        raw = ms.group(1)
        try:
            d = datetime.datetime.strptime(raw[:8], "%Y%m%d").date()
        except Exception:
            continue
        if d != today:
            continue
        tm = ""
        if "T" in raw and len(raw) >= 13:
            try:
                dt = datetime.datetime.strptime(raw[:15], "%Y%m%dT%H%M%S")
                if raw.endswith("Z"):  # UTC → local (Asia/Kolkata +5:30)
                    dt += datetime.timedelta(hours=5, minutes=30)
                tm = dt.strftime("%H:%M")
            except Exception:
                tm = ""
        msum = re.search(r"\nSUMMARY[^:\n]*:(.*)", block)
        summary = (msum.group(1).strip() if msum else "(event)")
        events.append((tm or "99:99", summary))
    if not events:
        return ""
    events.sort()
    return "\n".join(f"• {(t + ' — ') if t != '99:99' else ''}{s}"
                     for t, s in events)

"""core/briefing.py — single source of truth for the morning briefing body.

Both surfaces build their briefing from here so content can't drift:
  - Telegram (cron/morning.py, 08:30, rephrased into Zara's voice)
  - Discord  (discord_bot._morning_briefing, 08:00, markdown sections)

Surface-specific extras (Telegram reflection/overnight-results, Discord
calendar/GitHub/AI-news) stay in their own modules; everything shareable
lives here.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)


def _coords() -> tuple[float, float]:
    """Last-known GPS (iPhone shortcut) if present, else the pinned home
    coords from .agent_env (WEATHER_LAT/LON), else Bengaluru."""
    lat = float(os.environ.get("WEATHER_LAT", "12.97"))
    lon = float(os.environ.get("WEATHER_LON", "77.59"))
    try:
        from core.config import DATA_DIR
        p = Path(DATA_DIR) / "last_known_location.json"
        if p.exists():
            d = json.loads(p.read_text())
            if d.get("lat") and d.get("lon"):
                lat, lon = float(d["lat"]), float(d["lon"])
    except Exception:
        pass
    return lat, lon


def weather_line() -> str:
    """'Manesar · 35°C now (feels 41°C) · today 27–35°C · rain 18%'.
    Empty string on failure — the briefing just skips the line."""
    import requests
    lat, lon = _coords()
    place = ""
    try:
        j = requests.get(
            "https://api.bigdatacloud.net/data/reverse-geocode-client",
            params={"latitude": lat, "longitude": lon, "localityLanguage": "en"},
            timeout=10).json()
        place = (j.get("city") or j.get("locality")
                 or j.get("principalSubdivision") or "").strip()
    except Exception:
        pass
    try:
        d = requests.get("https://api.open-meteo.com/v1/forecast", params={
            "latitude": lat, "longitude": lon,
            "current": "temperature_2m,apparent_temperature",
            "daily": "temperature_2m_max,temperature_2m_min,"
                     "precipitation_probability_max",
            "timezone": "auto"}, timeout=15).json()
        cur = d.get("current") or {}
        t = cur.get("temperature_2m")
        feels = cur.get("apparent_temperature")
        daily = d.get("daily") or {}
        hi = (daily.get("temperature_2m_max") or [None])[0]
        lo = (daily.get("temperature_2m_min") or [None])[0]
        rain = (daily.get("precipitation_probability_max") or [None])[0]
        if t is None:
            return ""
        s = (f"{place} · " if place else "") + f"{round(t)}°C now"
        if isinstance(feels, (int, float)) and abs(feels - t) >= 3:
            s += f" (feels {round(feels)}°C)"
        if hi is not None and lo is not None:
            s += f" · today {round(lo)}–{round(hi)}°C"
        if rain is not None:
            s += f" · rain {rain}%"
        return s
    except Exception as e:
        logger.warning("briefing: weather failed: %s", e)
        return ""


def _jobs(limit: int = 3) -> list[str]:
    try:
        from core.job_pipeline import shortlist
        return [
            f"{j['title']} @ {j['company']} ({j['location']}, fit {j['score']:.0f}) — {j['url']}"
            for j in shortlist(limit)]
    except Exception as e:
        logger.debug("briefing: jobs failed: %s", e)
        return []


def _mail(limit: int = 5) -> list[str]:
    try:
        from core.email_digest import digest
        return digest(limit)
    except Exception as e:
        logger.debug("briefing: mail failed: %s", e)
        return []


def _feed(kind: str, limit: int) -> list[str]:
    try:
        from core.feed_digest import digest
        return digest(kind, limit)
    except Exception as e:
        logger.debug("briefing: feed %s failed: %s", kind, e)
        return []


def shared_sections() -> list[tuple[str, list[str]]]:
    """The briefing body both surfaces share, as (title, lines) pairs.
    Empty sections are dropped."""
    out = []
    for title, lines in (
        ("Top job matches (new)", _jobs(3)),
        ("Inbox since yesterday", _mail(5)),
        ("Headlines worth a look", _feed("news", 3)),
        ("Deals spotted", _feed("deal", 3)),
        ("AI papers today", _feed("paper", 2)),
        ("Trending repos in your stack", _feed("repo", 3)),
        ("Tool updates (your stack shipped)", _feed("release", 3)),
        ("r/developersIndia", _feed("community", 2)),
        ("Overnight self-work (Zara improved her own code)",
         _feed("selfimprove", 2)),
    ):
        if lines:
            out.append((title, lines))
    return out

"""cron/morning.py — deterministic daily morning briefing.

The /morning/iphone webhook only fires if the iPhone shortcut calls it,
which it currently doesn't. This module composes a briefing from what
the Pi itself already knows and sends it to Owner's Telegram once per
day at/after ZARA_BRIEFING_TIME (default 08:30):

  - the cached ``morning_reflection`` from the dreaming loop (if any)
  - today's weather (open-meteo, last known GPS or config fallback)
  - today's reminders (cron.reminders store)
  - sub-agent results delivered overnight (from the memory-layer day log)

It piggybacks on the ``proactive_messenger`` cron job (fires every 1m,
08-23h) via :func:`maybe_send` — no cron.db reseed needed. The
sent-today marker is written to ConversationMemory.meta *before* the
send so a failing morning can never spam retries every minute.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from datetime import datetime, timedelta
from pathlib import Path
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)

_META_KEY = "last_briefing_day"
_OVERNIGHT_LOOKBACK_H = 16
_MARKER = "finished a delegated task"


def _briefing_time() -> tuple[int, int]:
    raw = os.environ.get("ZARA_BRIEFING_TIME", "08:30")
    try:
        hh, mm = raw.split(":")
        return int(hh), int(mm)
    except Exception:
        return 8, 30


# ---------------------------------------------------------------------------
# sections
# ---------------------------------------------------------------------------

def _weather_line() -> str:
    """One-line current weather via open-meteo. Empty string on failure."""
    try:
        from core.config import DATA_DIR
        lat = lon = None
        loc_file = Path(DATA_DIR) / "last_known_location.json"
        if loc_file.exists():
            loc = json.loads(loc_file.read_text())
            lat, lon = loc.get("lat"), loc.get("lon")
        if not (lat and lon):
            lat = os.environ.get("WEATHER_LAT", "12.97")
            lon = os.environ.get("WEATHER_LON", "77.59")
        url = (
            "https://api.open-meteo.com/v1/forecast"
            f"?latitude={lat}&longitude={lon}"
            "&current_weather=true"
            "&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max"
            "&timezone=Asia%2FKolkata&forecast_days=1"
        )
        with urlopen(Request(url), timeout=8) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        cw = raw.get("current_weather", {})
        daily = raw.get("daily", {})
        hi = (daily.get("temperature_2m_max") or ["?"])[0]
        lo = (daily.get("temperature_2m_min") or ["?"])[0]
        rain = (daily.get("precipitation_probability_max") or [None])[0]
        line = f"Weather now {cw.get('temperature', '?')}°C, today {lo}–{hi}°C"
        if rain is not None:
            line += f", rain chance {rain}%"
        return line
    except Exception as e:
        logger.debug(f"morning: weather fetch failed: {e}")
        return ""


def _todays_reminders(chat_id: int) -> list[str]:
    """Reminders that fire today, as 'HH:MM text' strings."""
    try:
        from .reminders import list_reminders
        now = datetime.now()
        end = now.replace(hour=23, minute=59, second=59)
        out = []
        for r in list_reminders(chat_id):
            nf = r.get("next_fire") or 0
            if now.timestamp() <= nf <= end.timestamp():
                t = datetime.fromtimestamp(nf).strftime("%H:%M")
                out.append(f"{t} — {r.get('text', '')}")
        return sorted(out)
    except Exception as e:
        logger.debug(f"morning: reminders read failed: {e}")
        return []


def _overnight_agent_results() -> list[str]:
    """Previews of sub-agent results saved to the day log in the last
    ~16h (i.e. since yesterday evening)."""
    try:
        from memory_layer.store import Store
        store = Store()
        cutoff = datetime.now() - timedelta(hours=_OVERNIGHT_LOOKBACK_H)
        days = {cutoff.strftime("%Y-%m-%d"), datetime.now().strftime("%Y-%m-%d")}
        out = []
        for day in sorted(days):
            for e in store.iter_entries(day):
                if _MARKER in (e.preview or ""):
                    out.append(e.preview.strip())
        return out[-5:]
    except Exception as e:
        logger.debug(f"morning: overnight results read failed: {e}")
        return []


def _feed_section(kind: str, limit: int = 3) -> list[str]:
    """Fresh feed items of a kind (news/deal) from core/feed_digest."""
    try:
        from core.feed_digest import digest
        return digest(kind, limit)
    except Exception as e:
        logger.debug(f"morning: feed {kind} failed: {e}")
        return []


def _email_digest() -> list[str]:
    """Important new mail since the last briefing (core/email_digest)."""
    try:
        from core.email_digest import digest
        return digest(5)
    except Exception as e:
        logger.debug(f"morning: email digest failed: {e}")
        return []


def _job_shortlist() -> list[str]:
    """Top new job matches from the discovery pipeline (core/job_pipeline)."""
    try:
        from core.job_pipeline import shortlist
        return [
            f"{j['title']} @ {j['company']} ({j['location']}, fit {j['score']:.0f}) — {j['url']}"
            for j in shortlist(3)
        ]
    except Exception as e:
        logger.debug(f"morning: job shortlist failed: {e}")
        return []


# ---------------------------------------------------------------------------
# compose + send
# ---------------------------------------------------------------------------

def _compose_raw(reflection: str, weather: str, reminders: list[str],
                 results: list[str], jobs: list[str] | None = None,
                 mails: list[str] | None = None,
                 news: list[str] | None = None,
                 deals: list[str] | None = None,
                 papers: list[str] | None = None) -> str:
    parts = []
    if reflection:
        parts.append(reflection.strip())
    if weather:
        parts.append(weather)
    if reminders:
        parts.append("Today's reminders:\n" + "\n".join(f"- {r}" for r in reminders))
    else:
        parts.append("No reminders scheduled today.")
    if results:
        parts.append("Finished overnight:\n" + "\n".join(f"- {r}" for r in results))
    if jobs:
        parts.append("Top job matches (new):\n" + "\n".join(f"- {j}" for j in jobs))
    if mails:
        parts.append("Inbox since yesterday:\n" + "\n".join(f"- {m}" for m in mails))
    if news:
        parts.append("Headlines worth a look:\n" + "\n".join(f"- {n}" for n in news))
    if deals:
        parts.append("Deals spotted:\n" + "\n".join(f"- {d}" for d in deals))
    if papers:
        parts.append("AI papers today:\n" + "\n".join(f"- {p}" for p in papers))
    try:
        from core.feed_digest import digest as _fd
        repos = _fd("repo", 3)
    except Exception:
        repos = []
    if repos:
        parts.append("Trending repos in your stack:\n" + "\n".join(f"- {r}" for r in repos))
    try:
        from core.feed_digest import digest as _fd
        releases = _fd("release", 3)
    except Exception:
        releases = []
    if releases:
        parts.append("Tool updates (your stack shipped):\n" + "\n".join(f"- {r}" for r in releases))
    try:
        from core.feed_digest import digest as _fd
        devin = _fd("community", 2)
    except Exception:
        devin = []
    if devin:
        parts.append("r/developersIndia:\n" + "\n".join(f"- {r}" for r in devin))
    try:
        from core.feed_digest import digest as _fd
        selfwork = _fd("selfimprove", 2)
    except Exception:
        selfwork = []
    if selfwork:
        parts.append("Overnight self-work (I improved my own code):\n"
                     + "\n".join(f"- {s}" for s in selfwork))
    return "\n\n".join(parts)


def _rephrase_blocking(raw: str) -> str:
    """One gemma call to say it in Zara's voice. Falls back to raw."""
    try:
        from core.config import OLLAMA_URL, MODEL
        payload = json.dumps({
            "model": MODEL,
            "messages": [
                {"role": "system", "content": (
                    "You are Zara, Owner's warm, playful AI companion. He chats "
                    "with you in Hinglish. Turn the briefing notes below into a "
                    "short good-morning message in your own natural voice "
                    "(Hinglish welcome). Do not invent facts, events or "
                    "reminders that are not in the notes. No asterisk actions. "
                    "Under 150 words.")},
                {"role": "user", "content": raw},
            ],
            "stream": False,
            "options": {"temperature": 0.7, "num_ctx": 4096},
        }).encode("utf-8")
        req = Request(OLLAMA_URL, data=payload,
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=90) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        text = (body.get("message", {}) or {}).get("content", "").strip()
        return text or raw
    except Exception as e:
        logger.warning(f"morning: rephrase failed, sending raw: {e}")
        return raw


def _get_client():
    try:
        import proactive
        if getattr(proactive, "telethon_client", None) is not None:
            return proactive.telethon_client
    except Exception:
        pass
    try:
        import importlib
        return getattr(importlib.import_module("legacy.agent"),
                       "telethon_client", None)
    except Exception:
        return None


async def maybe_send(memory) -> str:
    """Send the briefing if it's past briefing time and none was sent
    today. Returns a short status note for the cron log ('' = no-op).
    Never raises."""
    try:
        hh, mm = _briefing_time()
        now = datetime.now()
        if (now.hour, now.minute) < (hh, mm):
            return ""
        today = now.strftime("%Y-%m-%d")
        if memory._meta_get(0, _META_KEY, "") == today:
            return ""
        from core.config import ALLOWED_CHAT_IDS
        if not ALLOWED_CHAT_IDS:
            return ""
        chat_id = ALLOWED_CHAT_IDS[0]
        client = _get_client()
        if client is None:
            return ""  # not marked done — retry next tick once client is up
        # mark first: a failure below must not retry every minute
        memory._meta_set(0, _META_KEY, today)

        reflection = ""
        try:
            reflection = memory._meta_get(chat_id, "morning_reflection", "")
            if reflection:
                memory._meta_set(chat_id, "morning_reflection", "")
        except Exception:
            pass

        loop = asyncio.get_event_loop()
        weather, reminders, results, jobs, mails, news, deals = await asyncio.gather(
            loop.run_in_executor(None, _weather_line),
            loop.run_in_executor(None, _todays_reminders, chat_id),
            loop.run_in_executor(None, _overnight_agent_results),
            loop.run_in_executor(None, _job_shortlist),
            loop.run_in_executor(None, _email_digest),
            loop.run_in_executor(None, _feed_section, "news"),
            loop.run_in_executor(None, _feed_section, "deal"),
        )
        papers = await loop.run_in_executor(None, _feed_section, "paper", 2)
        raw = _compose_raw(reflection, weather, reminders, results, jobs,
                           mails, news, deals, papers)
        text = await loop.run_in_executor(None, _rephrase_blocking, raw)
        await client.send_message(chat_id, f"🌅 {text}")
        try:
            memory.add(chat_id, "assistant", f"[Morning briefing] {text}")
        except Exception:
            pass
        logger.info(f"morning: briefing sent to {chat_id} ({len(text)} chars)")
        return " briefing-sent"
    except Exception as e:
        logger.exception(f"morning briefing failed: {e}")
        return " briefing-error"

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
sent-today marker is written AFTER a confirmed send (mark-after-send);
a hung/failed attempt records only an attempt timestamp so it retries
within the window without spamming every tick.
"""
from __future__ import annotations

from core.briefing import _fix_feminine_grammar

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
#: How long after the scheduled time a morning briefing may still be sent.
#: Covers a late start or a restart shortly after waking; past it the day is
#: marked done instead, because a "morning" briefing at 21:00 is noise, not a
#: briefing. Override with ZARA_BRIEFING_WINDOW_H.
try:
    _BRIEFING_WINDOW_H = max(1, int(os.environ.get("ZARA_BRIEFING_WINDOW_H", "4")))
except (TypeError, ValueError):
    _BRIEFING_WINDOW_H = 4
_OVERNIGHT_LOOKBACK_H = 16
#: Throttle for retrying a hung/failed briefing within the day's window.
#: A failed attempt records `last_briefing_attempt_ts` (NOT the day marker),
#: so we retry after this long rather than every tick. Paired with
#: mark-after-send so a hang can never silently lose the whole day.
try:
    _ATTEMPT_THROTTLE_S = max(60, int(os.environ.get(
        "ZARA_BRIEFING_ATTEMPT_THROTTLE_S", "600")))
except (TypeError, ValueError):
    _ATTEMPT_THROTTLE_S = 600
_ATTEMPT_KEY = "last_briefing_attempt_ts"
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
    """One-line current weather. Single source of truth: core/briefing."""
    try:
        from core.briefing import weather_line
        return weather_line()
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


# ---------------------------------------------------------------------------
# compose + send
# ---------------------------------------------------------------------------

def _compose_raw(reflection: str, weather: str, reminders: list[str],
                 results: list[str],
                 shared: list[tuple[str, list[str]]] | None = None) -> str:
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
    for title, lines in (shared or []):
        parts.append(f"{title}:\n" + "\n".join(f"- {l}" for l in lines))
    return "\n\n".join(parts)


def _shared_sections_safe(surface: str = "telegram") -> list[tuple[str, list[str]]]:
    try:
        from core.briefing import shared_sections
        return shared_sections(surface)
    except Exception as e:
        logger.debug(f"morning: shared sections failed: {e}")
        return []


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
                    "Under 150 words. Vary it FRESH every single day: never open two "
                    "mornings running with the same greeting+place+temperature "
                    "sentence, never reuse your closing/sign-off line from a prior "
                    "day, and vary the sentence order. If only the weather numbers "
                    "changed, say it with a different structure and angle anyway. "
                    "do not copy your own past briefings' phrasing word-for-word, "
                    "especially the 'Suprabhat, {place}', feels-line opening or any "
                    "umbrella/chai sign-off. Never sign off by announcing that you "
                    "are present, waiting, or with him ('main yahin hoon', 'main "
                    "yahan hoon', 'tere saath hoon', 'tumhari companion banke') — "
                    "that line is banned and you have worn it out. End on the day "
                    "itself: the weather, the plan, or one practical nudge. "
                    "YOU SPEAK IN FEMININE FORM: Hindi verb endings, adjectives and "
                    "participles must be feminine (a girl speaking to Owner) — e.g. "
                    "'rahegi' not 'rahega', 'kariye'/'karegi' not 'karo', 'bhej di' "
                    "not 'bhej diya', 'peeti' not 'peete'. Never slip into masculine "
                    "grammar.")},
                {"role": "user", "content": raw},
            ],
            "stream": False,
            "options": {"temperature": 0.7, "num_ctx": 16384},
        }).encode("utf-8")
        req = Request(OLLAMA_URL, data=payload,
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=90) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        text = (body.get("message", {}) or {}).get("content", "").strip()
        text = _fix_feminine_grammar(text)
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
        return getattr(importlib.import_module("core.android_agent"),
                       "telethon_client", None)
    except Exception:
        return None


def _get_gateway():
    """The live Gateway, so briefing sections that delegate to sub-agents
    (ml_intern needs a tool registry) actually work. webhook._state is
    populated from main_v2's app_state at startup. Returns None off the
    live process, which degrades to the old news-less briefing."""
    try:
        import webhook
        return webhook._state.get("gateway")
    except Exception:
        return None


def _split_msg(text: str, limit: int = 4000):
    """Split a long briefing into <=limit-char chunks on line boundaries
    (Telegram caps a single message at 4096)."""
    if len(text) <= limit:
        return [text]
    chunks, cur = [], ""
    for line in text.split("\n"):
        if len(cur) + len(line) + 1 > limit:
            if cur:
                chunks.append(cur)
            cur = line
        else:
            cur = (cur + "\n" + line) if cur else line
    if cur:
        chunks.append(cur)
    return chunks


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

        # The window has an END as well as a start. The old gate was only
        # "past 08:30", with nothing stopping a *morning* briefing from
        # going out at 21:00 — so whenever the bot came up late (or was
        # restarted after a quiet morning) the first tick fired one
        # immediately. Every duplicate observed had that shape: 2026-08-04
        # 20:52, 2026-08-03 19:34, 2026-07-31 14:36, each a second briefing
        # hours after the real 08:30 one.
        #
        # Past the window we mark the day DONE rather than just skipping, so
        # the next tick doesn't re-evaluate this every minute until midnight.
        start_min = hh * 60 + mm
        now_min = now.hour * 60 + now.minute
        if now_min - start_min > _BRIEFING_WINDOW_H * 60:
            memory._meta_set(0, _META_KEY, today)
            logger.info(
                "morning: %d:%02d is past the %dh briefing window (starts "
                "%02d:%02d) — marking today done instead of sending a "
                "morning briefing this late", now.hour, now.minute,
                _BRIEFING_WINDOW_H, hh, mm)
            return " briefing-window-passed"
        from core.config import ALLOWED_CHAT_IDS
        if not ALLOWED_CHAT_IDS:
            return ""
        chat_id = ALLOWED_CHAT_IDS[0]
        # Throttle retries: a hung/failed compose records only the attempt
        # ts (set below), so we retry after _ATTEMPT_THROTTLE_S, not every
        # tick. The old code marked the DAY done right here -- a hang/cancel
        # between this point and the send silently lost the briefing for the
        # whole day (2026-08-13). The day marker is now written ONLY after a
        # confirmed send, at the bottom.
        try:
            last_attempt = float(memory._meta_get(0, _ATTEMPT_KEY, "0") or 0)
        except Exception:
            last_attempt = 0.0
        if now.timestamp() - last_attempt < _ATTEMPT_THROTTLE_S:
            return ""  # recent attempt - wait for the throttle to elapse
        client = _get_client()
        if client is None:
            return ""  # not marked - retry next tick once client is up
        # Record the attempt BEFORE composing (a hang here throttles the next
        # tick), but do NOT mark the day done -- that happens only on success.
        memory._meta_set(0, _ATTEMPT_KEY, str(now.timestamp()))

        reflection = ""
        try:
            reflection = memory._meta_get(chat_id, "morning_reflection", "")
            if reflection:
                memory._meta_set(chat_id, "morning_reflection", "")
        except Exception:
            pass

        from core.briefing import compose_briefing_cached
        intro, sections = await compose_briefing_cached(
            gateway=_get_gateway(), reflection=reflection, include_news=True,
            surface="telegram")
        text = intro
        msg = f"\U0001F305 {intro}"
        for _title, _body in sections:
            msg += f"\n\n{_title}:\n{_body}"
        for _chunk in _split_msg(msg):
            await client.send_message(chat_id, _chunk)
        try:
            memory.add(chat_id, "assistant", f"[Morning briefing] {text}")
        except Exception:
            pass
        # Mark the day done ONLY now, after the send succeeded. A hang or
        # failure above must not mark the day (mark-after-send).
        memory._meta_set(0, _META_KEY, today)
        logger.info(f"morning: briefing sent to {chat_id} ({len(msg)} chars)")
        return " briefing-sent"
    except Exception as e:
        logger.exception(f"morning briefing failed: {e}")
        return " briefing-error"
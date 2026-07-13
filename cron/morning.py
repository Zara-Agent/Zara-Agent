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


def _shared_sections_safe() -> list[tuple[str, list[str]]]:
    try:
        from core.briefing import shared_sections
        return shared_sections()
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
        weather, reminders, results, shared = await asyncio.gather(
            loop.run_in_executor(None, _weather_line),
            loop.run_in_executor(None, _todays_reminders, chat_id),
            loop.run_in_executor(None, _overnight_agent_results),
            loop.run_in_executor(None, _shared_sections_safe),
        )
        try:
            from core.tasks import pending_lines as _pending
            tasks_lines = _pending()
        except Exception:
            tasks_lines = []
        # Warm Hinglish greeting from gemma over the soft bits (reflection +
        # weather), then the FULL structured detail appended verbatim so nothing
        # is lost. The old path fed EVERYTHING to gemma with an "a chat message"
        # cap, so it shrank the whole briefing — that is why TG looked tiny next
        # to Discord's detailed one.
        intro_raw = "\n\n".join(x for x in [reflection, weather] if x) or "Good morning!"
        text = await loop.run_in_executor(None, _rephrase_blocking, intro_raw)
        detail = []
        if tasks_lines:
            detail.append("📝 Today's tasks:\n" + "\n".join(f"• {t}" for t in tasks_lines))
        if reminders:
            detail.append("⏰ Today's reminders:\n" + "\n".join(f"• {r}" for r in reminders))
        if results:
            detail.append("✅ Finished overnight:\n" + "\n".join(f"• {r}" for r in results))
        for _title, _lines in (shared or []):
            detail.append(f"{_title}:\n" + "\n".join(f"• {l}" for l in _lines))
        msg = f"🌅 {text}"
        if detail:
            msg += "\n\n" + "\n\n".join(detail)
        for _chunk in _split_msg(msg):
            await client.send_message(chat_id, _chunk)
        try:
            memory.add(chat_id, "assistant", f"[Morning briefing] {text}")
        except Exception:
            pass
        logger.info(f"morning: briefing sent to {chat_id} ({len(msg)} chars)")
        return " briefing-sent"
    except Exception as e:
        logger.exception(f"morning briefing failed: {e}")
        return " briefing-error"

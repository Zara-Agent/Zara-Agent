"""cron/memory_jobs.py — the idle-cron job for the memory layer.

This module is the Phase-8 piece: a single job that runs every
6h and:

  1. Reads ``last_user_activity`` (set by ``ConversationMemory.add``
     on every user turn — Phase 2), ``last_maint_ts``, and
     ``last_nudge_ts`` from ``ConversationMemory.meta``.
  2. If the user has been idle for > 24h AND we haven't pushed the
     archive in > 24h:
       - call ``archive_to_github(store, prune_after_push=True)``
       - on success, write a 1-line daily summary to the day file
         (using ``MODEL`` cloud), and bump ``last_maint_ts``.
       - on failure, debounce: send a TG nudge to ALLOWED_CHAT_IDS[0]
         only if (a) we're not in quiet hours (23-08) AND
         (b) ``now - last_nudge_ts > 48h``. Bump ``last_nudge_ts``
         on send.

This module exposes a single ``tick_memory_idle()`` coroutine, set
up the same way as the other cron tick functions.

Singletons are set by ``bootstrap()``.  ``main_v2`` (Stage 4d) calls
``bootstrap(memory_store=store)`` at startup.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Optional

from .job import Job, QuietHours, RetryPolicy
from memory_layer.archive import archive_to_github
from memory_layer.format import render_turn_block

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Singletons (set by bootstrap())
# ---------------------------------------------------------------------------

_memory = None           # ConversationMemory (for meta key/value table)
_memory_store = None     # Store (for archive)
_telethon_client = None  # for the TG nudge
_bootstrap_done = False

# Constants for the idle policy
IDLE_AFTER_HOURS = 24
MAINT_EVERY_HOURS = 24
NUDGE_DEBOUNCE_HOURS = 48
QUIET_START = 23
QUIET_END = 8


def bootstrap(memory, memory_store, telethon_client=None) -> None:
    """Wire the singletons.  Idempotent.

    `memory` is the existing ``ConversationMemory`` (for meta reads).
    `memory_store` is the new ``memory_layer.store.Store``.
    `telethon_client` is the live TG client (or None in tests).
    """
    global _memory, _memory_store, _telethon_client, _bootstrap_done
    if _bootstrap_done:
        return
    _memory = memory
    _memory_store = memory_store
    _telethon_client = telethon_client
    _bootstrap_done = True
    logger.info("cron.memory_jobs: bootstrapped")


# ---------------------------------------------------------------------------
# Policy: should we fire?
# ---------------------------------------------------------------------------

def _should_fire(
    *,
    last_user_activity: float,
    last_maint_ts: float,
    last_nudge_ts: float,
    now: float,
) -> tuple[bool, str]:
    """Decide whether the idle job should archive (and possibly nudge)
    right now.

    Returns ``(should_fire_archive, reason)``.  ``should_fire_archive``
    is True if BOTH the user is idle >24h AND the last archive was
    >24h ago.
    """
    idle_h = (now - last_user_activity) / 3600 if last_user_activity else 0
    maint_h = (now - last_maint_ts) / 3600 if last_maint_ts else 0
    if idle_h < IDLE_AFTER_HOURS:
        return False, f"user not idle ({idle_h:.1f}h)"
    if maint_h < MAINT_EVERY_HOURS:
        return False, f"maint recent ({maint_h:.1f}h)"
    return True, "idle+stale"


def _is_quiet(hour: int) -> bool:
    """Quiet hours 23-08.  Crosses midnight."""
    if QUIET_START == QUIET_END:
        return False
    if QUIET_START < QUIET_END:
        return QUIET_START <= hour < QUIET_END
    return hour >= QUIET_START or hour < QUIET_END


# ---------------------------------------------------------------------------
# Side effects
# ---------------------------------------------------------------------------

async def _send_telegram(chat_id: int, text: str) -> bool:
    """Send a TG message via the injected client.  Returns True on
    success, False on any failure.  Never raises."""
    if _telethon_client is None:
        logger.debug("nudge skipped: no telethon client")
        return False
    try:
        await _telethon_client.send_message(chat_id, text)
        return True
    except Exception as e:
        logger.warning(f"nudge send failed: {e}")
        return False


async def _write_daily_summary() -> Optional[str]:
    """Write a 1-line daily summary to today's day file.  Returns
    the summary text, or None on failure.

    Uses the existing ``MODEL`` env var (cloud).  If the call fails
    (offline / 4xx / 5xx), we don't write anything.
    """
    if _memory_store is None:
        return None
    import os
    model = os.environ.get("MODEL", "")
    if not model:
        return None
    try:
        import requests
        # Use a tiny direct call — we don't need ollama here, just one
        # short completion.  The memory layer's whole point is that
        # we already have the LLM configured elsewhere.
        # Pull last 20 turns to summarize
        entries = []
        for e in _memory_store.iter_entries():
            entries.append(e)
            if len(entries) >= 20:
                break
        if not entries:
            return None
        joined = "\n".join(
            f"[{e.day} {e.ts_iso[-8:]}] {e.role}: {e.preview}"
            for e in entries
        )
        # try the same chat URL as the rest of the system
        from core.config import OLLAMA_URL
        # OLLAMA_URL might be /api/chat or base; use the base
        url = OLLAMA_URL.rstrip("/").removesuffix("/api/chat") + "/api/generate"
        payload = {
            "model": model,
            "prompt": (
                "Summarize these recent turns into 1-2 sentences "
                "for an end-of-day memory entry. Keep the user "
                "('Owner') as the subject. No preamble.\n\n"
                f"{joined}"
            ),
            "stream": False,
            "options": {"num_predict": 200, "temperature": 0.3},
        }
        r = requests.post(url, json=payload, timeout=30)
        r.raise_for_status()
        data = r.json()
        summary = (data.get("response") or "").strip()
        if not summary:
            return None
        # Write a "## Summary" section to today's day file
        now = datetime.utcnow()
        day = now.strftime("%Y-%m-%d")
        ts = now.strftime("%Y-%m-%dT%H:%M:%S")
        block = f"\n## Summary ({ts})\n{summary}\n"
        # append to the day file (or create it)
        from memory_layer.paths import day_path
        path = day_path(day)
        with open(path, "a", encoding="utf-8") as f:
            f.write(block)
        return summary
    except Exception as e:
        logger.warning(f"daily summary failed: {e}")
        return None


# ---------------------------------------------------------------------------
# The tick function
# ---------------------------------------------------------------------------

async def tick_memory_idle() -> str:
    """Fire the idle cron.  Returns a short status string for logs.

    Behavior:
      1. Read meta from ConversationMemory.
      2. If we should archive, do it.
      3. On archive success, write a daily summary, bump last_maint_ts.
      4. On archive failure (or any error), consider sending a TG nudge
         to ALLOWED_CHAT_IDS[0] — debounced 48h, respects quiet hours.
    """
    if _memory is None or _memory_store is None:
        return "skipped (not bootstrapped)"
    try:
        now = time.time()
        last_user_activity = _memory.get_last_user_activity(0)  # chat_id=0 is the global
        last_maint_ts = _meta_get_float("last_maint_ts")
        last_nudge_ts = _meta_get_float("last_nudge_ts")
        should, reason = _should_fire(
            last_user_activity=last_user_activity,
            last_maint_ts=last_maint_ts,
            last_nudge_ts=last_nudge_ts,
            now=now,
        )
        if not should:
            return f"skip ({reason})"

        # 1. archive
        result = archive_to_github(
            _memory_store, prune_after_push=True,
        )
        if result.error:
            # archive reported a clean error (e.g. PII blocked). Send
            # a nudge if we're allowed to.
            await _maybe_nudge_on_failure(now, f"archive: {result.error}")
            return f"archive-error ({result.error})"

        # 2. summary
        summary = await _write_daily_summary()
        _meta_set("last_maint_ts", str(now))

        # 3. nudge only on failure → no nudge here
        return f"ok (archived sha={result.commit_sha} summary={'yes' if summary else 'no'})"
    except Exception as e:
        # On any unexpected error, consider sending a nudge (debounced).
        logger.exception("tick_memory_idle failed")
        await _maybe_nudge_on_failure(now, f"{type(e).__name__}: {e}")
        return f"err ({e})"


async def _maybe_nudge_on_failure(now: float, reason: str) -> None:
    """If the user is non-quiet and we haven't nudged in 48h, send
    a TG message to ``ALLOWED_CHAT_IDS[0]``.  Never raises."""
    try:
        last_nudge_ts = _meta_get_float("last_nudge_ts")
        hour = datetime.now().hour
        if _is_quiet(hour):
            return
        if last_nudge_ts and (now - last_nudge_ts) < NUDGE_DEBOUNCE_HOURS * 3600:
            return
        from core.config import ALLOWED_CHAT_IDS
        if not ALLOWED_CHAT_IDS:
            return
        sent = await _send_telegram(
            ALLOWED_CHAT_IDS[0],
            f"⚠️ memory idle job failed: {reason}",
        )
        if sent:
            _meta_set("last_nudge_ts", str(now))
    except Exception as ee:
        logger.debug(f"nudge path also failed: {ee}")


# ---------------------------------------------------------------------------
# Job factory
# ---------------------------------------------------------------------------

def memory_idle_job() -> Job:
    """The idle-cron Job instance.  Wired into default_jobs() by
    jobs.py."""
    return Job(
        name="memory_idle",
        schedule="@every 6h",
        callable="cron.memory_jobs:tick_memory_idle",
        description=(
            "If user has been idle >24h and archive hasn't pushed >24h, "
            "archive + write daily summary. On failure, debounce a "
            "TG nudge (48h) respecting quiet hours."
        ),
        timeout_seconds=300.0,
        retry=RetryPolicy(max_attempts=1),
        quiet=QuietHours(start_hour=QUIET_START, end_hour=QUIET_END),
        tags=["memory", "idle", "background"],
    )


# ---------------------------------------------------------------------------
# Meta helpers (mirror ConversationMemory._meta_get/_meta_set)
# ---------------------------------------------------------------------------

def _meta_get_float(key: str) -> float:
    """Read a meta key, return float (epoch).  0.0 if missing/garbage."""
    if _memory is None:
        return 0.0
    try:
        v = _memory._meta_get(0, key)
    except Exception:
        return 0.0
    if not v:
        return 0.0
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _meta_set(key: str, value: str) -> None:
    if _memory is None:
        return
    try:
        _memory._meta_set(0, key, value)
    except Exception as e:
        logger.debug(f"_meta_set({key}) failed: {e}")

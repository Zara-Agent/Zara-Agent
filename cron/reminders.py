"""
reminders — user-defined recurring reminders driven by the cron Runner.

A reminder is a dict::

    {id, chat_id, schedule, text, next_fire, created_at, enabled}

The ``user_reminders`` cron job (``@every 1m``) calls :func:`tick`, which
fires any reminder whose ``next_fire`` has passed, sends its ``text`` to
its chat via Telethon, and reschedules using the same cron/``@every``
schedule.

Why a single polling job instead of one Job per reminder?  The cron
``Job`` model's callables take no arguments (the Runner calls ``fn()``),
so there's no way to attach a per-reminder ``(chat_id, text)`` to a Job.
One tick that scans a small JSON store sidesteps that cleanly and keeps
the reminder set human-inspectable at ``~/.agent_data/reminders.json``.

The Telethon client is injected by ``main_v2`` (``reminders.telethon_client
= client``), the same module-global pattern ``proactive.py`` uses.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from .schedule import parse_schedule, next_fire_after, CronError

# One-shot schedule forms (fire once, then delete):
#   @in 30m / @in 2h / @in 1d
#   @at 17:00  (today, or tomorrow if already past)
#   @at 2026-06-09T17:00  (ISO)
_IN_RE = re.compile(r"^@in\s+(\d+)\s*([mhd])$", re.IGNORECASE)
_AT_RE = re.compile(r"^@at\s+(.+)$", re.IGNORECASE)
_HHMM_RE = re.compile(r"^(\d{1,2}):(\d{2})$")

logger = logging.getLogger(__name__)

# Injected by main_v2 at startup (same pattern as proactive.telethon_client).
telethon_client = None  # type: ignore

_STORE_PATH = Path.home() / ".agent_data" / "reminders.json"


def _store_path() -> Path:
    return _STORE_PATH


def _load() -> list[dict]:
    p = _store_path()
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        logger.exception("reminders: failed to read store; treating as empty")
        return []


def _save(items: list[dict]) -> None:
    p = _store_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(items, indent=2), encoding="utf-8")
    tmp.replace(p)


def _compute_next_fire(schedule: str, after: Optional[float] = None) -> float:
    """Next fire timestamp for a cron/``@every`` schedule.  Raises
    :class:`CronError` if the schedule is invalid."""
    sched = parse_schedule(schedule)
    base = datetime.fromtimestamp(after) if after else datetime.now()
    return next_fire_after(base, sched).timestamp()


def _parse_oneshot(schedule: str) -> Optional[float]:
    """If ``schedule`` is a one-shot form (@in / @at), return the fire
    timestamp; otherwise None (caller treats it as a recurring cron)."""
    s = schedule.strip()
    m = _IN_RE.match(s)
    if m:
        n = int(m.group(1))
        unit = m.group(2).lower()
        delta = {"m": timedelta(minutes=n), "h": timedelta(hours=n),
                 "d": timedelta(days=n)}[unit]
        return (datetime.now() + delta).timestamp()
    m = _AT_RE.match(s)
    if m:
        spec = m.group(1).strip()
        now = datetime.now()
        hm = _HHMM_RE.match(spec)
        if hm:
            h, mi = int(hm.group(1)), int(hm.group(2))
            dt = now.replace(hour=h, minute=mi, second=0, microsecond=0)
            if dt <= now:
                dt = dt + timedelta(days=1)  # next occurrence
            return dt.timestamp()
        try:
            return datetime.fromisoformat(spec).timestamp()
        except Exception:
            raise CronError(f"could not read one-time time {spec!r} (use HH:MM or ISO)")
    return None


# ---------------------------------------------------------------------------
# CRUD (called by the gateway skills)
# ---------------------------------------------------------------------------

def add_reminder(chat_id: int, schedule: str, text: str) -> dict:
    """Validate ``schedule``, store a reminder for ``chat_id``, return it.

    Raises :class:`CronError` for a bad schedule, ``ValueError`` for empty
    text — the caller (skill) turns these into a friendly error string.
    """
    if not text or not text.strip():
        raise ValueError("reminder text is empty")
    from cron.nl_schedule import normalize_schedule
    schedule = normalize_schedule((schedule or "").strip())
    oneshot = _parse_oneshot(schedule)   # raises CronError on bad @at
    if oneshot is not None:
        next_fire = oneshot
        once = True
    else:
        next_fire = _compute_next_fire(schedule)  # validates recurring schedule
        once = False
    item = {
        "id": uuid.uuid4().hex[:8],
        "chat_id": int(chat_id),
        "schedule": schedule,
        "text": text.strip(),
        "next_fire": next_fire,
        "once": once,
        "created_at": time.time(),
        "enabled": True,
    }
    items = _load()
    items.append(item)
    _save(items)
    logger.info(
        f"reminders: added {item['id']} for chat {chat_id} "
        f"({schedule!r}): {item['text']!r}"
    )
    return item


def list_reminders(chat_id: Optional[int] = None) -> list[dict]:
    """All reminders, or just one chat's when ``chat_id`` is given."""
    items = _load()
    if chat_id is not None:
        items = [r for r in items if r.get("chat_id") == int(chat_id)]
    return items


def snooze_reminder(reminder_id: str, minutes: int = 10,
                    chat_id: Optional[int] = None) -> bool:
    """Push a reminder's next fire forward by ``minutes``. Re-enables a
    disabled one. Returns True if found+updated."""
    if minutes <= 0:
        minutes = 10
    items = _load()
    hit = False
    for r in items:
        if r.get("id") != reminder_id:
            continue
        if chat_id is not None and r.get("chat_id") != int(chat_id):
            continue
        base = max(time.time(), r.get("next_fire", 0))
        r["next_fire"] = base + minutes * 60
        r["enabled"] = True
        hit = True
        break
    if hit:
        _save(items)
        logger.info(f"reminders: snoozed {reminder_id} by {minutes}m")
    return hit


def cancel_reminder(reminder_id: str, chat_id: Optional[int] = None) -> bool:
    """Delete a reminder by id.  When ``chat_id`` is given, only deletes
    if it belongs to that chat (so one chat can't cancel another's).
    Returns True if something was removed."""
    items = _load()
    before = len(items)

    def drop(r: dict) -> bool:
        if r.get("id") != reminder_id:
            return False
        if chat_id is not None and r.get("chat_id") != int(chat_id):
            return False
        return True

    items = [r for r in items if not drop(r)]
    if len(items) < before:
        _save(items)
        logger.info(f"reminders: cancelled {reminder_id}")
        return True
    return False


# ---------------------------------------------------------------------------
# Tick (the cron callable)
# ---------------------------------------------------------------------------

#: Consecutive send failures before a reminder is disabled. A
#: permanently unreachable chat would otherwise re-fire every
#: minute forever, now that a failure no longer drops it.
_MAX_SEND_FAILS = 3


async def tick() -> str:
    """Cron callable: fire any due reminders, reschedule recurring ones.
    Also rides the scheduled-agents + daily health watchdog on the same
    1-minute tick — those calls run whether or not there are user
    reminders, so the auth/power watchdogs stay live. (2026-07-24: the
    old early-return-on-empty-items short-circuited the watchdog and
    the health probe went silently stale.)"""
    items = _load()
    now = time.time()
    fired = 0
    changed = False
    drop_ids: list[str] = []

    # Collect what is due. NOT coroutines: an un-awaited coroutine leaks a
    # RuntimeWarning if we ever decide to skip one.
    due: list[tuple[dict, int, str]] = []
    for r in items:
        if not r.get("enabled", True):
            continue
        if now < r.get("next_fire", 0):
            continue
        chat_id = r.get("chat_id")
        text = r.get("text", "")
        if telethon_client is None or chat_id is None:
            logger.warning(
                f"reminders: no telethon_client; cannot fire {r.get('id')}"
            )
            continue
        due.append((r, int(chat_id), text))

    # Send BEFORE persisting. _save() used to run first, so a one-shot was
    # deleted and a recurring one advanced whether or not the send landed --
    # a failure lost the reminder outright with nothing left to retry.
    results = []
    if due:
        results = await asyncio.gather(
            *(telethon_client.send_message(cid, f"⏰ {txt}")
              for _r, cid, txt in due),
            return_exceptions=True)

    for (r, _cid, _txt), outcome in zip(due, results):
        if isinstance(outcome, BaseException):
            # exc_info explicitly: logger.exception() outside an except block
            # records "NoneType: None" and no traceback, and the old message
            # did not even name which reminder failed.
            fails = int(r.get("fail_count", 0)) + 1
            r["fail_count"] = fails
            changed = True
            logger.error("reminders: send failed for %r (attempt %d): %s",
                         r.get("id"), fails, outcome,
                         exc_info=(type(outcome), outcome,
                                   outcome.__traceback__))
            if fails >= _MAX_SEND_FAILS:
                r["enabled"] = False
                logger.error(
                    "reminders: %r disabled after %d consecutive send "
                    "failures — re-enable it once the chat is reachable",
                    r.get("id"), fails)
            # next_fire untouched: it stays due and retries on the next tick.
            continue

        fired += 1
        if r.pop("fail_count", None) is not None:
            changed = True
        if r.get("once"):
            # One-shot: fire once, then delete. Only now that it HAS fired.
            drop_ids.append(r.get("id"))
            changed = True
            continue
        try:
            r["next_fire"] = _compute_next_fire(r["schedule"], after=now)
            changed = True
        except CronError:
            r["enabled"] = False
            changed = True
            logger.warning(
                f"reminders: bad schedule on {r.get('id')!r}; disabled it"
            )

    if drop_ids:
        items = [r for r in items if r.get("id") not in drop_ids]
    if changed:
        _save(items)

    rem_status = f"fired {fired}" if fired else "none due"

    # Ride the same 1-minute job to drive scheduled-AGENT tasks (run an
    # agent on a schedule + deliver its real output), so adding that
    # feature doesn't require a new default job / cron.db reseed.
    try:
        from cron import scheduled_agents as _sa
        sa_status = await _sa.tick()
    except Exception:
        logger.exception("reminders: scheduled_agents tick failed")
        sa_status = "agents:error"

    # Ride the same tick for the daily health self-check (internally gated
    # to ~once/24h) — alerts Owner only when something is silently broken.
    try:
        from cron import health_check as _hc
        hc_status = await _hc.tick()
    except Exception:
        logger.exception("reminders: health_check tick failed")
        hc_status = "health:error"
    return f"reminders: {rem_status} | agents: {sa_status} | health: {hc_status}"

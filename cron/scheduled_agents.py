"""
scheduled_agents — recurring jobs that actually RUN a sub-agent on a
schedule and deliver its real output to the chat.

This is the missing piece behind "tell Zoya and Nova to give me tech/ML
news at 10am and 10pm daily". The reminder system (``cron/reminders.py``)
can only send a static text string at fire time — so a "daily news"
request became a 10am ping reading "ask zoya to give daily news" instead
of actual news. A scheduled-agent task stores ``{agent, task}`` and, when
due, invokes that sub-agent through the gateway and delivers the result.

A task is a dict::

    {id, chat_id, schedule, agent, task, next_fire, once, created_at, enabled}

The ``user_reminders`` cron job (``@every 1m``) already ticks every
minute; ``cron.reminders.tick`` calls :func:`tick` here too, so we ride
the existing job and avoid a cron.db reseed (the SEED GOTCHA).

On fire we run the agent in a BACKGROUND asyncio task (a coder/researcher
run takes 30–120s; the 1-minute tick must not block) which delivers a
clean, Zara-framed result via Telethon when it finishes.

Two module globals are injected by ``main_v2`` at startup, the same
pattern as ``reminders.telethon_client``:
    scheduled_agents.telethon_client = client
    scheduled_agents.gateway         = gw
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from .schedule import parse_schedule, next_fire_after, CronError

logger = logging.getLogger(__name__)

# Injected by main_v2 at startup.
telethon_client = None  # type: ignore
gateway = None  # type: ignore

# Background run handles, so the event loop doesn't GC an in-flight run.
_running: set = set()

_STORE_PATH = Path.home() / ".agent_data" / "scheduled_agents.json"

# Canonical agents a scheduled task may target (pet names resolved by the
# SubAgentRunner). Keeps a typo'd agent from silently creating dead tasks.
_VALID_AGENTS = {"coder", "reasoner", "researcher", "recruiter", "ml_intern"}
_PET_TO_CANON = {
    "rhea": "coder", "sia": "reasoner", "zoya": "researcher",
    "myra": "recruiter", "nova": "ml_intern",
}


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
        logger.exception("scheduled_agents: failed to read store; treating as empty")
        return []


def _save(items: list[dict]) -> None:
    p = _store_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(items, indent=2), encoding="utf-8")
    tmp.replace(p)


def _resolve_agent(agent: str) -> Optional[str]:
    a = (agent or "").strip().lower()
    a = _PET_TO_CANON.get(a, a)
    return a if a in _VALID_AGENTS else None


def _compute_next_fire(schedule: str, after: Optional[float] = None) -> float:
    sched = parse_schedule(schedule)
    base = datetime.fromtimestamp(after) if after else datetime.now()
    return next_fire_after(base, sched).timestamp()


# ---------------------------------------------------------------------------
# CRUD (called by the gateway skills)
# ---------------------------------------------------------------------------

def add_task(chat_id: int, schedule: str, agent: str, task: str) -> dict:
    """Validate + store a scheduled-agent task, return it.

    Raises :class:`CronError` for a bad schedule and ``ValueError`` for a
    bad agent / empty task — the calling skill turns these into a friendly
    error string.
    """
    canon = _resolve_agent(agent)
    if canon is None:
        raise ValueError(
            f"unknown agent {agent!r} — pick one of: coder/Rhea, "
            f"reasoner/Sia, researcher/Zoya, recruiter/Myra, ml_intern/Nova")
    if not task or not task.strip():
        raise ValueError("task is empty")
    schedule = (schedule or "").strip()
    next_fire = _compute_next_fire(schedule)  # validates the schedule
    item = {
        "id": uuid.uuid4().hex[:8],
        "chat_id": int(chat_id),
        "schedule": schedule,
        "agent": canon,
        "task": task.strip(),
        "next_fire": next_fire,
        "once": False,
        "created_at": time.time(),
        "enabled": True,
    }
    items = _load()
    items.append(item)
    _save(items)
    logger.info(
        f"scheduled_agents: added {item['id']} for chat {chat_id} "
        f"({schedule!r} → {canon}): {item['task']!r}")
    return item


def list_tasks(chat_id: Optional[int] = None) -> list[dict]:
    items = _load()
    if chat_id is not None:
        items = [r for r in items if r.get("chat_id") == int(chat_id)]
    return items


def cancel_task(task_id: str, chat_id: Optional[int] = None) -> bool:
    items = _load()
    before = len(items)

    def drop(r: dict) -> bool:
        if r.get("id") != task_id:
            return False
        if chat_id is not None and r.get("chat_id") != int(chat_id):
            return False
        return True

    items = [r for r in items if not drop(r)]
    if len(items) < before:
        _save(items)
        logger.info(f"scheduled_agents: cancelled {task_id}")
        return True
    return False


# ---------------------------------------------------------------------------
# Fire
# ---------------------------------------------------------------------------

async def _run_and_deliver(item: dict) -> None:
    """Run the task's sub-agent and deliver a clean, Zara-framed result."""
    from agents.subagent_base import SubAgentRunner, deliver_agent_result

    chat_id = item.get("chat_id")
    agent = item.get("agent")
    task = item.get("task", "")
    if gateway is None:
        logger.warning("scheduled_agents: no gateway injected; cannot run agent")
        return
    try:
        # quiet=True: a scheduled briefing delivers the final report only,
        # not per-query progress spam (researcher honours this flag).
        result = await SubAgentRunner.run(
            agent, task, {"gateway": gateway, "quiet": True}, chat_id)
    except Exception as e:
        logger.exception(f"scheduled_agents: run failed for {item.get('id')}")
        result = type("R", (), {"output": f"the run failed: {e}",
                                "status": "error", "files": []})()
    # archive the result like interactive delegation does (best-effort).
    # save_result takes the output STRING (+ status/files), not the result.
    try:
        from core import agent_workspace as _aw
        _aw.save_result(
            agent, task, getattr(result, "output", "") or "",
            status=getattr(result, "status", "success"),
            files=getattr(result, "files", None) or [])
    except Exception:
        pass
    if telethon_client is None or not chat_id:
        logger.warning(
            f"scheduled_agents: no telethon/chat to deliver {item.get('id')}")
        return
    for fpath in (getattr(result, "files", None) or []):
        try:
            await telethon_client.send_file(int(chat_id), fpath)
        except Exception:
            logger.warning(f"scheduled_agents: file send failed {fpath}")
    # Long briefings (Nova's ML brief, Zoya's roundup) deliver as a .md
    # file attachment, not a wall of chunked messages.
    await deliver_agent_result(
        telethon_client, int(chat_id), agent,
        getattr(result, "output", ""),
        getattr(result, "status", "success"))


def _spawn(item: dict) -> None:
    import asyncio
    t = asyncio.create_task(_run_and_deliver(item))
    _running.add(t)
    t.add_done_callback(_running.discard)


async def tick() -> str:
    """Cron callable (driven by cron.reminders.tick): fire any due
    scheduled-agent tasks in the background and reschedule them."""
    items = _load()
    if not items:
        return "no scheduled agents"
    now = time.time()
    fired = 0
    changed = False
    for r in items:
        if not r.get("enabled", True):
            continue
        if now < r.get("next_fire", 0):
            continue
        _spawn(dict(r))   # copy: the stored dict gets rescheduled below
        fired += 1
        try:
            r["next_fire"] = _compute_next_fire(r["schedule"], after=now)
            changed = True
        except CronError:
            r["enabled"] = False
            changed = True
            logger.warning(
                f"scheduled_agents: bad schedule on {r.get('id')!r}; disabled")
    if changed:
        _save(items)
    return f"fired {fired}" if fired else "none due"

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

import asyncio
import json
import logging
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

import re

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
    # 2026-11-13: "send Nova's brief now" became a recurring '@every 1m' task
    # that re-ran and re-delivered every minute. A recurring agent task may
    # not fire more often than every 15 minutes; one-off requests belong to
    # run_agent / delegate, not the scheduler.
    if (next_fire is not None
            and _compute_next_fire(schedule, after=next_fire) - next_fire < 15 * 60):
        raise ValueError(
            "that schedule fires more than once every 15 minutes -- too often for an "
            "agent task. To get something sent NOW, ask the agent directly (no schedule); "
            "to repeat it, use a schedule like 'every day 10:00'.")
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

# A scheduled task whose answer depends on the outside world. Such a task
# CANNOT be answered without a tool call, so a run that used zero tools has
# necessarily made its answer up.
_NEEDS_RESEARCH_RX = re.compile(
    r"\b(news|research|latest|search|briefing|brief|papers?|"
    r"announcements?|release[sd]?|updates?|headlines?)\b", re.I)


def _untrustworthy(result, task: str) -> Optional[str]:
    """Why this run must not be delivered as a briefing, or None if it's fine.

    Measured 2026-08-06 10:00: qwen3.5:cloud returned HTTP 500, the gateway
    degraded to the local 0.6b model *with tool definitions dropped on
    purpose* (correct for interactive chat -- "answer honestly while the cloud
    is down"), and that model answered "the biggest ML/AI research news is the
    latest breakthrough in quantum machine learning. Let me know if you need
    more details!" -- 145 confident, entirely invented characters, archived as
    status=success and delivered to Owner as his briefing.

    Non-empty text is therefore NOT evidence a run worked. For a task about
    the outside world, the tool count is.
    """
    out = (getattr(result, "output", "") or "").strip()
    if not out:
        return "empty output"
    if getattr(result, "status", "success") == "error":
        return "status=error"
    # Only an explicit 0 counts. tool_calls is None for every agent that does
    # not report tool usage (researcher calls deep_research directly rather
    # than through the agent loop, so it has no tool count to give), and
    # treating that None as 0 would flag every one of its runs as fabricated.
    tc = getattr(result, "tool_calls", None)
    if tc == 0 and _NEEDS_RESEARCH_RX.search(task or ""):
        return ("no tool calls on a task about current events — the model "
                "answered from training data")
    return None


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
            agent, task, {"gateway": gateway, "quiet": True, "no_chat_context": True}, chat_id)

        # One retry when the run can't be trusted. SubAgentRunner.run already
        # walks a fallback MODEL ladder, but only when _looks_empty() fires --
        # a confident fabrication from the degraded local model sails straight
        # past it. A fresh run re-enters that ladder from the top, which on a
        # transient cloud 500 is usually enough. These tasks fire twice a day,
        # so one retry is cheap next to a wrong or missing briefing.
        _why = _untrustworthy(result, task)
        if _why:
            logger.warning(
                "scheduled_agents: %s run not trustworthy (%s) — retrying once "
                "(task %s)", agent, _why, item.get("id"))
            await asyncio.sleep(20)
            result = await SubAgentRunner.run(
                agent, task, {"gateway": gateway, "quiet": True, "no_chat_context": True}, chat_id)
    except Exception as e:
        logger.exception(f"scheduled_agents: run failed for {item.get('id')}")
        result = type("R", (), {"output": f"the run failed: {e}",
                                "status": "error", "files": []})()
    # Verdict AFTER the retry. A run that still can't be trusted is recorded
    # and delivered as a failure -- never as a briefing. Owner's standing rule
    # is that Zara must be straight with him when something doesn't work
    # rather than invent something plausible; archiving a fabrication as
    # status=success violates that twice over, because the fake briefing then
    # becomes the memory of what happened that day.
    _why = _untrustworthy(result, task)
    if _why:
        logger.error(
            "scheduled_agents: %s STILL not trustworthy after retry (%s) — "
            "reporting failure instead of delivering (task %s)",
            agent, _why, item.get("id"))
        # Archive the REAL output under status=error, and send Owner the
        # honest note. An earlier version overwrote the output before
        # archiving, which destroyed the only evidence of what the model
        # actually said -- exactly what you need to tell a true catch from a
        # false positive after the fact.
        _rejected = (getattr(result, "output", "") or "").strip()
        try:
            from core import agent_workspace as _aw
            _aw.save_result(
                agent, task,
                f"REJECTED as untrustworthy: {_why}\n\n--- model output ---\n{_rejected}",
                status="error", files=[])
        except Exception:
            pass
        _deliver_instead = (
            f"couldn't get you the {agent} briefing this time — {_why}. "
            f"not going to make one up.")
        result = type("R", (), {
            "output": _deliver_instead, "status": "error", "files": [],
            "tool_calls": None, "rounds": 0})()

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
    # Say what the run actually produced. On 2026-08-06 both tasks fired on
    # time and Owner received nothing, and the logs could not distinguish
    # "produced nothing" from "produced a briefing that never sent" — Nova
    # had in fact returned EMPTY after an ollama 500, while Zoya wrote a
    # 9.5KB briefing that went who-knows-where.
    _out = getattr(result, "output", "") or ""
    _status = getattr(result, "status", "success")
    logger.info(
        "scheduled_agents: %s produced status=%s chars=%d files=%d (task %s)",
        agent, _status, len(_out),
        len(getattr(result, "files", None) or []), item.get("id"))

    if not _out.strip():
        # Nothing to send. Say so loudly rather than "delivering" silence.
        logger.warning(
            "scheduled_agents: %s returned EMPTY output — nothing delivered "
            "for task %s. Upstream model failure is the usual cause.",
            agent, item.get("id"))
        return

    if telethon_client is None or not chat_id:
        logger.warning(
            f"scheduled_agents: no telethon/chat to deliver {item.get('id')}")
        return
    from agents.subagent_base import is_same_report as _same
    own_report = any(_same(f, _out) for f in (getattr(result, "files", None) or []))
    for fpath in (getattr(result, "files", None) or []):
        try:
            await telethon_client.send_file(int(chat_id), fpath)
            logger.info("scheduled_agents: sent file %s to %s", fpath, chat_id)
        except Exception:
            logger.warning(f"scheduled_agents: file send failed {fpath}")
    # Long briefings (Nova's ML brief, Zoya's roundup) deliver as a .md
    # file attachment, not a wall of chunked messages.
    #
    # This was previously unguarded, and _spawn's done-callback discards the
    # task without ever reading its exception — so a delivery that raised
    # vanished completely. That is exactly the shape of "it fired, it worked,
    # and nothing arrived".
    try:
        await deliver_agent_result(
            telethon_client, int(chat_id), agent, _out, _status,
            attach=not own_report)   # Owner: keep only the agent's own report .md
        logger.info(
            "scheduled_agents: DELIVERED %s (%d chars) to chat %s",
            agent, len(_out), chat_id)
    except Exception:
        logger.exception(
            "scheduled_agents: DELIVERY FAILED for %s -> chat %s (task %s)",
            agent, chat_id, item.get("id"))


def _spawn(item: dict) -> None:
    import asyncio

    def _done(task) -> None:
        """Read the task's exception before dropping it.

        The callback used to be a bare ``_running.discard``, which never
        touches task.exception() — so anything raised in _run_and_deliver
        was swallowed with no traceback anywhere. A scheduled briefing could
        fire, fail, and leave the cron log saying "fired 2".
        """
        _running.discard(task)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.error(
                "scheduled_agents: task %s (%s) raised: %r",
                item.get("id"), item.get("agent"), exc, exc_info=exc)

    t = asyncio.create_task(_run_and_deliver(item))
    _running.add(t)
    t.add_done_callback(_done)


async def tick() -> str:
    """Cron callable (driven by cron.reminders.tick): fire any due
    scheduled-agent tasks in the background and reschedule them."""
    try:
        from core import standing_jobs
        await standing_jobs.tick(gateway)
    except Exception as e:  # noqa: BLE001
        logger.warning("standing jobs tick failed: %s", e)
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

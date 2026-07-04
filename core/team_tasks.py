"""core/team_tasks.py — persistent task inbox for Zara's agent team.

Owner drops tasks anytime ("queue this for the team"); the team works
the queue ONE at a time in the background (cron tick), delegating among
themselves via the inline `delegate` skill, and each finished task is
delivered back to the chat it came from with the agent's real report.

Rails:
  - one task runs at a time (the Pi is not a render farm)
  - queue survives restarts (sqlite in AGENT_DATA_DIR); a task that was
    mid-run during a restart is re-queued on the next tick, not lost
  - 'auto' routes by keywords, defaulting to the reasoner (Sia), who
    can hand parts to coder/researcher/etc. herself
  - HARD RULE injected into every task: nothing may submit a job
    application on Owner's behalf, ever
"""
from __future__ import annotations

import logging
import os
import sqlite3
import time
from pathlib import Path

logger = logging.getLogger(__name__)

DB = Path(os.environ.get("AGENT_DATA_DIR", ".")) / "team_tasks.db"
OWNER_CHAT = int(os.environ.get("ZARA_OWNER_CHAT_ID", "123456789") or 0)

_HARD_RULES = (
    "\n\nHARD RULES for this task:\n"
    "- NEVER submit, send or auto-apply a job application for Owner. "
    "Scoring, drafting and reporting only.\n"
    "- Finish with a short report: what you did, what you verified, "
    "what (if anything) still needs Owner.\n"
)

_ROUTES = (
    ("coder", ("code", "bug", "fix ", "refactor", "script", "implement",
               "function", "endpoint", "compile", "error in")),
    ("researcher", ("research", "find out", "look up", "compare products",
                    "deep dive")),
    ("recruiter", ("resume", "cv ", "candidate")),
    ("ml_intern", ("train", "fine-tune", "finetune", "dataset", "model card",
                   "paper")),
)


def _conn() -> sqlite3.Connection:
    DB.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB, timeout=10)
    c.execute("PRAGMA journal_mode=WAL")
    c.execute(
        "CREATE TABLE IF NOT EXISTS tasks ("
        " id INTEGER PRIMARY KEY AUTOINCREMENT,"
        " task TEXT NOT NULL,"
        " agent TEXT NOT NULL DEFAULT 'auto',"
        " chat_id INTEGER,"
        " status TEXT NOT NULL DEFAULT 'queued',"
        " result TEXT,"
        " created REAL NOT NULL,"
        " updated REAL NOT NULL)")
    return c


def route(agent: str, task: str) -> str:
    agent = (agent or "auto").strip().lower()
    if agent != "auto":
        return agent
    low = task.lower()
    for name, keys in _ROUTES:
        if any(k in low for k in keys):
            return name
    return "reasoner"


def enqueue(task: str, agent: str = "auto",
            chat_id: int | None = None) -> tuple[int, int]:
    """Add a task; returns (task_id, position_in_queue)."""
    now = time.time()
    with _conn() as c:
        cur = c.execute(
            "INSERT INTO tasks (task, agent, chat_id, created, updated)"
            " VALUES (?,?,?,?,?)",
            (task.strip(), (agent or "auto").strip().lower(),
             chat_id or OWNER_CHAT, now, now))
        tid = cur.lastrowid
        pos = c.execute(
            "SELECT COUNT(*) FROM tasks WHERE status IN ('queued','running')"
        ).fetchone()[0]
    logger.info(f"team_tasks: queued #{tid} for {agent}: {task[:100]!r}")
    return tid, pos


def status_text() -> str:
    with _conn() as c:
        rows = c.execute(
            "SELECT id, agent, status, substr(task,1,90), updated FROM tasks"
            " WHERE status IN ('queued','running')"
            " OR updated > ?"
            " ORDER BY id", (time.time() - 48 * 3600,)).fetchall()
    if not rows:
        return "Team task queue is empty — nothing queued or run in 48h."
    lines = ["Team task queue:"]
    for tid, agent, status, task, _ in rows:
        lines.append(f"  #{tid} [{status}] ({agent}) {task}")
    return "\n".join(lines)


def _requeue_stale(c: sqlite3.Connection) -> None:
    """A 'running' row older than 30min means a restart killed the run."""
    n = c.execute(
        "UPDATE tasks SET status='queued', updated=? WHERE status='running'"
        " AND updated < ?", (time.time(), time.time() - 1800)).rowcount
    if n:
        logger.info(f"team_tasks: re-queued {n} stale running task(s)")


async def tick(gateway) -> str:
    """Cron entrypoint: run the next queued task, one at a time."""
    with _conn() as c:
        _requeue_stale(c)
        if c.execute(
                "SELECT id FROM tasks WHERE status='running'").fetchone():
            return "busy"
        row = c.execute(
            "SELECT id, task, agent, chat_id FROM tasks"
            " WHERE status='queued' ORDER BY id LIMIT 1").fetchone()
        if row is None:
            return "idle"
        tid, task, agent, chat_id = row
        c.execute("UPDATE tasks SET status='running', updated=? WHERE id=?",
                  (time.time(), tid))

    import importlib
    sab = importlib.import_module("agents.subagent_base")
    canonical = sab._AGENT_ALIASES.get(agent, route(agent, task))
    canonical = sab._AGENT_ALIASES.get(canonical, canonical)
    pet = {v: k for k, v in sab._AGENT_ALIASES.items()}.get(
        canonical, canonical).capitalize()
    context = {"gateway": gateway}
    try:
        from core.agent_workspace import workspace_for
        context["workspace"] = str(workspace_for(canonical))
    except Exception:
        pass

    logger.info(f"team_tasks: running #{tid} on {canonical}")
    try:
        result = await sab.SubAgentRunner.run(
            canonical, task + _HARD_RULES, context, chat_id)
        status = "done" if result.status == "success" else "failed"
        output = result.output or "(no output)"
    except Exception as e:
        logger.exception(f"team_tasks: #{tid} crashed: {e}")
        result, status = None, "failed"
        output = f"the run crashed: {type(e).__name__}: {e}"

    with _conn() as c:
        c.execute("UPDATE tasks SET status=?, result=?, updated=? WHERE id=?",
                  (status, output[:4000], time.time(), tid))

    # deliver the report to the chat that queued it
    try:
        client = getattr(sab, "telethon_client", None)
        if client is not None and chat_id:
            for fpath in (getattr(result, "files", None) or []):
                try:
                    await client.send_file(chat_id, fpath)
                except Exception as fe:
                    logger.warning(f"team_tasks: file send failed: {fe}")
            head = f"📥 team task #{tid} {status} — {pet} ({canonical})\n"
            await sab.deliver_agent_result(
                client, chat_id, canonical, head + output,
                "success" if status == "done" else "error")
    except Exception as de:
        logger.warning(f"team_tasks: delivery failed for #{tid}: {de}")

    # memory, so Zara can talk about it later
    try:
        store = getattr(gateway, "memory_store", None)
        if store is not None and result is not None:
            sab.save_result_to_memory(store, canonical,
                                      f"team task #{tid}: {task[:120]}", result)
    except Exception:
        pass
    return f"ran(#{tid},{status})"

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
        " updated REAL NOT NULL,"
        # How many times this task has been STARTED. _requeue_stale hands a
        # killed run back to the queue, so without a ceiling a task that
        # takes the process down with it requeues forever and the bot
        # crash-loops on it. O(1) ALTER for existing DBs.
        " attempts INTEGER NOT NULL DEFAULT 0)")
    cols = {r[1] for r in c.execute("PRAGMA table_info(tasks)")}
    if "attempts" not in cols:
        c.execute("ALTER TABLE tasks ADD COLUMN attempts INTEGER NOT NULL"
                  " DEFAULT 0")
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
    logger.info(f"team_tasks: queued #{tid} for {agent} ({len(task)} chars)")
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


#: How many times a task may be STARTED before we stop retrying it.
#: A task that kills the process gets handed straight back to the queue by
#: _requeue_stale, so without this the bot crash-loops on one poisoned row.
MAX_ATTEMPTS = int(os.environ.get("ZARA_TASK_MAX_ATTEMPTS", "3") or 3)


def _requeue_stale(c: sqlite3.Connection) -> None:
    """A 'running' row older than 30min means a restart killed the run.

    Retry it — that is the whole point of a durable queue — but only up to
    MAX_ATTEMPTS. Past that the task is marked failed with an honest reason
    instead of being retried into a loop, because a task that has already
    died three times is not going to succeed on the fourth and is much more
    likely to be the thing doing the killing.
    """
    cutoff = time.time() - 1800
    dead = c.execute(
        "SELECT id, attempts FROM tasks WHERE status='running' AND updated < ?"
        " AND attempts >= ?", (cutoff, MAX_ATTEMPTS)).fetchall()
    for tid, attempts in dead:
        c.execute(
            "UPDATE tasks SET status='failed', result=?, updated=? WHERE id=?",
            (f"[error] interrupted {attempts} times without finishing — not "
             f"retried again. Re-queue it manually if you still want it.",
             time.time(), tid))
    if dead:
        logger.warning("team_tasks: giving up on %d task(s) after %d attempts: %s",
                       len(dead), MAX_ATTEMPTS, [t for t, _ in dead])
    n = c.execute(
        "UPDATE tasks SET status='queued', updated=? WHERE status='running'"
        " AND updated < ? AND attempts < ?",
        (time.time(), cutoff, MAX_ATTEMPTS)).rowcount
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
        c.execute("UPDATE tasks SET status='running', updated=?,"
                  " attempts=attempts+1 WHERE id=?",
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
        from core.group_chat import girl_chat_on
        girl_chat = bool(chat_id) and girl_chat_on(gateway.session_for(chat_id))
        if store is not None and result is not None and not girl_chat:
            sab.save_result_to_memory(store, canonical,
                                      f"team task #{tid}: {task[:120]}", result)
    except Exception:
        pass
    return f"ran(#{tid},{status})"

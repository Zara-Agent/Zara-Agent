"""tests/test_durable_resume.py — interrupted delegations come back.

run_agent spawns an in-memory asyncio task, so a restart killed it outright.
core.team_tasks was already a durable sqlite queue that survives restarts
(cron drains it @every 1m; _requeue_stale hands back rows a crash left
'running') — run_agent simply never used it. Startup now re-queues orphans
into it instead of building a second resume path.

The ceiling is the load-bearing part: _requeue_stale hands a killed run
straight back, so a task that takes the process down with it would requeue
forever and crash-loop the bot.
"""
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("AGENT_DATA_DIR", tempfile.mkdtemp())

import core.team_tasks as T  # noqa: E402
from core.agent_status import describe_orphans  # noqa: E402


def _fresh_db():
    d = tempfile.mkdtemp()
    T.DB = Path(d) / "team_tasks.db"


def _set_running(tid, *, age_s, attempts):
    with T._conn() as c:
        c.execute("UPDATE tasks SET status='running', updated=?, attempts=?"
                  " WHERE id=?", (time.time() - age_s, attempts, tid))


def _row(tid):
    with T._conn() as c:
        return c.execute(
            "SELECT status, attempts, result FROM tasks WHERE id=?",
            (tid,)).fetchone()


# ── the durable queue itself ───────────────────────────────────────────────

def test_schema_has_attempts():
    _fresh_db()
    with T._conn() as c:
        cols = {r[1] for r in c.execute("PRAGMA table_info(tasks)")}
    assert "attempts" in cols


def test_migration_adds_attempts_to_an_old_db():
    """Existing DBs predate the column; opening must migrate, not crash."""
    _fresh_db()
    import sqlite3
    T.DB.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(T.DB)
    c.execute("CREATE TABLE tasks (id INTEGER PRIMARY KEY AUTOINCREMENT,"
              " task TEXT NOT NULL, agent TEXT NOT NULL DEFAULT 'auto',"
              " chat_id INTEGER, status TEXT NOT NULL DEFAULT 'queued',"
              " result TEXT, created REAL NOT NULL, updated REAL NOT NULL)")
    c.commit(); c.close()
    with T._conn() as c2:
        cols = {r[1] for r in c2.execute("PRAGMA table_info(tasks)")}
    assert "attempts" in cols


def test_a_killed_run_is_requeued():
    """THE durability property."""
    _fresh_db()
    tid, _ = T.enqueue("download 8 chapters", "coder", 123456789)
    _set_running(tid, age_s=3600, attempts=1)
    with T._conn() as c:
        T._requeue_stale(c)
    assert _row(tid)[0] == "queued"


def test_a_recent_running_task_is_left_alone():
    """Don't yank a job that is genuinely still working."""
    _fresh_db()
    tid, _ = T.enqueue("t", "coder", 1)
    _set_running(tid, age_s=10, attempts=1)
    with T._conn() as c:
        T._requeue_stale(c)
    assert _row(tid)[0] == "running"


def test_retries_are_bounded():
    """A task that keeps dying must stop being retried, or the bot
    crash-loops on one poisoned row."""
    _fresh_db()
    tid, _ = T.enqueue("poison", "coder", 1)
    _set_running(tid, age_s=3600, attempts=T.MAX_ATTEMPTS)
    with T._conn() as c:
        T._requeue_stale(c)
    status, attempts, result = _row(tid)
    assert status == "failed"
    assert "interrupted" in (result or "")
    assert "not" in (result or "").lower()


def test_just_under_the_ceiling_still_retries():
    _fresh_db()
    tid, _ = T.enqueue("t", "coder", 1)
    _set_running(tid, age_s=3600, attempts=T.MAX_ATTEMPTS - 1)
    with T._conn() as c:
        T._requeue_stale(c)
    assert _row(tid)[0] == "queued"


def test_enqueue_starts_at_zero_attempts():
    _fresh_db()
    tid, _ = T.enqueue("t", "coder", 1)
    assert _row(tid)[1] == 0


def test_max_attempts_is_configurable_and_sane():
    assert T.MAX_ATTEMPTS >= 1


# ── the message ────────────────────────────────────────────────────────────

def test_message_says_it_was_requeued():
    msg = describe_orphans([{"pet": "Rhea", "task": "download chapters"}],
                           requeued=[7])
    assert "dobara queue" in msg
    assert "Rhea" in msg


def test_message_without_requeue_still_offers():
    msg = describe_orphans([{"pet": "Rhea", "task": "x"}])
    assert "dobara chalau" in msg
    assert "dobara queue" not in msg


def test_message_flags_a_partial_requeue():
    """Two lost, one recovered — he must not assume both are running."""
    msg = describe_orphans(
        [{"pet": "Rhea", "task": "a"}, {"pet": "Zoya", "task": "b"}],
        requeued=[7])
    assert "1 dobara queue" in msg
    assert "baaki" in msg


def _run_all():
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    ok = 0
    for name, fn in fns:
        try:
            fn(); print(f"ok    {name}"); ok += 1
        except Exception as e:
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{ok}/{len(fns)} tests passed")
    return ok == len(fns)


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)

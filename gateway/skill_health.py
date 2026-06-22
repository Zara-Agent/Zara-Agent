"""gateway/skill_health.py — per-skill success/error tracking.

The OpenSpace idea, native: Zara can already CREATE skills
(skill_writer) but nothing watched whether they keep working — a broken
evolved skill just errored silently forever.  This module closes the
loop:

  - the agent_loop records every executed skill call's outcome here
    (one cheap sqlite insert, best-effort, never raises into the loop);
  - ``stats()`` / ``unhealthy()`` aggregate over a rolling window;
  - the ``skill_health`` cron job (cron/jobs.py) reads ``unhealthy()``
    daily, auto-delegates a FIX of broken *evolved* skills to the coder
    sub-agent, and pings Owner about broken builtins.

DB: ``~/.agent_data/skill_health.db`` — one append-only ``calls`` table.
Disposable: deleting it just resets the stats.
"""
from __future__ import annotations

import logging
import sqlite3
import threading
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_DB_PATH = Path.home() / ".agent_data" / "skill_health.db"


class SkillHealth:
    def __init__(self, db_path: Path | str = _DB_PATH) -> None:
        p = Path(db_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(p), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        with self._lock:
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS calls (
                    ts REAL NOT NULL,
                    skill TEXT NOT NULL,
                    ok INTEGER NOT NULL,
                    error TEXT
                )
            """)
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_calls_skill_ts"
                " ON calls(skill, ts)")
            self._conn.commit()

    def record(self, skill: str, ok: bool,
               error: Optional[str] = None) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO calls (ts, skill, ok, error) VALUES (?,?,?,?)",
                (time.time(), skill, 1 if ok else 0,
                 (error or "")[:300] if not ok else None))
            self._conn.commit()

    def stats(self, days: float = 7.0) -> dict[str, dict]:
        """``{skill: {"calls": n, "errors": n, "error_rate": f,
        "last_errors": [str, ...]}}`` over the window."""
        since = time.time() - days * 86400
        with self._lock:
            rows = self._conn.execute(
                "SELECT skill, COUNT(*), SUM(1 - ok)"
                "  FROM calls WHERE ts >= ? GROUP BY skill",
                (since,)).fetchall()
            out: dict[str, dict] = {}
            for skill, calls, errors in rows:
                errs = self._conn.execute(
                    "SELECT error FROM calls"
                    " WHERE skill=? AND ok=0 AND ts>=? AND error IS NOT NULL"
                    " ORDER BY ts DESC LIMIT 3", (skill, since)).fetchall()
                out[skill] = {
                    "calls": calls,
                    "errors": errors or 0,
                    "error_rate": (errors or 0) / calls if calls else 0.0,
                    "last_errors": [e[0] for e in errs],
                }
        return out

    def unhealthy(self, *, days: float = 7.0, min_calls: int = 4,
                  max_error_rate: float = 0.5) -> list[tuple[str, dict]]:
        """Skills with enough volume to judge AND a high error rate.
        ``min_calls`` keeps one-off flukes from triggering a fix."""
        out = [(name, s) for name, s in self.stats(days=days).items()
               if s["calls"] >= min_calls
               and s["error_rate"] >= max_error_rate]
        out.sort(key=lambda x: x[1]["error_rate"], reverse=True)
        return out

    def report_text(self, days: float = 7.0) -> str:
        st = self.stats(days=days)
        if not st:
            return f"(no skill calls recorded in the last {days:g} days)"
        lines = [f"Skill health — last {days:g} days "
                 f"({len(st)} skills, "
                 f"{sum(s['calls'] for s in st.values())} calls):"]
        for name, s in sorted(st.items(),
                              key=lambda x: x[1]["error_rate"],
                              reverse=True):
            mark = "❌" if s["error_rate"] >= 0.5 else (
                "⚠️" if s["errors"] else "✅")
            lines.append(
                f"{mark} {name}: {s['calls']} calls, "
                f"{s['errors']} errors ({s['error_rate']:.0%})")
        return "\n".join(lines)

    def close(self) -> None:
        with self._lock:
            self._conn.close()


# ---------------------------------------------------------------------------
# module singleton — the agent_loop hook calls record() through here so
# every AgentLoop (gateway, coder, reasoner, ml_intern) feeds one db.
# ---------------------------------------------------------------------------

_instance: Optional[SkillHealth] = None
_instance_lock = threading.Lock()


def get_health() -> SkillHealth:
    global _instance
    if _instance is None:
        with _instance_lock:
            if _instance is None:
                _instance = SkillHealth()
    return _instance


def record(skill: str, ok: bool, error: Optional[str] = None) -> None:
    """Best-effort: a health-tracking failure must NEVER break a turn."""
    try:
        get_health().record(skill, ok, error)
    except Exception:  # noqa: BLE001
        logger.debug("skill_health.record failed", exc_info=True)

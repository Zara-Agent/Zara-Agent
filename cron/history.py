"""
history — SQLite-backed run history for cron jobs.

Schema:
    jobs (id text PK, name text, schedule text, payload text, status text,
          enabled int, created_at real, updated_at real)
    runs (id int PK, job_id text, started_at real, ended_at real,
          status text, attempts int, error text, log text,
          duration_ms int, FOREIGN KEY job_id REFERENCES jobs(id))

Per job we keep the most N runs (default 50).  Old runs get pruned.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


@dataclass
class RunRecord:
    id: int
    job_id: str
    started_at: float
    ended_at: float
    status: str           # "ok" | "failed" | "running" | "skipped"
    attempts: int
    error: str
    log: str
    duration_ms: int

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "RunRecord":
        return cls(
            id=row["id"],
            job_id=row["job_id"],
            started_at=row["started_at"],
            ended_at=row["ended_at"],
            status=row["status"],
            attempts=row["attempts"],
            error=row["error"] or "",
            log=row["log"] or "",
            duration_ms=row["duration_ms"] or 0,
        )


class History:
    """SQLite-backed history store.  Thread-safe (one connection per
    instance; all callers serialize on a lock)."""

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS jobs (
        id          TEXT PRIMARY KEY,
        name        TEXT NOT NULL,
        schedule    TEXT NOT NULL,
        payload     TEXT NOT NULL,
        status      TEXT NOT NULL DEFAULT 'active',
        enabled     INTEGER NOT NULL DEFAULT 1,
        created_at  REAL NOT NULL,
        updated_at  REAL NOT NULL
    );
    CREATE TABLE IF NOT EXISTS runs (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        job_id      TEXT NOT NULL,
        started_at  REAL NOT NULL,
        ended_at    REAL NOT NULL DEFAULT 0,
        status      TEXT NOT NULL,
        attempts    INTEGER NOT NULL DEFAULT 1,
        error       TEXT,
        log         TEXT,
        duration_ms INTEGER NOT NULL DEFAULT 0,
        FOREIGN KEY (job_id) REFERENCES jobs(id) ON DELETE CASCADE
    );
    CREATE INDEX IF NOT EXISTS idx_runs_job_id ON runs(job_id);
    CREATE INDEX IF NOT EXISTS idx_runs_started ON runs(started_at DESC);
    """

    def __init__(self, db_path: str | Path, *, keep_runs: int = 50):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.keep_runs = keep_runs
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            str(self.db_path), check_same_thread=False, isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        with self._lock:
            self._conn.executescript(self.SCHEMA)

    def close(self):
        with self._lock:
            self._conn.close()

    # ---- jobs table ----

    def upsert_job(self, job_id: str, name: str, schedule: str,
                   payload: str, status: str, enabled: bool):
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO jobs (id, name, schedule, payload, status, enabled, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name=excluded.name,
                    schedule=excluded.schedule,
                    payload=excluded.payload,
                    status=excluded.status,
                    enabled=excluded.enabled,
                    updated_at=excluded.updated_at
                """,
                (job_id, name, schedule, payload, status, 1 if enabled else 0, now, now),
            )

    def delete_job(self, job_id: str):
        with self._lock:
            self._conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
            self._conn.execute("DELETE FROM runs WHERE job_id = ?", (job_id,))

    def list_jobs(self) -> list[sqlite3.Row]:
        with self._lock:
            return list(self._conn.execute(
                "SELECT * FROM jobs ORDER BY name"
            ))

    def get_job(self, job_id: str) -> Optional[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(
                "SELECT * FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()

    # ---- runs table ----

    def start_run(self, job_id: str) -> int:
        """Insert a new run row in 'running' state, return its id."""
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO runs (job_id, started_at, ended_at, status, attempts, error, log, duration_ms)
                VALUES (?, ?, 0, 'running', 1, NULL, '', 0)
                """,
                (job_id, now),
            )
            return cur.lastrowid

    def finish_run(self, run_id: int, *, status: str, attempts: int,
                   error: str = "", log: str = ""):
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                UPDATE runs SET
                    ended_at = ?, status = ?, attempts = ?, error = ?, log = ?, duration_ms = ?
                WHERE id = ?
                """,
                (now, status, attempts, error, log, int((now - self._run_started(run_id)) * 1000), run_id),
            )

    def _run_started(self, run_id: int) -> float:
        row = self._conn.execute(
            "SELECT started_at FROM runs WHERE id = ?", (run_id,)
        ).fetchone()
        return row["started_at"] if row else time.time()

    def latest_run(self, job_id: str) -> Optional[RunRecord]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM runs WHERE job_id = ? ORDER BY started_at DESC LIMIT 1",
                (job_id,),
            ).fetchone()
        return RunRecord.from_row(row) if row else None

    def recent_runs(self, job_id: str, limit: int = 20) -> list[RunRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM runs WHERE job_id = ? ORDER BY started_at DESC LIMIT ?",
                (job_id, limit),
            ).fetchall()
        return [RunRecord.from_row(r) for r in rows]

    def count_failures_since(self, job_id: str, since: float) -> int:
        """How many runs in the last `since` seconds failed?"""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COUNT(*) AS n FROM runs
                WHERE job_id = ? AND started_at >= ? AND status = 'failed'
                """,
                (job_id, time.time() - since),
            ).fetchone()
        return row["n"] if row else 0

    def prune(self, job_id: str | None = None):
        """Delete oldest runs beyond `keep_runs` per job (or all jobs)."""
        with self._lock:
            if job_id is None:
                jobs = [r["id"] for r in self._conn.execute("SELECT id FROM jobs").fetchall()]
            else:
                jobs = [job_id]
            for jid in jobs:
                self._conn.execute(
                    """
                    DELETE FROM runs WHERE id IN (
                        SELECT id FROM runs WHERE job_id = ?
                        ORDER BY started_at DESC
                        LIMIT -1 OFFSET ?
                    )
                    """,
                    (jid, self.keep_runs),
                )

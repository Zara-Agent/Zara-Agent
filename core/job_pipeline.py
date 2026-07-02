"""core/job_pipeline.py — Career-Ops-style job discovery pipeline (v1).

n8n fetches job feeds on a schedule and POSTs normalized listings to the
/jobs/ingest webhook (see webhook.py). This module dedupes them into
DATA_DIR/jobs.db, keyword-scores each against the job_profile
(.agent_data/job_profile.json), and serves the shortlist that the
morning briefing shows Owner.

Career-Ops rule #1 applies: NOTHING is auto-submitted. Discovery and
scoring are automated; applying stays a human decision.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import time
from pathlib import Path

logger = logging.getLogger(__name__)


def _db_path() -> Path:
    from core.config import DATA_DIR
    return Path(DATA_DIR) / "jobs.db"


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(_db_path())
    c.execute("""CREATE TABLE IF NOT EXISTS jobs (
        id       TEXT PRIMARY KEY,
        title    TEXT,
        company  TEXT,
        url      TEXT,
        location TEXT,
        source   TEXT,
        tags     TEXT,
        score    REAL,
        ts       REAL,
        shown    INTEGER DEFAULT 0)""")
    return c


def _profile() -> dict:
    try:
        from agents.job_agent import load_profile
        return load_profile() or {}
    except Exception:
        return {}


def _words(text: str) -> set[str]:
    import re
    return set(re.findall(r"[a-z0-9+#]+", str(text).lower()))


def _score(job: dict, prof: dict) -> float:
    """Cheap deterministic fit score on WORD boundaries (substring
    matching scored 'Painter' as an AI job — p-AI-nter): skills +2,
    role +3, target location +1, remote +1. Myra can re-rank later."""
    tags = job.get("tags") or []
    if not isinstance(tags, list):
        tags = [str(tags)]
    tokens = _words(" ".join([
        str(job.get("title", "")), " ".join(str(t) for t in tags),
        str(job.get("location", "")),
    ]))
    score = 0.0
    for s in prof.get("skills", []):
        sw = _words(s)
        if sw and sw <= tokens:
            score += 2
    for r in prof.get("target_roles", []):
        rw = _words(r)
        if rw and rw <= tokens:
            score += 3
    for loc in prof.get("target_locs", []):
        lw = _words(loc)
        if lw and lw <= tokens:
            score += 1
    if "remote" in tokens:
        score += 1
    # seniority fit: Owner is a fresher — senior/staff roles are noise,
    # junior/entry roles are gold
    title_words = _words(job.get("title", ""))
    if title_words & {"senior", "staff", "principal", "lead", "architect",
                      "manager", "head", "director"}:
        score -= 4
    if title_words & {"junior", "intern", "entry", "graduate", "fresher",
                      "trainee", "associate"}:
        score += 3
    return score


def ingest(listings: list[dict]) -> dict:
    """Dedupe + score + store listings. Returns counts."""
    prof = _profile()
    added = dup = 0
    with _conn() as c:
        for j in listings or []:
            if not isinstance(j, dict):
                continue
            jid = str(j.get("id") or j.get("url") or "")[:500]
            if not jid:
                continue
            if c.execute("SELECT 1 FROM jobs WHERE id=?", (jid,)).fetchone():
                dup += 1
                continue
            c.execute(
                "INSERT INTO jobs (id,title,company,url,location,source,tags,score,ts)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (jid,
                 str(j.get("title", ""))[:300],
                 str(j.get("company", ""))[:200],
                 str(j.get("url", ""))[:500],
                 str(j.get("location", ""))[:200],
                 str(j.get("source", ""))[:50],
                 json.dumps(j.get("tags", []))[:1000],
                 _score(j, prof),
                 time.time()))
            added += 1
    logger.info(f"job_pipeline: ingested {added} new, {dup} dupes")
    return {"added": added, "duplicates": dup}


def shortlist(limit: int = 3, min_score: float = 3.0,
              mark: bool = True) -> list[dict]:
    """Top not-yet-shown matches (for the morning briefing). Marks the
    returned rows as shown so tomorrow brings fresh ones."""
    with _conn() as c:
        rows = c.execute(
            "SELECT id,title,company,url,location,score FROM jobs"
            " WHERE shown=0 AND score>=? ORDER BY score DESC, ts DESC LIMIT ?",
            (min_score, limit)).fetchall()
        if mark and rows:
            marks = ",".join("?" * len(rows))
            c.execute(f"UPDATE jobs SET shown=1 WHERE id IN ({marks})",
                      [r[0] for r in rows])
    return [{"id": r[0], "title": r[1], "company": r[2], "url": r[3],
             "location": r[4], "score": r[5]} for r in rows]


def stats() -> dict:
    with _conn() as c:
        total = c.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
        good = c.execute("SELECT COUNT(*) FROM jobs WHERE score>=3").fetchone()[0]
    return {"total": total, "matches": good}

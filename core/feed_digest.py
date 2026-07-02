"""core/feed_digest.py — generic store for n8n-fed briefing sections.

One table serves every 'kind' of feed item (news headlines, deals, …):
n8n workflows POST {kind, items:[{id,title,url,source}]} to /feed/ingest;
the morning briefing pulls fresh ones per kind with digest(). Same
dedupe/shown pattern as the job and email pipelines.
"""
from __future__ import annotations

import logging
import sqlite3
import time
from pathlib import Path

logger = logging.getLogger(__name__)


def _db_path() -> Path:
    from core.config import DATA_DIR
    return Path(DATA_DIR) / "feed_digest.db"


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(_db_path())
    c.execute("""CREATE TABLE IF NOT EXISTS feed_items (
        id     TEXT PRIMARY KEY,
        kind   TEXT,
        title  TEXT,
        url    TEXT,
        source TEXT,
        ts     REAL,
        shown  INTEGER DEFAULT 0)""")
    return c


def ingest(kind: str, items: list[dict]) -> dict:
    kind = str(kind or "misc")[:30]
    added = dup = 0
    with _conn() as c:
        for it in items or []:
            if not isinstance(it, dict):
                continue
            iid = str(it.get("id") or it.get("url") or "")[:500]
            if not iid:
                continue
            if c.execute("SELECT 1 FROM feed_items WHERE id=?", (iid,)).fetchone():
                dup += 1
                continue
            c.execute(
                "INSERT INTO feed_items (id,kind,title,url,source,ts)"
                " VALUES (?,?,?,?,?,?)",
                (iid, kind, str(it.get("title", ""))[:300],
                 str(it.get("url", ""))[:500],
                 str(it.get("source", ""))[:80], time.time()))
            added += 1
    logger.info(f"feed_digest[{kind}]: {added} new, {dup} dup")
    return {"kind": kind, "added": added, "duplicates": dup}


def digest(kind: str, limit: int = 3, mark: bool = True) -> list[str]:
    """Fresh items of a kind for the briefing, newest first."""
    with _conn() as c:
        rows = c.execute(
            "SELECT id,title,url,source FROM feed_items"
            " WHERE kind=? AND shown=0 ORDER BY ts DESC LIMIT ?",
            (kind, limit)).fetchall()
        if mark and rows:
            marks = ",".join("?" * len(rows))
            c.execute(f"UPDATE feed_items SET shown=1 WHERE id IN ({marks})",
                      [r[0] for r in rows])
            # anything older we skipped is stale news by tomorrow
            c.execute("UPDATE feed_items SET shown=1 WHERE kind=? AND"
                      " ts < (SELECT MIN(ts) FROM feed_items WHERE id IN"
                      f" ({marks}))", [kind] + [r[0] for r in rows])
    return [f"{r[1]} ({r[3]}) — {r[2]}" for r in rows]

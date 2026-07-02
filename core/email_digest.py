"""core/email_digest.py — email triage store for the n8n Email Triage flow.

n8n's IMAP trigger posts new-mail metadata (never full bodies — subject,
sender, snippet) to /email/ingest. This module dedupes into
DATA_DIR/email_digest.db, classifies each mail with cheap keyword rules,
fires an instant push for the few that can't wait (interview/offer,
payment failures, security alerts), and serves a digest section for the
morning briefing. Unread flags in Gmail are never touched (the IMAP
trigger runs with postProcessAction=nothing).
"""
from __future__ import annotations

import json
import logging
import sqlite3
import time
from pathlib import Path
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)

# category -> (keywords, weight, urgent)
_RULES = [
    ("recruiter", ("interview", "recruiter", "hiring", "shortlist",
                   "offer letter", "application update", "assessment"), 5, True),
    ("alert", ("payment failed", "fraud", "suspicious", "security alert",
               "unauthorized"), 5, True),
    ("finance", ("invoice", "payment", "bill due", "statement",
                 "transaction", "debited", "credited"), 3, False),
    ("personal", (), 2, False),        # fallback for non-bulk mail
    ("bulk", ("unsubscribe", "newsletter", "no-reply", "noreply"), 1, False),
]


def _db_path() -> Path:
    from core.config import DATA_DIR
    return Path(DATA_DIR) / "email_digest.db"


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(_db_path())
    c.execute("""CREATE TABLE IF NOT EXISTS mails (
        id       TEXT PRIMARY KEY,
        sender   TEXT,
        subject  TEXT,
        snippet  TEXT,
        category TEXT,
        weight   INTEGER,
        ts       REAL,
        shown    INTEGER DEFAULT 0)""")
    return c


def _classify(sender: str, subject: str, snippet: str) -> tuple[str, int, bool]:
    hay = f"{sender} {subject} {snippet}".lower()
    for cat, kws, weight, urgent in _RULES:
        if cat == "personal":
            continue
        if any(k in hay for k in kws):
            return cat, weight, urgent
    # bulk heuristics already covered; what remains is likely a human
    return "personal", 2, False


def _push(title: str, body: str) -> None:
    try:
        from core.config import WEBHOOK_SECRET
        payload = json.dumps({"title": title, "body": body[:200],
                              "url": "/"}).encode("utf-8")
        req = Request("http://localhost:8090/api/push/send", data=payload,
                      headers={"Content-Type": "application/json",
                               "X-Secret": WEBHOOK_SECRET})
        urlopen(req, timeout=8)
    except Exception as e:
        logger.warning(f"email_digest: push failed: {e}")


def ingest(mails: list[dict]) -> dict:
    added = dup = pushed = 0
    with _conn() as c:
        for m in mails or []:
            if not isinstance(m, dict):
                continue
            mid = str(m.get("id") or "")[:300]
            if not mid:
                continue
            if c.execute("SELECT 1 FROM mails WHERE id=?", (mid,)).fetchone():
                dup += 1
                continue
            sender = str(m.get("from", ""))[:200]
            subject = str(m.get("subject", ""))[:300]
            snippet = str(m.get("snippet", ""))[:300]
            cat, weight, urgent = _classify(sender, subject, snippet)
            c.execute(
                "INSERT INTO mails (id,sender,subject,snippet,category,weight,ts)"
                " VALUES (?,?,?,?,?,?,?)",
                (mid, sender, subject, snippet, cat, weight, time.time()))
            added += 1
            if urgent:
                _push(f"📧 {cat}: {sender.split('<')[0].strip()}", subject)
                pushed += 1
    logger.info(f"email_digest: {added} new, {dup} dup, {pushed} pushed")
    return {"added": added, "duplicates": dup, "pushed": pushed}


def digest(limit: int = 5, mark: bool = True) -> list[str]:
    """Important unshown mail lines for the morning briefing."""
    with _conn() as c:
        rows = c.execute(
            "SELECT id,sender,subject,category FROM mails"
            " WHERE shown=0 AND weight>=3 ORDER BY weight DESC, ts DESC LIMIT ?",
            (limit,)).fetchall()
        n_rest = c.execute(
            "SELECT COUNT(*) FROM mails WHERE shown=0 AND weight<3").fetchone()[0]
        if mark:
            c.execute("UPDATE mails SET shown=1 WHERE shown=0")
    lines = [f"[{r[3]}] {r[1].split('<')[0].strip()}: {r[2]}" for r in rows]
    if n_rest:
        lines.append(f"(+{n_rest} routine/bulk mails, nothing urgent)")
    return lines

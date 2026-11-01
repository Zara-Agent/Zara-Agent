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


def _min_years(job: dict) -> int | None:
    """Lowest years-of-experience the listing asks for, or None if it doesn't say.

    The India boards (Naukri) put this in tags as "0-5 Yrs" / "2-4 Yrs"; RemoteOK
    and HN never say. None means "unknown" — never punish a listing for that.
    """
    import re
    blob = " ".join(str(t) for t in (job.get("tags") or [])) + " " + \
           str(job.get("experience", ""))
    m = re.search(r"(\d+)\s*(?:-\s*\d+\s*)?(?:\+\s*)?(?:yr|year)", blob, re.I)
    return int(m.group(1)) if m else None


def _score(job: dict, prof: dict) -> float:
    """Cheap deterministic fit score. Myra can re-rank later.

    Scores the TITLE, never the tags. Tags are seller-supplied and on RemoteOK
    they are SEO spam — a "Billing Specialist" carries 26 of them including
    python, ai and ml, which is exactly how it scored 17 in Owner's AI matches
    despite the seniority penalty. The title is the one field an employer can't
    stuff. Location is scored separately because it's a real field.
    """
    title_words = _words(job.get("title", ""))
    loc_words = _words(job.get("location", ""))
    score = 0.0

    for s in prof.get("skills", []):
        sw = _words(s)
        if sw and sw & title_words:
            score += 2
    for r in prof.get("target_roles", []):
        rw = _words(r)
        if rw and rw & title_words:
            score += 3
    for loc in prof.get("target_locs", []):
        lw = _words(loc)
        if lw and lw & loc_words:
            score += 1
    if "remote" in loc_words or "remote" in title_words:
        score += 1

    # He lives in City and wants India. A role he can actually take beats a
    # better-matching one he can't.
    if loc_words & {"india", "bengaluru", "bangalore", "city", "gurugram",
                    "mumbai", "delhi", "noida", "hyderabad", "pune", "chennai"}:
        score += 3

    # Seniority: Owner is a fresher — senior roles are noise, entry roles gold.
    if title_words & {"senior", "staff", "principal", "lead", "architect",
                      "manager", "head", "director", "vp", "chief"}:
        score -= 6
    if title_words & {"junior", "intern", "entry", "graduate", "fresher",
                      "trainee", "associate"}:
        score += 3

    # Real experience data when the board gives it, instead of guessing from
    # the title. Unknown (None) is never punished.
    yrs = _min_years(job)
    if yrs is not None:
        if yrs <= 1:
            score += 4
        elif yrs <= 2:
            score += 2
        else:
            score -= 2 * (yrs - 2)   # 5+ yrs required -> firmly out
    return score


def _canon_url(url: str) -> str:
    """Canonical job URL for dedup + display: strip the tracking query string
    (LinkedIn position/refId/trackingId, etc.) that changes on every scrape.
    Those params bloat the store (the same job keeps getting re-added as "new")
    and their +/=/& characters mangle the link when it's clicked from a chat
    message, so the job looks "invalid". The clean /jobs/view/...-<id> form is
    stable and always clickable."""
    u = (url or "").strip()
    return u.split("?", 1)[0].split("#", 1)[0] if u else u


def _record_scan(c: sqlite3.Connection, source: str, received: int,
                 added: int, duplicates: int) -> None:
    """Log that ``source`` was scanned, whatever it produced.

    jobs.ts is written on INSERT only, so MAX(ts) answers "when did something
    NEW last appear", not "when did this last run". A healthy scraper on a
    board with no new postings is indistinguishable from a dead one — on
    2026-08-05 that cost hours: four sources looked DEAD, and remotive turned
    out to be running fine and correctly reporting added=0, duplicates=8.
    This table is the missing signal.
    """
    try:
        c.execute("""CREATE TABLE IF NOT EXISTS scans (
            source     TEXT,
            ts         REAL,
            received   INTEGER,
            added      INTEGER,
            duplicates INTEGER)""")
        c.execute("CREATE INDEX IF NOT EXISTS scans_source_ts ON scans(source, ts)")
        c.execute("INSERT INTO scans (source,ts,received,added,duplicates)"
                  " VALUES (?,?,?,?,?)",
                  (source or "?", time.time(), received, added, duplicates))
    except Exception as e:            # never let telemetry break an ingest
        logger.warning(f"job_pipeline: could not record scan: {e}")


def ingest(listings: list[dict], source: str | None = None) -> dict:
    """Dedupe + score + store listings. Returns counts.

    ``source`` is an optional hint from the caller so a scan that returns
    ZERO listings — the actual dead-scraper case — can still be recorded.
    Without it an empty post is invisible, which is exactly the blind spot
    this is meant to close.
    """
    prof = _profile()
    added = dup = 0
    per_source: dict[str, list[int]] = {}   # source -> [received, added, dup]
    for j in listings or []:
        if isinstance(j, dict):
            s = str(j.get("source") or source or "?")
            per_source.setdefault(s, [0, 0, 0])[0] += 1
    with _conn() as c:
        for j in listings or []:
            if not isinstance(j, dict):
                continue
            _url = _canon_url(str(j.get("url", "")))
            jid = str(j.get("id") or _url or "")[:500]
            if not jid:
                continue
            _src = str(j.get("source") or source or "?")
            if c.execute("SELECT 1 FROM jobs WHERE id=?", (jid,)).fetchone():
                dup += 1
                if _src in per_source:
                    per_source[_src][2] += 1
                continue
            c.execute(
                "INSERT INTO jobs (id,title,company,url,location,source,tags,score,ts)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (jid,
                 str(j.get("title", ""))[:300],
                 str(j.get("company", ""))[:200],
                 _url[:500],
                 str(j.get("location", ""))[:200],
                 str(j.get("source", ""))[:50],
                 json.dumps(j.get("tags", []))[:1000],
                 _score(j, prof),
                 time.time()))
            added += 1
            if _src in per_source:
                per_source[_src][1] += 1

        # Record the scan even when it produced nothing — an empty post from
        # a broken scraper is precisely what needs to be visible.
        if not per_source and source:
            per_source[str(source)] = [0, 0, 0]
        for src, (recv, add, dp) in per_source.items():
            _record_scan(c, src, recv, add, dp)

    logger.info(f"job_pipeline: ingested {added} new, {dup} dupes")
    return {"added": added, "duplicates": dup}


def scan_health(stale_h: float = 12.0) -> list[dict]:
    """Per-source: when it last RAN, and when it last added anything.

    The pair is the point. last_scan_h answers "is the scraper alive",
    last_new_h answers "is the board producing" — conflating them is what
    made four healthy sources look dead.
    """
    out: list[dict] = []
    now = time.time()
    with _conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS scans (
            source TEXT, ts REAL, received INTEGER,
            added INTEGER, duplicates INTEGER)""")
        sources = [r[0] for r in c.execute(
            "SELECT DISTINCT source FROM jobs WHERE source IS NOT NULL"
            " UNION SELECT DISTINCT source FROM scans WHERE source IS NOT NULL")]
        for s in sorted(x for x in sources if x):
            last_scan = c.execute(
                "SELECT MAX(ts) FROM scans WHERE source=?", (s,)).fetchone()[0]
            last_new = c.execute(
                "SELECT MAX(ts) FROM jobs WHERE source=?", (s,)).fetchone()[0]
            recv = c.execute(
                "SELECT received FROM scans WHERE source=? ORDER BY ts DESC"
                " LIMIT 1", (s,)).fetchone()
            out.append({
                "source": s,
                "last_scan_h": None if not last_scan else (now - last_scan) / 3600,
                "last_new_h": None if not last_new else (now - last_new) / 3600,
                "last_received": (recv[0] if recv else None),
                # Only a source that hasn't RUN is broken. One that runs and
                # adds nothing is just a quiet board.
                #
                # None, not True, when there is no scan record at all: the
                # scans table starts empty, so every pre-existing source
                # would otherwise be reported BROKEN on day one. Shipping a
                # monitor that cries wolf immediately is the same class of
                # mistake this whole change exists to fix — "unknown" is an
                # honest state and callers must handle it.
                "stale": None if last_scan is None
                else ((now - last_scan) / 3600 > stale_h),
            })
    return out


def _ensure_llm_col(c: sqlite3.Connection) -> None:
    try:
        c.execute("ALTER TABLE jobs ADD COLUMN llm_score REAL")
    except sqlite3.OperationalError:
        pass  # already there


def llm_rerank(limit: int = 15) -> dict:
    """Myra pass: the LLM re-scores the keyword shortlist for genuine
    fresher-fit (keyword scoring is gameable by tag-stuffed listings).
    Runs nightly from the dreaming tick; shortlist() prefers llm_score.
    Uses the chat MODEL — gemma beats the reasoning models at emit-JSON-
    only tasks (see consolidation). Best-effort, never raises."""
    from core.config import OLLAMA_URL, MODEL
    prof = _profile()
    with _conn() as c:
        _ensure_llm_col(c)
        rows = c.execute(
            "SELECT id,title,company,location,tags FROM jobs"
            " WHERE shown=0 AND score>=3 AND llm_score IS NULL"
            " ORDER BY score DESC LIMIT ?", (limit,)).fetchall()
    if not rows:
        return {"ranked": 0}
    listing_txt = "\n".join(
        f"{i}. {r[1]} @ {r[2]} | location: {r[3]} | tags: {r[4][:200]}"
        for i, r in enumerate(rows))
    prompt = (
        "Candidate: a FRESHER (new graduate, B.Tech CS) in India looking for "
        f"junior {', '.join(prof.get('target_roles', [])[:3])} roles. "
        f"Skills: {', '.join(prof.get('skills', []))}. "
        "Rate each job 0-10 for how realistic AND worthwhile it is for this "
        "fresher to apply (senior roles, wrong domains, or non-hireable "
        "locations rate low).\n\n"
        f"{listing_txt}\n\n"
        'Return ONLY a JSON array like [{"n":0,"fit":7}] — one entry per job, '
        "no other text.")
    try:
        payload = json.dumps({
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 500},
        }).encode("utf-8")
        from urllib.request import Request, urlopen
        req = Request(OLLAMA_URL, data=payload,
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=120) as r:
            body = json.loads(r.read().decode("utf-8"))
        text = (body.get("message", {}) or {}).get("content", "")
        # 2026-10-03: guard the bracket slice. When the model returned prose
        # with no JSON array at all, text.find("[") was -1 and text[-1:0]
        # sliced to "" — json.loads("") raises "Expecting value: line 1
        # column 1 (char 0)", which is exactly the error this job logged
        # every night. A missing array is "nothing to rank", not a failure.
        start, end = text.find("["), text.rfind("]")
        if start == -1 or end == -1 or end < start:
            logger.warning(
                "job_pipeline: llm_rerank got no JSON array "
                f"(len={len(text)}); skipping rerank")
            return {"ranked": 0, "reason": "no-json-array"}
        ratings = json.loads(text[start:end + 1])
    except Exception as e:
        logger.warning(f"job_pipeline: llm_rerank failed: {e}")
        return {"ranked": 0, "error": str(e)}
    updated = 0
    with _conn() as c:
        for r in ratings:
            try:
                jid = rows[int(r["n"])][0]
                fit = max(0.0, min(10.0, float(r["fit"])))
            except (KeyError, ValueError, IndexError, TypeError):
                continue
            c.execute("UPDATE jobs SET llm_score=? WHERE id=?", (fit, jid))
            updated += 1
    logger.info(f"job_pipeline: llm_rerank scored {updated}/{len(rows)}")
    return {"ranked": updated}


def shortlist(limit: int = 3, min_score: float = 3.0,
              mark: bool = True) -> list[dict]:
    """Top not-yet-shown matches (for the morning briefing). Prefers the
    nightly LLM fit score over the raw keyword score. Marks the returned
    rows as shown so tomorrow brings fresh ones."""
    with _conn() as c:
        _ensure_llm_col(c)
        rows = c.execute(
            "SELECT id,title,company,url,location,"
            "       COALESCE(llm_score, score) AS s FROM jobs"
            " WHERE shown=0 AND COALESCE(llm_score, score)>=?"
            " ORDER BY s DESC, ts DESC LIMIT ?",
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

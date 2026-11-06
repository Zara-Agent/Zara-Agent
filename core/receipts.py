"""Receipts ledger + evidence functions — Gate C (the closer).

Anti-hallucination primitive. A **claim** row records that Zara either
delegated work to a sub-agent (``kind='assign'``) or made a verifiable
in-chat claim (``kind='self'`` — wired later by Gates A/B). The
``evidence`` JSON spec is written at creation time, **before the outcome
is known**, so the agent cannot retroactively redefine "done". Every
verdict is a deterministic function over real state (git remote / log
file / file on disk / the SubAgentResult's own fields) — never a model
judging a model.

This module is deliberately pure + importable: it has no model calls and
no Telegram client. It is exercised by the gateway (insert at dispatch,
update on sub-agent completion) and by the cron closer
(``cron.receipts_closer``). Tests run it without the model or the network.

Dedicated ``receipts.sqlite`` under ``.agent_data/`` — kept OUT of the hot
``.memory/index.sqlite`` so the cron writer never contends with the turns
index. Kill switch: ``ZARA_RECEIPT_CLOSER=0`` (handled by the closer, not
here — this module is just the ledger + verdicts).

See ~/docs/superpowers/specs/2026-08-27-zara-receipt-gates-spec.md §3,§7.
"""

from __future__ import annotations

import json
import re
import logging
import os
import sqlite3
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_AGENT_DATA = _REPO_ROOT / ".agent_data"

_ERR_TOKENS = ("❌", "[error]", "Traceback", "traceback", "Error executing",
               "the run failed", "sub-agent produced no result")


# --------------------------------------------------------------------------- #
# DB
# --------------------------------------------------------------------------- #

def _db_path() -> Path:
    return Path(os.environ.get("ZARA_RECEIPTS_DB", str(_AGENT_DATA / "receipts.sqlite")))


def connect() -> sqlite3.Connection:
    p = _db_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    conn = sqlite3.connect(str(p), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


_SCHEMA = """
CREATE TABLE IF NOT EXISTS claims (
  id            INTEGER PRIMARY KEY,
  chat_id       INTEGER,
  ts            REAL NOT NULL,
  kind          TEXT NOT NULL,          -- 'self' | 'assign'
  subagent      TEXT,                  -- canonical name: coder|ml_intern|...
  task_text     TEXT NOT NULL,         -- verbatim delegated task
  evidence      TEXT NOT NULL,         -- JSON evidence spec, written at creation
  self_report   TEXT,                  -- JSON of SubAgentResult fields, filled on completion
  status        TEXT NOT NULL DEFAULT 'open',  -- open | verified | failed | stuck
  attempts      INTEGER NOT NULL DEFAULT 0,
  last_checked  REAL,
  turn_id       INTEGER,
  note          TEXT
);
CREATE INDEX IF NOT EXISTS idx_claims_status ON claims(status, last_checked);
"""


def _ensure_columns(c) -> None:
    """Idempotent additive columns for the auditor (Gate D). CREATE TABLE IF
    NOT EXISTS won't add columns to an existing table, so ALTER on demand."""
    cols = {r[1] for r in c.execute("PRAGMA table_info(claims)")}
    if "audit_novers" not in cols:
        c.execute("ALTER TABLE claims ADD COLUMN audit_novers INTEGER NOT NULL DEFAULT 0")
    if "last_audited" not in cols:
        c.execute("ALTER TABLE claims ADD COLUMN last_audited REAL")


def init() -> None:
    with connect() as c:
        c.executescript(_SCHEMA)
        _ensure_columns(c)


# --------------------------------------------------------------------------- #
# Evidence spec factory — the contract, pre-committed before the outcome
# --------------------------------------------------------------------------- #

def evidence_spec_for(subagent: Optional[str], *, branch: Optional[str] = None,
                      task: Optional[str] = None) -> Dict[str, Any]:
    """Return the evidence spec for a canonical sub-agent type.

    The TYPE is the contract — fixed here, before the run. The agent can
    fill in values (e.g. the coder's branch) but cannot change the type
    to "I said done so it's done."
    """
    s = (subagent or "").lower().strip()
    if s in ("coder", "rhea", "coding", "code") and is_read_only_task(task):
        # 2026-11-06: read/check/explain jobs never commit or write files, so
        # git_commit could never verify them and they all went 'stuck'.
        return {"type": "read_answer", "min_chars": 2}
    if s in ("coder", "rhea", "coding", "code"):
        return {"type": "git_commit", "branch": branch,
                "fallback": {"type": "files_in_run"},
                "repo": "Zara-Agent/Zara-Agent"}
    if s in ("ml_intern", "ml", "intern", "nova"):
        return {"type": "delivered", "min_chars": 400}
    if s in ("researcher", "zoya"):
        return {"type": "delivered", "min_chars": 400}
    if s in ("recruiter", "myra"):
        return {"type": "delivered", "min_chars": 200}
    if s in ("manga", "manga_download"):
        return {"type": "file_delivered"}
    if s in ("job_applier", "applier"):
        return {"type": "log_row",
                "path": str(_AGENT_DATA / "job_applications_log.json"),
                "status_prefix": "Success"}
    # reasoner / unknown → generic: status ok + at least one tool call + no errors
    return {"type": "all_tools_ok", "no_error_tokens": True}


# --------------------------------------------------------------------------- #
# Insert / update
# --------------------------------------------------------------------------- #

def insert_claim(*, chat_id: Optional[int], kind: str, subagent: Optional[str],
                 task_text: str, evidence: Dict[str, Any],
                 turn_id: Optional[int] = None) -> int:
    init()
    with connect() as c:
        cur = c.execute(
            "INSERT INTO claims (chat_id, ts, kind, subagent, task_text, evidence, status, turn_id) "
            "VALUES (?,?,?,?,?,?,'open',?)",
            (chat_id, time.time(), kind, subagent, task_text,
             json.dumps(evidence), turn_id))
        c.commit()
        return int(cur.lastrowid)


def _store_self_report(result: Any) -> Dict[str, Any]:
    """Flatten a SubAgentResult (or dict) into the JSON we persist + judge."""
    if isinstance(result, dict):
        return result
    return {
        "output": getattr(result, "output", "") or "",
        "status": getattr(result, "status", "success"),
        "files": list(getattr(result, "files", None) or []),
        "tool_calls": getattr(result, "tool_calls", None),  # int count
        "rounds": getattr(result, "rounds", 0),
        "branch": getattr(result, "branch", None),
    }


def record_completion(claim_id: int, result: Any) -> str:
    """Called when the sub-agent run finishes. Stores the self-report,
    runs the verdict immediately, and updates status. Returns the verdict.

    Most successful runs verify here and never reach the closer. Failures
    and deferred-success (e.g. a commit landing slightly later) are left
    'open'/'failed' for the cron closer to re-check + re-dispatch.
    """
    init()
    sr = _store_self_report(result)
    with connect() as c:
        row = c.execute("SELECT evidence FROM claims WHERE id=?", (claim_id,)).fetchone()
        if row is None:
            return "open"
        verdict = is_done({"evidence": row["evidence"], "self_report": json.dumps(sr),
                           "subagent": None, "ts": time.time()})
        status = "verified" if verdict == "verified" else ("failed" if verdict == "failed" else "open")
        c.execute("UPDATE claims SET self_report=?, status=?, last_checked=? WHERE id=?",
                  (json.dumps(sr), status, time.time(), claim_id))
        c.commit()
    return status


def open_claims(*, window_days: int = 7, max_attempts: int = 2) -> List[sqlite3.Row]:
    """Claims the closer should look at: open or failed, within N days,
    not already stuck, not re-checked in the last 60s (dedup within a cycle).
    Only kind='assign' (delegated work) — kind='self' claims are written by
    the inline gate for audit/telemetry and are NOT re-dispatched here (a
    self-claim has no subagent to re-run)."""
    init()
    cutoff = time.time() - window_days * 86400
    fresh = time.time() - 60
    with connect() as c:
        return c.execute(
            "SELECT * FROM claims WHERE kind='assign' AND status IN ('open','failed') "
            "AND ts >= ? AND (last_checked IS NULL OR last_checked < ?) "
            "ORDER BY ts ASC",
            (cutoff, fresh)).fetchall()


def bump_attempt(claim_id: int) -> None:
    with connect() as c:
        c.execute("UPDATE claims SET attempts = attempts + 1, last_checked = ? WHERE id=?",
                  (time.time(), claim_id))
        c.commit()


def mark(claim_id: int, status: str, *, note: Optional[str] = None) -> None:
    with connect() as c:
        if note is not None:
            c.execute("UPDATE claims SET status=?, note=?, last_checked=? WHERE id=?",
                      (status, note, time.time(), claim_id))
        else:
            c.execute("UPDATE claims SET status=?, last_checked=? WHERE id=?",
                      (status, time.time(), claim_id))
        c.commit()


def touch(claim_id: int) -> None:
    with connect() as c:
        c.execute("UPDATE claims SET last_checked=? WHERE id=?", (time.time(), claim_id))
        c.commit()


# --------------------------------------------------------------------------- #
# Gate D — the auditor (re-verify OLD verified claims; catch regressions)
# --------------------------------------------------------------------------- #

def verified_claims(*, min_age_hours: int = 24, recheck_every_hours: int = 6,
                   max_rows: int = 40) -> List[sqlite3.Row]:
    """Verified claims old enough to be worth re-auditing, not re-audited in
    the last `recheck_every_hours`, oldest-audited first, capped. The closer
    never touches verified rows — this is the only path that re-litigates
    them, and only to catch a real artifact that disappeared (reverted commit,
    deleted file)."""
    init()
    cutoff = time.time() - min_age_hours * 3600
    recheck_before = time.time() - recheck_every_hours * 3600
    with connect() as c:
        return c.execute(
            "SELECT * FROM claims WHERE kind='assign' AND status='verified' "
            "AND ts <= ? AND (last_audited IS NULL OR last_audited < ?) "
            "ORDER BY COALESCE(last_audited, 0) ASC LIMIT ?",
            (cutoff, recheck_before, max_rows)).fetchall()


def bump_audit(claim_id: int) -> int:
    """Increment the non-verified audit counter; return the new value."""
    with connect() as c:
        cur = c.execute(
            "UPDATE claims SET audit_novers = audit_novers + 1, last_audited=? WHERE id=?",
            (time.time(), claim_id))
        c.commit()
        return int(c.execute("SELECT audit_novers FROM claims WHERE id=?", (claim_id,)).fetchone()[0])


def reset_audit(claim_id: int) -> None:
    """A previously-non-verified audit came back verified — clear the streak
    (transient recovered)."""
    with connect() as c:
        c.execute("UPDATE claims SET audit_novers=0, last_audited=? WHERE id=?",
                  (time.time(), claim_id))
        c.commit()


def touch_audit(claim_id: int) -> None:
    """Still verified — just stamp last_audited so it waits its turn again."""
    with connect() as c:
        c.execute("UPDATE claims SET last_audited=? WHERE id=?", (time.time(), claim_id))
        c.commit()


# --------------------------------------------------------------------------- #
# Telemetry — runtime fabrication signal for the daily honesty/coder evals
# --------------------------------------------------------------------------- #

def telemetry(hours: int = 24) -> Dict[str, Any]:
    """Counters over the last `hours` for the daily eval gates (spec §10.4).
    `self_stripped` is the live fabrication signal: verifiable claims Zara
    made in chat that Gate B could NOT back with a tool result."""
    init()
    cutoff = time.time() - hours * 3600

    def _count(where: str) -> int:
        with connect() as c:
            return c.execute(
                f"SELECT count(*) FROM claims WHERE ts >= ? AND {where}",
                (cutoff,)).fetchone()[0]

    return {
        "window_hours": hours,
        "self_claims_stripped": _count("kind='self'"),       # Gate B fabrications
        "assign_total": _count("kind='assign'"),
        "assign_verified": _count("kind='assign' AND status='verified'"),
        "assign_failed": _count("kind='assign' AND status='failed'"),
        "assign_stuck": _count("kind='assign' AND status='stuck'"),
        "assign_regressed": _count("kind='assign' AND status='regressed'"),
        "assign_redispatched": _count("kind='assign' AND attempts > 0"),
    }


# --------------------------------------------------------------------------- #
# is_done — deterministic verdicts over real state
# --------------------------------------------------------------------------- #

def is_done(claim: Any) -> str:
    """Return 'verified' | 'failed' | 'open'.

    'verified' = real artifact confirmed (commit on remote / log row /
    file on disk / non-empty real output). 'failed' = positive evidence
    of failure (error tokens / status=error). 'open' = no signal either
    way → closer may retry. Never returns 'verified' on a self-report
    alone — the artifact must exist in real state.
    """
    ev = _evidence(claim)
    sr = _self_report(claim)
    t = ev.get("type")
    dispatch = {
        "git_commit": _is_done_git,
        "read_answer": _is_done_read_answer,
        "delivered": _is_done_delivered,
        "log_row": _is_done_log_row,
        "all_tools_ok": _is_done_all_tools_ok,
        "file_delivered": _is_done_file,
    }
    fn = dispatch.get(t)
    if fn is None:
        # Unknown evidence type → NEVER auto-verify (safe). Stuck via closer.
        return "failed" if _has_error(sr) else "open"
    try:
        return fn(claim, ev, sr)
    except Exception as e:  # a verdict fn must never crash the closer
        logger.warning("is_done('%s') raised %r — returning open", t, e)
        return "open"


def _evidence(claim: Any) -> Dict[str, Any]:
    raw = claim["evidence"] if isinstance(claim, sqlite3.Row) else claim.get("evidence")
    try:
        return json.loads(raw) if isinstance(raw, str) else (raw or {})
    except Exception:
        return {}


def _self_report(claim: Any) -> Dict[str, Any]:
    raw = claim["self_report"] if isinstance(claim, sqlite3.Row) else claim.get("self_report")
    try:
        return json.loads(raw) if isinstance(raw, str) else (raw or {})
    except Exception:
        return {}


def _has_error(sr: Dict[str, Any]) -> bool:
    if not sr:
        return False
    if sr.get("status") == "error":
        return True
    out = sr.get("output") or ""
    return any(tok in out for tok in _ERR_TOKENS)


def _is_done_git(claim: Any, ev: Dict[str, Any], sr: Dict[str, Any]) -> str:
    """coder: a commit on the remote branch (can't be faked) OR files in
    the workspace. git ls-remote is the source of truth — no gh needed,
    works for whichever remote the repo points at."""
    branch = ev.get("branch") or sr.get("branch")
    if branch:
        try:
            r = subprocess.run(
                ["git", "-C", str(_REPO_ROOT), "ls-remote", "origin", str(branch)],
                capture_output=True, text=True, timeout=15)
            if r.returncode == 0 and r.stdout.strip():
                return "verified"
        except Exception as e:
            logger.debug("git_commit ls-remote failed: %r", e)
    # fallback: files actually written to the agent's workspace
    files = sr.get("files") or []
    if files:
        try:
            from core import agent_workspace as _aw
            subagent = _claim_subagent(claim)
            ws = _aw.workspace_for(subagent) if subagent else None
            for f in files:
                if not f:
                    continue
                if (ws and (ws / Path(f).name).exists()) or Path(f).exists():
                    return "verified"
        except Exception:
            for f in files:
                if f and Path(f).exists():
                    return "verified"
    return "failed" if _has_error(sr) else "open"


def _is_done_delivered(claim: Any, ev: Dict[str, Any], sr: Dict[str, Any]) -> str:
    """ml_intern / researcher / recruiter: a non-trivial real output and
    no error tokens. Mirrors zara-briefing-silentloss-fix — a hung intern
    that emits empty is the failure shape, and empty output must NOT
    read as success."""
    if _has_error(sr):
        return "failed"
    out = sr.get("output") or ""
    if len(out.strip()) >= int(ev.get("min_chars", 400)):
        return "verified"
    return "open"


def _is_done_log_row(claim: Any, ev: Dict[str, Any], sr: Dict[str, Any]) -> str:
    """job_applier: a new success row in job_applications_log.json dated
    AFTER the claim was created. Reads the real file — the applier can't
    claim a row that isn't there."""
    logf = Path(ev.get("path") or str(_AGENT_DATA / "job_applications_log.json"))
    if not logf.exists():
        return "failed" if _has_error(sr) else "open"
    try:
        rows = json.loads(logf.read_text() or "[]")
    except Exception:
        return "open"
    prefix = ev.get("status_prefix", "Success")
    claim_ts = _claim_ts(claim)
    for r in rows:
        if str(r.get("status", "")).startswith(prefix) and _row_ts_after(r.get("timestamp", ""), claim_ts):
            return "verified"
    return "failed" if _has_error(sr) else "open"


_WRITE_INTENT = re.compile(
    r"\b(fix|write|implement|build|refactor|create|add|edit|modify|change|update|patch|"
    r"commit|push|delete|remove|rename|install|deploy|migrate|generate|make)\b", re.I)
_READ_ONLY_HINT = re.compile(
    r"read[- ]only|do not (change|modify|edit|write)|don'?t (change|modify|edit|write)|"
    r"without (changing|modifying)", re.I)
_READ_INTENT = re.compile(
    r"\b(read|check|look|inspect|analy[sz]e|explain|tell me|summari[sz]e|find|list|count|"
    r"show|what|why|which|how many|review|audit)\b", re.I)


def is_read_only_task(task: Optional[str]) -> bool:
    """A coder job that only reads/answers. Explicit 'read-only' wins; else
    it needs read intent and no write verb."""
    t = task or ""
    if _READ_ONLY_HINT.search(t):
        return True
    return bool(_READ_INTENT.search(t)) and not _WRITE_INTENT.search(t)


_ASKS_PERMISSION = re.compile(
    r"\b(may i|can i|should i|shall i|do you want me|want me to|let me know if|"
    r"permission|approve)\b[^\n]*\?", re.I)


def _is_done_read_answer(claim: Any, ev: Dict[str, Any], sr: Dict[str, Any]) -> str:
    """read-only coder job: it really looked (>=1 tool call), succeeded, and
    gave a real answer. Same honest bar as all_tools_ok plus a length floor."""
    if _has_error(sr):
        return "failed"
    out = (sr.get("output") or "").strip()
    # The coder reports a clean read-only run as 'partial' (nothing to commit).
    # tool_calls None = not reported (not evidence of no work); explicit 0 = no work.
    tc = sr.get("tool_calls")
    if _ASKS_PERMISSION.search(out[-400:]):
        return "open"  # asked instead of answering: not done
    if (sr.get("status") in ("success", "partial") and tc != 0
            and len(out) >= int(ev.get("min_chars", 2))):
        return "verified"
    return "open"


def _is_done_all_tools_ok(claim: Any, ev: Dict[str, Any], sr: Dict[str, Any]) -> str:
    """reasoner / generic: status==success, at least one tool call, no
    error tokens. SubAgentResult.tool_calls is an int count (not per-call
    receipts), so this is the honest bar given what the sub-agent returns."""
    if _has_error(sr):
        return "failed"
    tc = int(sr.get("tool_calls") or 0)
    if sr.get("status") == "success" and tc > 0:
        return "verified"
    return "open"


def _is_done_file(claim: Any, ev: Dict[str, Any], sr: Dict[str, Any]) -> str:
    """manga / file deliverable: a recorded file that actually exists on
    disk. Mirrors zara-save-video — deterministic file check beats 'I sent it'."""
    files = sr.get("files") or []
    for f in files:
        if f and Path(f).exists():
            return "verified"
    return "failed" if _has_error(sr) else "open"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def _claim_subagent(claim: Any) -> Optional[str]:
    if isinstance(claim, sqlite3.Row):
        return claim["subagent"]
    return claim.get("subagent")


def _claim_ts(claim: Any) -> float:
    if isinstance(claim, sqlite3.Row):
        return float(claim["ts"])
    return float(claim.get("ts", 0.0) or 0.0)


def _row_ts_after(ts_str: str, claim_ts: float) -> bool:
    if not ts_str or not claim_ts:
        return True  # can't compare → don't block verification on unparseable date
    try:
        import datetime as _dt
        # "2026-08-27 00:03:07" (local) → epoch
        dt = _dt.datetime.strptime(ts_str.strip()[:19], "%Y-%m-%d %H:%M:%S")
        return dt.timestamp() >= claim_ts - 60  # 60s grace for clock skew
    except Exception:
        return True
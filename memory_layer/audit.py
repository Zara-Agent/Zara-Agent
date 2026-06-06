"""memory_layer/audit.py — commit audit log (one JSONL row per pre-commit check).

Every time the pre-commit hook runs (Phase 4), it appends one row to
``agent_commits.jsonl`` so we have a record of what was checked, by whom,
and whether PII was found. The format is append-only and stable — once
written, a row should never be mutated.

Schema (one JSON object per line)::

    {
      "ts_iso":   "2026-06-05T12:00:00Z",
      "repo":     "owner/zara-memory",
      "actor":    "agent" | "operator" | "cron",
      "sha":      "abc1234" | null,
      "message":  "[agent] archive 2026-06-05T12:00:00Z",
      "files":    ["data/2026-06-04.md", "data/index.sqlite"],
      "pii_clean": true,
      "pii_spans": [{"kind": "email", "start": 17, "end": 33, "value": "s..."}]
    }

The ``pii_spans`` field is the same shape as ``memory_layer.pii.PIISpan``,
serialised as a dict. We never log the *value* of the PII span in a
commit-blocked row (the commit didn't happen, so the file's contents
are the same as on disk — the value is already on disk if the file was
staged). We do log ``kind`` + ``start`` + ``end`` so a postmortem can
locate the offending substring without re-running the scan.
"""
from __future__ import annotations

import json
import os
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# public types
# ---------------------------------------------------------------------------

@dataclass
class AuditEntry:
    ts_iso: str
    repo: str
    actor: str            # "agent" | "operator" | "cron"
    sha: Optional[str]
    message: str
    files: list[str]
    pii_clean: bool
    pii_spans: list[dict] = field(default_factory=list)


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------

def append_audit_entry(audit_path: Path, entry: AuditEntry) -> None:
    """Append one row to the audit log. Atomic-ish: build the new line
    in a ``.tmp`` file, then concatenate the existing log (if any)
    with the new line under a single open/replace. A crash mid-write
    never produces a half-line JSON record — at worst, we lose the
    new line (the old log is still intact)."""
    audit_path = Path(audit_path)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(asdict(entry), ensure_ascii=False, sort_keys=True) + "\n"
    tmp = audit_path.with_suffix(audit_path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())
    # append tmp → audit_path atomically. Use shutil.copy + truncate
    # pattern: copy tmp onto audit_path, then re-append the original
    # file (if any). Simpler & correct: read existing, write new = old
    # + line under one open.
    existing = ""
    if audit_path.exists():
        existing = audit_path.read_text(encoding="utf-8")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(existing)
        f.write(line)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, audit_path)


def read_recent_audits(audit_path: Path, limit: int = 50) -> list[AuditEntry]:
    """Return the most recent ``limit`` entries (newest first).

    Missing file → empty list. Bad JSON on a line → skip that line
    (corruption shouldn't lose the entire log)."""
    audit_path = Path(audit_path)
    if not audit_path.exists():
        return []
    out: list[AuditEntry] = []
    # Read backwards from the end: tail the file's last ``limit`` lines.
    # Naive impl: read all, slice. Fine for our scale (one row per
    # archive, not per turn).
    with open(audit_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    for raw in reversed(lines[-limit:]):
        raw = raw.strip()
        if not raw:
            continue
        try:
            d = json.loads(raw)
        except json.JSONDecodeError:
            continue
        try:
            out.append(AuditEntry(
                ts_iso=d["ts_iso"],
                repo=d["repo"],
                actor=d["actor"],
                sha=d.get("sha"),
                message=d["message"],
                files=list(d.get("files", [])),
                pii_clean=bool(d.get("pii_clean", True)),
                pii_spans=list(d.get("pii_spans", [])),
            ))
        except (KeyError, TypeError):
            # malformed entry — skip rather than crash the reader
            continue
    return out


def now_iso() -> str:
    """Return the current UTC time as an ISO 8601 string with a 'Z' suffix."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# Re-entrant lock for callers that write many entries quickly. Each
# call to ``append_audit_entry`` is already atomic via os.replace, but
# the lock makes the *batch* ordered.
_append_lock = threading.Lock()


def append_audit_entry_locked(audit_path: Path, entry: AuditEntry) -> None:
    """Same as ``append_audit_entry`` but holds a process-wide lock so
    concurrent writers (e.g. multiple archive jobs) don't interleave
    the tmp+replace dance."""
    with _append_lock:
        append_audit_entry(audit_path, entry)

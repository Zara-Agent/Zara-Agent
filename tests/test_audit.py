"""
tests/test_audit.py — tests for memory_layer/audit.py.

Run:  python tests/test_audit.py

Covers:
  - append_audit_entry creates the file
  - read_recent_audits returns rows newest-first
  - missing file → empty list
  - bad JSON on a line is skipped, rest survive
  - one entry per line in the JSONL file
  - concurrent writers via the locked variant don't interleave
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory_layer.audit import (
    AuditEntry,
    append_audit_entry,
    append_audit_entry_locked,
    read_recent_audits,
    now_iso,
)


def _entry(ts: str = "2026-06-05T12:00:00Z", **overrides) -> AuditEntry:
    base = dict(
        ts_iso=ts,
        repo="owner/zara-memory",
        actor="agent",
        sha="abc1234",
        message="[agent] archive 2026-06-05T12:00:00Z",
        files=["data/2026-06-04.md"],
        pii_clean=True,
        pii_spans=[],
    )
    base.update(overrides)
    return AuditEntry(**base)


# ---------------------------------------------------------------------------
# append + read
# ---------------------------------------------------------------------------

def test_append_and_read_audit_entry():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "audit.jsonl"
        e = _entry()
        append_audit_entry(path, e)
        rows = read_recent_audits(path)
        assert len(rows) == 1
        assert rows[0].ts_iso == e.ts_iso
        assert rows[0].repo == e.repo
        assert rows[0].actor == e.actor
        assert rows[0].sha == e.sha
        assert rows[0].message == e.message
        assert rows[0].files == e.files
        assert rows[0].pii_clean is True
        assert rows[0].pii_spans == []


def test_read_recent_audits_newest_first():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "audit.jsonl"
        for i in range(5):
            append_audit_entry(path, _entry(ts=f"2026-06-05T12:00:0{i}Z"))
        rows = read_recent_audits(path)
        assert len(rows) == 5
        # newest is i=4 → "T12:00:04Z"
        assert rows[0].ts_iso == "2026-06-05T12:00:04Z"
        assert rows[-1].ts_iso == "2026-06-05T12:00:00Z"


def test_read_recent_audits_respects_limit():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "audit.jsonl"
        for i in range(10):
            append_audit_entry(path, _entry(ts=f"2026-06-05T12:00:{i:02d}Z"))
        rows = read_recent_audits(path, limit=3)
        assert len(rows) == 3


def test_read_recent_audits_missing_file_returns_empty():
    rows = read_recent_audits(Path("/nonexistent/audit.jsonl"))
    assert rows == []


def test_audit_jsonl_one_entry_per_line():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "audit.jsonl"
        for i in range(3):
            append_audit_entry(path, _entry(ts=f"2026-06-05T12:00:0{i}Z"))
        text = path.read_text(encoding="utf-8")
        lines = [ln for ln in text.splitlines() if ln.strip()]
        assert len(lines) == 3
        for ln in lines:
            json.loads(ln)  # must parse


def test_audit_handles_bad_json_lines_gracefully():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "audit.jsonl"
        append_audit_entry(path, _entry(ts="2026-06-05T12:00:00Z"))
        # corrupt line in the middle
        with open(path, "a", encoding="utf-8") as f:
            f.write("this is not json\n")
        append_audit_entry(path, _entry(ts="2026-06-05T12:00:01Z"))
        rows = read_recent_audits(path)
        # bad line skipped; 2 valid survive
        assert len(rows) == 2
        assert rows[0].ts_iso == "2026-06-05T12:00:01Z"
        assert rows[1].ts_iso == "2026-06-05T12:00:00Z"


def test_audit_handles_missing_keys_gracefully():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "audit.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            # missing required keys
            f.write(json.dumps({"ts_iso": "x", "actor": "agent"}) + "\n")
            # ts_iso missing
            f.write(json.dumps({"repo": "x", "actor": "agent"}) + "\n")
        rows = read_recent_audits(path)
        # both malformed → empty
        assert rows == []


def test_audit_creates_parent_dir():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "deep" / "nested" / "audit.jsonl"
        append_audit_entry(path, _entry())
        assert path.exists()


# ---------------------------------------------------------------------------
# pii_spans
# ---------------------------------------------------------------------------

def test_audit_with_pii_spans():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "audit.jsonl"
        e = _entry(pii_clean=False, pii_spans=[
            {"kind": "email", "start": 17, "end": 33,
             "value": "owner@example.com"},
        ])
        append_audit_entry(path, e)
        rows = read_recent_audits(path)
        assert len(rows) == 1
        assert rows[0].pii_clean is False
        assert len(rows[0].pii_spans) == 1
        assert rows[0].pii_spans[0]["kind"] == "email"


# ---------------------------------------------------------------------------
# locked append
# ---------------------------------------------------------------------------

def test_audit_locked_concurrent_writers_dont_lose_rows():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "audit.jsonl"

        def writer(i: int) -> None:
            for j in range(10):
                append_audit_entry_locked(
                    path, _entry(ts=f"2026-06-05T12:{i:02d}:{j:02d}Z"))

        threads = [threading.Thread(target=writer, args=(i,)) for i in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        rows = read_recent_audits(path, limit=1000)
        # 5 writers × 10 each = 50 rows, all present
        assert len(rows) == 50


# ---------------------------------------------------------------------------
# now_iso
# ---------------------------------------------------------------------------

def test_now_iso_format():
    s = now_iso()
    # matches YYYY-MM-DDTHH:MM:SSZ
    assert len(s) == 20
    assert s[4] == "-" and s[7] == "-" and s[10] == "T" and s[-1] == "Z"


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------

def _run_all() -> None:
    tests = sorted(
        (name, fn)
        for name, fn in globals().items()
        if name.startswith("test_") and callable(fn)
    )
    failed = 0
    for name, fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {type(exc).__name__}: {exc}")
        else:
            print(f"ok    {name}")
    total = len(tests)
    passed = total - failed
    print(f"\n{passed}/{total} tests passed" + (f", {failed} failed" if failed else ""))
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    _run_all()

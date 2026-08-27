"""Tests for cron.receipts_auditor — Gate D. Spec §11 spirit: re-verify old
verified claims; regression must persist past grace; ping once."""

import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import receipts as R  # noqa: E402


def _run(coro):
    import asyncio
    return asyncio.new_event_loop().run_until_complete(coro)


@pytest.fixture()
def tmpdb(tmp_path, monkeypatch):
    monkeypatch.setenv("ZARA_RECEIPTS_DB", str(tmp_path / "r.sqlite"))
    monkeypatch.setattr(R, "_AGENT_DATA", tmp_path)
    R.init()
    return tmp_path / "r.sqlite"


def _seed_verified(db, subagent, ev, sr, age_hours=30, audit_novers=0, last_audited=None):
    c = sqlite3.connect(str(db))
    c.row_factory = sqlite3.Row
    c.execute(
        "INSERT INTO claims (chat_id, ts, kind, subagent, task_text, evidence, "
        "self_report, status, attempts, audit_novers, last_audited) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (1, time.time() - age_hours * 3600, "assign", subagent, "do it",
         json.dumps(ev), json.dumps(sr), "verified", 0, audit_novers, last_audited))
    c.commit()
    row = c.execute("SELECT * FROM claims ORDER BY id DESC LIMIT 1").fetchone()
    c.close()
    return row


def _git_ok(*a, **k):
    return subprocess.CompletedProcess(a[0], 0, stdout="abc\trefs/heads/x\n", stderr="")


def _git_empty(*a, **k):
    return subprocess.CompletedProcess(a[0], 1, stdout="", stderr="")


def test_auditor_disabled(tmpdb, monkeypatch):
    monkeypatch.setenv("ZARA_RECEIPT_AUDITOR", "0")
    from cron import receipts_auditor as A
    assert "disabled" in _run(A.tick())


def test_auditor_nothing_to_recheck(tmpdb, monkeypatch):
    monkeypatch.setenv("ZARA_RECEIPT_AUDITOR", "1")
    from cron import receipts_auditor as A
    assert "nothing to re-check" in _run(A.tick())


def test_still_verified_no_regression(tmpdb, monkeypatch):
    monkeypatch.setattr(R.subprocess, "run", _git_ok)
    _seed_verified(tmpdb, "coder", R.evidence_spec_for("coder", branch="r/x"),
                   {"branch": "r/x", "files": [], "output": "done", "status": "success"})
    from cron import receipts_auditor as A
    out = _run(A.tick())
    assert "0 regressed" in out
    c = sqlite3.connect(str(tmpdb)); r = c.execute("SELECT status,audit_novers FROM claims").fetchone(); c.close()
    assert r[0] == "verified" and r[1] == 0


def test_regression_after_grace_pings_once(tmpdb, monkeypatch):
    monkeypatch.setattr(R.subprocess, "run", _git_empty)
    # branch gone, no files → is_done "open". Seed with audit_novers already 1
    # so one more non-verified pass hits the grace=2 threshold.
    _seed_verified(tmpdb, "coder", R.evidence_spec_for("coder", branch="r/x"),
                   {"branch": "r/x", "files": [], "output": "done", "status": "success"},
                   audit_novers=1)
    import cron.receipts_auditor as A
    pings = []
    monkeypatch.setattr(A, "ping_owner", lambda *a, **k: pings.append(a) or True)
    out = _run(A.tick())
    assert "1 regressed" in out
    assert len(pings) == 1
    c = sqlite3.connect(str(tmpdb)); r = c.execute("SELECT status FROM claims").fetchone(); c.close()
    assert r[0] == "regressed"


def test_transient_recovered_no_ping(tmpdb, monkeypatch):
    monkeypatch.setattr(R.subprocess, "run", _git_ok)  # still verified
    # had one non-verified pass (audit_novers=1) but now recovered
    _seed_verified(tmpdb, "coder", R.evidence_spec_for("coder", branch="r/x"),
                   {"branch": "r/x", "files": [], "output": "done", "status": "success"},
                   audit_novers=1)
    import cron.receipts_auditor as A
    pings = []
    monkeypatch.setattr(A, "ping_owner", lambda *a, **k: pings.append(a) or True)
    out = _run(A.tick())
    assert "0 regressed" in out and "1 recovered" in out
    assert pings == []
    c = sqlite3.connect(str(tmpdb)); r = c.execute("SELECT audit_novers FROM claims").fetchone(); c.close()
    assert r[0] == 0


def test_first_nonverified_below_grace_no_ping(tmpdb, monkeypatch):
    monkeypatch.setattr(R.subprocess, "run", _git_empty)
    _seed_verified(tmpdb, "coder", R.evidence_spec_for("coder", branch="r/x"),
                   {"branch": "r/x", "files": [], "output": "done", "status": "success"},
                   audit_novers=0)  # first non-verified pass → bump to 1, below grace 2
    import cron.receipts_auditor as A
    pings = []
    monkeypatch.setattr(A, "ping_owner", lambda *a, **k: pings.append(a) or True)
    out = _run(A.tick())
    assert "0 regressed" in out
    assert pings == []
    c = sqlite3.connect(str(tmpdb)); r = c.execute("SELECT audit_novers,status FROM claims").fetchone(); c.close()
    assert r[0] == 1 and r[1] == "verified"  # still verified, streak bumped


def test_recently_audited_skipped(tmpdb, monkeypatch):
    monkeypatch.setattr(R.subprocess, "run", _git_ok)
    _seed_verified(tmpdb, "coder", R.evidence_spec_for("coder", branch="r/x"),
                   {"branch": "r/x", "files": [], "output": "done", "status": "success"},
                   last_audited=time.time() - 60)  # audited 1 min ago → within 6h
    import cron.receipts_auditor as A
    assert "nothing to re-check" in _run(A.tick())


def test_too_young_skipped(tmpdb, monkeypatch):
    monkeypatch.setattr(R.subprocess, "run", _git_ok)
    _seed_verified(tmpdb, "coder", R.evidence_spec_for("coder", branch="r/x"),
                   {"branch": "r/x", "files": [], "output": "done", "status": "success"},
                   age_hours=1)  # only 1h old, below 24h min_age
    import cron.receipts_auditor as A
    assert "nothing to re-check" in _run(A.tick())
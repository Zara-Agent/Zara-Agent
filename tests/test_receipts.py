"""Tests for core.receipts + cron.receipts_closer — Gate C.

Pure functions over the ledger + fake SubAgentResult-shaped dicts. No
model, no network (git ls-remote monkeypatched, log/file use temp dirs).
Covers the spec §11 test plan.
"""

import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

# Make the Pi repo importable when run from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import receipts as R  # noqa: E402


@pytest.fixture()
def tmpdb(tmp_path, monkeypatch):
    db = tmp_path / "receipts.sqlite"
    monkeypatch.setenv("ZARA_RECEIPTS_DB", str(db))
    # point agent_data at tmp so log_row / file defaults land there
    monkeypatch.setattr(R, "_AGENT_DATA", tmp_path)
    R.init()
    return db


def _claim(db, evidence, self_report=None, subagent="coder", status="open",
           attempts=0, ts=None):
    c = sqlite3.connect(str(db))
    c.row_factory = sqlite3.Row
    c.execute(
        "INSERT INTO claims (chat_id, ts, kind, subagent, task_text, evidence, "
        "self_report, status, attempts) VALUES (?,?,?,?,?,?,?,?,?)",
        (1, ts or time.time(), "assign", subagent, "do the thing",
         json.dumps(evidence), json.dumps(self_report or {}), status, attempts))
    c.commit()
    row = c.execute("SELECT * FROM claims ORDER BY id DESC LIMIT 1").fetchone()
    c.close()
    return row


# ----------------------------- evidence_spec_for --------------------------- #

def test_spec_coder_has_git_commit(tmpdb):
    ev = R.evidence_spec_for("coder")
    assert ev["type"] == "git_commit"
    assert ev["fallback"]["type"] == "files_in_run"


def test_spec_ml_intern_delivered(tmpdb):
    assert R.evidence_spec_for("ml_intern")["type"] == "delivered"
    assert R.evidence_spec_for("ml_intern")["min_chars"] == 400


def test_spec_default_all_tools_ok(tmpdb):
    assert R.evidence_spec_for("reasoner")["type"] == "all_tools_ok"
    assert R.evidence_spec_for("totally_unknown")["type"] == "all_tools_ok"


# ----------------------------- is_done: git_commit -------------------------- #

def _fake_git_ok(*a, **k):
    r = subprocess.CompletedProcess(a[0], 0, stdout="abc123\trefs/heads/x\n", stderr="")
    return r


def _fake_git_empty(*a, **k):
    return subprocess.CompletedProcess(a[0], 1, stdout="", stderr="not found")


def test_git_commit_branch_on_remote_verified(tmpdb, monkeypatch):
    monkeypatch.setattr(R.subprocess, "run", _fake_git_ok)
    row = _claim(tmpdb, R.evidence_spec_for("coder", branch="rhea/x"),
                 self_report={"branch": "rhea/x", "files": [], "output": "done", "status": "success"})
    assert R.is_done(row) == "verified"


def test_git_commit_no_remote_no_files_open(tmpdb, monkeypatch):
    monkeypatch.setattr(R.subprocess, "run", _fake_git_empty)
    row = _claim(tmpdb, R.evidence_spec_for("coder", branch="rhea/x"),
                 self_report={"branch": "rhea/x", "files": [], "output": "wip", "status": "success"})
    assert R.is_done(row) == "open"


def test_git_commit_error_tokens_failed(tmpdb, monkeypatch):
    monkeypatch.setattr(R.subprocess, "run", _fake_git_empty)
    row = _claim(tmpdb, R.evidence_spec_for("coder", branch="rhea/x"),
                 self_report={"branch": "rhea/x", "files": [], "output": "❌ the run failed", "status": "error"})
    assert R.is_done(row) == "failed"


def test_git_commit_files_fallback_verified(tmpdb, monkeypatch):
    monkeypatch.setattr(R.subprocess, "run", _fake_git_empty)
    # bypass workspace lookup by giving an absolute existing path
    f = tmpdb.parent / "out.txt"
    f.write_text("x")
    row = _claim(tmpdb, R.evidence_spec_for("coder", branch=None),
                 self_report={"branch": None, "files": [str(f)], "output": "ok", "status": "success"})
    assert R.is_done(row) == "verified"


# ----------------------------- is_done: delivered -------------------------- #

def test_delivered_long_output_verified(tmpdb):
    row = _claim(tmpdb, R.evidence_spec_for("ml_intern"),
                 self_report={"output": "x" * 500, "status": "success"}, subagent="ml_intern")
    assert R.is_done(row) == "verified"


def test_delivered_empty_output_open(tmpdb):
    row = _claim(tmpdb, R.evidence_spec_for("ml_intern"),
                 self_report={"output": "", "status": "success"}, subagent="ml_intern")
    assert R.is_done(row) == "open"


def test_delivered_error_failed(tmpdb):
    row = _claim(tmpdb, R.evidence_spec_for("ml_intern"),
                 self_report={"output": "Traceback ...", "status": "error"}, subagent="ml_intern")
    assert R.is_done(row) == "failed"


# ----------------------------- is_done: log_row ---------------------------- #

def test_log_row_success_after_claim_verified(tmpdb):
    logf = tmpdb.parent / "job_applications_log.json"
    monkeypatch_target = tmpdb  # not used
    logf.write_text(json.dumps([
        {"timestamp": "2020-01-01 00:00:00", "status": "Success/Bridge"},
        {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() + 5)),
         "status": "Success/Bridge Generated", "job_title": "x"},
    ]))
    ev = {"type": "log_row", "path": str(logf), "status_prefix": "Success"}
    row = _claim(tmpdb, ev, self_report={"output": "applied", "status": "success"}, subagent="job_applier")
    assert R.is_done(row) == "verified"


def test_log_row_no_new_row_open(tmpdb):
    logf = tmpdb.parent / "job_applications_log.json"
    logf.write_text(json.dumps([{"timestamp": "2020-01-01 00:00:00", "status": "Success/x"}]))
    ev = {"type": "log_row", "path": str(logf), "status_prefix": "Success"}
    row = _claim(tmpdb, ev, self_report={"output": "wip", "status": "success"}, subagent="job_applier")
    assert R.is_done(row) == "open"


def test_log_row_missing_file_open(tmpdb):
    ev = {"type": "log_row", "path": str(tmpdb.parent / "nope.json"), "status_prefix": "Success"}
    row = _claim(tmpdb, ev, self_report={"output": "", "status": "success"}, subagent="job_applier")
    assert R.is_done(row) == "open"


# ----------------------------- is_done: all_tools_ok ----------------------- #

def test_all_tools_ok_verified(tmpdb):
    row = _claim(tmpdb, R.evidence_spec_for("reasoner"),
                 self_report={"output": "reasoned about it", "status": "success", "tool_calls": 3},
                 subagent="reasoner")
    assert R.is_done(row) == "verified"


def test_all_tools_ok_zero_tools_open(tmpdb):
    row = _claim(tmpdb, R.evidence_spec_for("reasoner"),
                 self_report={"output": "hmm", "status": "success", "tool_calls": 0},
                 subagent="reasoner")
    assert R.is_done(row) == "open"


def test_all_tools_ok_error_failed(tmpdb):
    row = _claim(tmpdb, R.evidence_spec_for("reasoner"),
                 self_report={"output": "[error] boom", "status": "error", "tool_calls": 2},
                 subagent="reasoner")
    assert R.is_done(row) == "failed"


# ----------------------------- is_done: file_delivered --------------------- #

def test_file_delivered_exists_verified(tmpdb):
    f = tmpdb.parent / "manga.pdf"
    f.write_text("x")
    row = _claim(tmpdb, R.evidence_spec_for("manga"),
                 self_report={"files": [str(f)], "output": "sent", "status": "success"},
                 subagent="manga")
    assert R.is_done(row) == "verified"


def test_file_delivered_missing_open(tmpdb):
    row = _claim(tmpdb, R.evidence_spec_for("manga"),
                 self_report={"files": ["/no/such/file.pdf"], "output": "sent", "status": "success"},
                 subagent="manga")
    assert R.is_done(row) == "open"


# ----------------------------- unknown type → safe ------------------------- #

def test_unknown_evidence_type_never_verified(tmpdb):
    row = _claim(tmpdb, {"type": "magic"},
                 self_report={"output": "done", "status": "success"})
    assert R.is_done(row) == "open"


# ----------------------------- record_completion --------------------------- #

class _FakeResult:
    def __init__(self, output, status="success", files=None, tool_calls=2,
                 rounds=1, branch=None):
        self.output = output
        self.status = status
        self.files = files or []
        self.tool_calls = tool_calls
        self.rounds = rounds
        self.branch = branch


def test_record_completion_verifies_good_ml_intern(tmpdb):
    cid = R.insert_claim(chat_id=1, kind="assign", subagent="ml_intern",
                         task_text="research X", evidence=R.evidence_spec_for("ml_intern"))
    status = R.record_completion(cid, _FakeResult("x" * 500))
    assert status == "verified"
    c = sqlite3.connect(str(tmpdb)); r = c.execute("SELECT status FROM claims WHERE id=?", (cid,)).fetchone(); c.close()
    assert r[0] == "verified"


def test_record_completion_leaves_empty_open(tmpdb):
    cid = R.insert_claim(chat_id=1, kind="assign", subagent="ml_intern",
                         task_text="research X", evidence=R.evidence_spec_for("ml_intern"))
    status = R.record_completion(cid, _FakeResult(""))
    assert status == "open"


# ----------------------------- closer loop --------------------------------- #

def _seed_open(db, subagent, attempts=0, ev=None, sr=None):
    c = sqlite3.connect(str(db))
    c.execute(
        "INSERT INTO claims (chat_id, ts, kind, subagent, task_text, evidence, "
        "self_report, status, attempts, last_checked) VALUES (?,?,?,?,?,?,?,?,?,?)",
        (1, time.time(), "assign", subagent, "do it",
         json.dumps(ev or R.evidence_spec_for(subagent)),
         json.dumps(sr or {"output": "", "status": "success", "tool_calls": 0}),
         "open", attempts, 0.0))
    c.commit(); c.close()


def test_closer_verifies_when_artifact_appears(tmp_path, monkeypatch):
    import importlib
    db = tmp_path / "r.sqlite"
    monkeypatch.setenv("ZARA_RECEIPTS_DB", str(db))
    monkeypatch.setattr(R, "_AGENT_DATA", tmp_path)
    R.init()
    # ml_intern claim that initially produced empty, but now has a long output
    _seed_open(db, "ml_intern", attempts=0, sr={"output": "x" * 500, "status": "success"})
    from cron import receipts_closer as C
    importlib.reload(C)
    out = asyncio_run(C.tick())
    assert "1 verified" in out or "verified" in out


def test_closer_respects_max_attempts_and_pings(tmp_path, monkeypatch):
    import importlib
    db = tmp_path / "r.sqlite"
    monkeypatch.setenv("ZARA_RECEIPTS_DB", str(db))
    monkeypatch.setenv("ZARA_RECEIPT_REDISPATCH", "0")  # escalate-only
    monkeypatch.setattr(R, "_AGENT_DATA", tmp_path)
    R.init()
    # a reasoner claim that already burned its attempts, no tools, no error → open forever
    c = sqlite3.connect(str(db))
    c.execute(
        "INSERT INTO claims (chat_id, ts, kind, subagent, task_text, evidence, "
        "self_report, status, attempts, last_checked) VALUES (?,?,?,?,?,?,?,?,?,?)",
        (1, time.time(), "assign", "reasoner", "think",
         json.dumps(R.evidence_spec_for("reasoner")),
         json.dumps({"output": "hmm", "status": "success", "tool_calls": 0}),
         "open", 2, 0.0))
    c.commit(); c.close()
    from cron import receipts_closer as C
    importlib.reload(C)
    pings = []
    monkeypatch.setattr(C, "ping_owner", lambda t: pings.append(t) or True)
    out = asyncio_run(C.tick())
    assert "1 stuck" in out
    assert len(pings) == 1 and "didn't produce" in pings[0]


def test_closer_disabled(tmp_path, monkeypatch):
    monkeypatch.setenv("ZARA_RECEIPTS_DB", str(tmp_path / "r.sqlite"))
    monkeypatch.setenv("ZARA_RECEIPT_CLOSER", "0")
    monkeypatch.setattr(R, "_AGENT_DATA", tmp_path)
    R.init()
    from cron import receipts_closer as C
    assert "disabled" in asyncio_run(C.tick())


def test_closer_nothing_open(tmp_path, monkeypatch):
    monkeypatch.setenv("ZARA_RECEIPTS_DB", str(tmp_path / "r.sqlite"))
    monkeypatch.setattr(R, "_AGENT_DATA", tmp_path)
    R.init()
    from cron import receipts_closer as C
    assert "nothing open" in asyncio_run(C.tick())


def asyncio_run(coro):
    import asyncio
    return asyncio.get_event_loop().run_until_complete(coro) if False else asyncio.new_event_loop().run_until_complete(coro)
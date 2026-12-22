"""Tests for cron.jobs:tick_sentinel_reconcile — the Pi-side change detector
that stands in for the n8n Local-File-Trigger workflow. Runs every 3m,
hashes the watched roots, and appends real changes to the ledger (relayed
at Owner's next turn). First run seeds the hashdb silently (no flood).

Run on the Pi: cd ~/zara/files && python3 -m pytest tests/test_sentinel_reconcile_job.py -v
"""
import asyncio, os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# core.config makedirs at import time (cron.jobs -> core.config chain may run);
# point AGENT_DATA_DIR at a temp dir so the import works in the test shell.
os.environ.setdefault("AGENT_DATA_DIR", "/tmp/zara_test_data")
os.makedirs("/tmp/zara_test_data", exist_ok=True)
import cron.jobs as jobs
import tools.sentinel_event as se


def _patch_roots(monkeypatch, root, sub=("gateway", "tools", "core")):
    """Point the sentinel watcher at a temp tree."""
    for s in sub:
        (root / s).mkdir(exist_ok=True)
    monkeypatch.setattr(se, "_WATCH_ROOTS", [str(root / s) for s in sub])
    monkeypatch.setattr(se, "_FILES_ROOT", str(root))


def test_first_run_seeds_silent(tmp_path, monkeypatch):
    monkeypatch.setenv("ZARA_SENTINEL_HASHDB", str(tmp_path / "hashes.json"))
    monkeypatch.setenv("ZARA_SENTINEL_LEDGER", str(tmp_path / "changes.jsonl"))
    _patch_roots(monkeypatch, tmp_path)
    (tmp_path / "gateway" / "foo.py").write_text("X = 1\n")
    note = asyncio.run(jobs.tick_sentinel_reconcile())
    assert "seeded" in note
    db = tmp_path / "hashes.json"
    assert db.exists() and len(json.loads(db.read_text())) >= 1
    led = tmp_path / "changes.jsonl"
    # THE bug this guards: first run must NOT flood the ledger with one
    # 'created' event per existing file.
    assert not led.exists() or led.read_text().strip() == ""


def test_second_run_no_changes(tmp_path, monkeypatch):
    monkeypatch.setenv("ZARA_SENTINEL_HASHDB", str(tmp_path / "hashes.json"))
    monkeypatch.setenv("ZARA_SENTINEL_LEDGER", str(tmp_path / "changes.jsonl"))
    _patch_roots(monkeypatch, tmp_path)
    (tmp_path / "gateway" / "foo.py").write_text("X = 1\n")
    asyncio.run(jobs.tick_sentinel_reconcile())          # seed
    note = asyncio.run(jobs.tick_sentinel_reconcile())   # no changes
    assert note == ""
    led = tmp_path / "changes.jsonl"
    assert not led.exists() or led.read_text().strip() == ""


def test_change_detected_and_appended(tmp_path, monkeypatch):
    monkeypatch.setenv("ZARA_SENTINEL_HASHDB", str(tmp_path / "hashes.json"))
    monkeypatch.setenv("ZARA_SENTINEL_LEDGER", str(tmp_path / "changes.jsonl"))
    _patch_roots(monkeypatch, tmp_path, sub=("gateway",))
    (tmp_path / "gateway" / "foo.py").write_text("X = 1\n")
    asyncio.run(jobs.tick_sentinel_reconcile())          # seed
    (tmp_path / "gateway" / "foo.py").write_text("X = 2\n")   # modify
    note = asyncio.run(jobs.tick_sentinel_reconcile())
    assert "sentinel:" in note
    lines = [l for l in (tmp_path / "changes.jsonl").read_text().splitlines() if l.strip()]
    assert len(lines) == 1
    e = json.loads(lines[0])
    assert e["class"] == "code_edit"
    assert e["path"] == "gateway/foo.py"
    assert e["consumed"] is False


def test_kill_switch_short_circuits(tmp_path, monkeypatch):
    monkeypatch.setenv("ZARA_SENTINEL_HASHDB", str(tmp_path / "hashes.json"))
    monkeypatch.setenv("ZARA_SENTINEL_LEDGER", str(tmp_path / "changes.jsonl"))
    monkeypatch.setenv("ZARA_SENTINEL", "0")
    _patch_roots(monkeypatch, tmp_path)
    (tmp_path / "gateway" / "foo.py").write_text("X = 1\n")
    note = asyncio.run(jobs.tick_sentinel_reconcile())
    assert note == ""
    assert not (tmp_path / "hashes.json").exists()   # no work done
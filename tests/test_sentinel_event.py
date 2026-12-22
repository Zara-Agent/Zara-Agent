"""Tests for tools/sentinel_event.py — pure functions, ledger, CLI, reconcile.
Run on the Pi: cd ~/zara/files && python3 -m pytest tests/test_sentinel_event.py -v
"""
import json, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.sentinel_event import (classify, make_report, ast_check,
                                  append_ledger, _reconcile, _hash_file)

PY = os.path.join(sys.path[0], "tools", "sentinel_event.py")


# ── classify ─────────────────────────────────────────────────────────────
def test_classify_free_api():
    assert classify("tools/free_api.py", "modify") == "free_api_spec"

def test_classify_file_backed_skill():
    assert classify("tools/witr_skill.py", "create") == "new_skill"
    assert classify("tools/witr_skill.py", "modify") == "edited_skill"

def test_classify_code_and_config():
    assert classify("gateway/agent_loop.py", "modify") == "code_edit"
    assert classify("core/config.py", "modify") == "config_edit"
    assert classify("core/system_prompt.py", "modify") == "prompt_edit"

def test_classify_bootstrap():
    assert classify(".memory/bootstrap/owner.md", "modify") == "bootstrap_fact"

def test_classify_unknown_py_defaults_to_code_edit():
    assert classify("gateway/something.py", "modify") == "code_edit"


# ── make_report ──────────────────────────────────────────────────────────
def test_make_report_deterministic():
    r1 = make_report("new_skill", "tools/witr_skill.py")
    r2 = make_report("new_skill", "tools/witr_skill.py")
    assert r1 == r2 and "witr_skill" in r1

def test_make_report_upstream_release():
    r = make_report("upstream_release", "", repo="obra/superpowers", tag="v6.3.0")
    assert "obra/superpowers" in r and "v6.3.0" in r

def test_make_report_upstream_commit():
    r = make_report("upstream_commit", "", repo="obra/superpowers", new_ref="abcdef1234567890")
    assert "obra/superpowers" in r and "abcdef12" in r


# ── ast_check ────────────────────────────────────────────────────────────
def test_ast_check_valid(tmp_path):
    p = tmp_path / "ok.py"; p.write_text("x = 1\n")
    assert ast_check(str(p)) is True

def test_ast_check_broken(tmp_path):
    p = tmp_path / "bad.py"; p.write_text("def f(:\n")
    assert ast_check(str(p)) is False

def test_ast_check_missing_is_true(tmp_path):
    assert ast_check(str(tmp_path / "nope.py")) is True


# ── append_ledger ────────────────────────────────────────────────────────
def test_append_ledger_writes_jsonl_unconsumed(tmp_path):
    ledger = tmp_path / "changes.jsonl"
    append_ledger({"class": "new_skill", "path": "tools/x_skill.py",
                   "report": "new skill live: x"}, str(ledger))
    lines = ledger.read_text().splitlines()
    assert len(lines) == 1
    e = json.loads(lines[0])
    assert e["class"] == "new_skill" and e["consumed"] is False
    assert "id" in e and "ts" in e

def test_append_ledger_id_unique(tmp_path):
    ledger = tmp_path / "changes.jsonl"
    append_ledger({"class": "code_edit", "path": "a.py", "report": "r"}, str(ledger))
    append_ledger({"class": "code_edit", "path": "b.py", "report": "r"}, str(ledger))
    ids = [json.loads(l)["id"] for l in ledger.read_text().splitlines()]
    assert ids[0] != ids[1]


# ── CLI ──────────────────────────────────────────────────────────────────
def test_cli_self_test_exits_zero_and_no_real_ledger(tmp_path):
    env = dict(os.environ); env["ZARA_SENTINEL_LEDGER"] = str(tmp_path / "real.jsonl")
    r = subprocess.run([sys.executable, PY, "--self-test"], capture_output=True, text=True, env=env)
    assert r.returncode == 0
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert "page" in out and "report" in out
    assert not (tmp_path / "real.jsonl").exists()  # self-test used a temp file

def test_cli_path_event_appends_and_pages_for_new_skill(tmp_path):
    ledger = tmp_path / "changes.jsonl"
    env = dict(os.environ); env["ZARA_SENTINEL_LEDGER"] = str(ledger)
    r = subprocess.run([sys.executable, PY, "--path", "tools/foo_skill.py", "--kind", "create", "--no-page"],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["class"] == "new_skill" and out["page"] is True
    assert json.loads(ledger.read_text().splitlines()[0])["class"] == "new_skill"

def test_cli_upstream_release_event(tmp_path):
    ledger = tmp_path / "changes.jsonl"
    env = dict(os.environ); env["ZARA_SENTINEL_LEDGER"] = str(ledger)
    r = subprocess.run([sys.executable, PY, "--upstream", "obra/superpowers",
                        "--type", "release", "--tag", "v9.9.9", "--ref", "main", "--no-page"],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["class"] == "upstream_release" and out["page"] is True
    assert "v9.9.9" in json.loads(ledger.read_text().splitlines()[0])["report"]


# ── reconcile ────────────────────────────────────────────────────────────
def test_hash_file_missing_is_none(tmp_path):
    assert _hash_file(str(tmp_path / "nope.py")) is None

def test_reconcile_emits_for_new_then_none_then_change(tmp_path, monkeypatch):
    base = tmp_path / "tree"; (base / "tools").mkdir(parents=True)
    f = base / "tools" / "x_skill.py"; f.write_text("a = 1\n")
    db = tmp_path / "hashes.json"
    monkeypatch.setattr("tools.sentinel_event._WATCH_ROOTS", [str(base / "gateway"),
                                                              str(base / "tools"),
                                                              str(base / "core")])
    ev1 = _reconcile(str(db))
    assert any(e["path"].endswith("x_skill.py") for e in ev1)
    ev2 = _reconcile(str(db))
    assert ev2 == []
    f.write_text("a = 2\n")
    ev3 = _reconcile(str(db))
    assert len(ev3) == 1 and ev3[0]["path"].endswith("x_skill.py")

def test_reconcile_ignores_bak_and_pycache(tmp_path, monkeypatch):
    base = tmp_path / "tree"; (base / "tools").mkdir(parents=True)
    (base / "tools" / "x.py").write_text("a=1\n")
    (base / "tools" / "x.py.bak").write_text("a=2\n")
    (base / "tools" / "__pycache__").mkdir()
    (base / "tools" / "__pycache__" / "x.pyc").write_text("junk")
    db = tmp_path / "hashes.json"
    monkeypatch.setattr("tools.sentinel_event._WATCH_ROOTS", [str(base / "tools")])
    ev = _reconcile(str(db))
    paths = [e["path"] for e in ev]
    assert any(p.endswith("x.py") for p in paths)
    assert not any(".bak" in p for p in paths)
    assert not any("__pycache__" in p for p in paths)
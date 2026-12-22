"""Tests for gateway/sentinel_consume.py — ledger read, block build, mark consumed, adoption.
Run on the Pi: cd ~/zara/files && python3 -m pytest tests/test_sentinel_consume.py -v
"""
import json, os, sys, importlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gateway.sentinel_consume import consume_changes, _adopt, _read_unconsumed
from gateway.registry import SkillRegistry


def _w(path, entries):
    with open(path, "w") as f:
        for e in entries:
            e.setdefault("consumed", False)
            f.write(json.dumps(e) + "\n")


# ── block building + consume ─────────────────────────────────────────────
def test_empty_ledger_returns_empty(tmp_path):
    l = tmp_path / "c.jsonl"; l.write_text("")
    assert consume_changes(None, str(l)) == ""

def test_missing_ledger_returns_empty(tmp_path):
    assert consume_changes(None, str(tmp_path / "missing.jsonl")) == ""

def test_builds_block_and_marks_consumed(tmp_path):
    l = tmp_path / "c.jsonl"
    _w(str(l), [
        {"id": "a", "class": "new_skill", "path": "tools/x_skill.py", "report": "new skill live: x"},
        {"id": "b", "class": "code_edit", "path": "gateway/foo.py", "report": "edited: gateway/foo.py"},
    ])
    block = consume_changes(None, str(l))
    assert "new skill live: x" in block and "edited: gateway/foo.py" in block
    assert block.startswith("[Internal context")
    for line in l.read_text().splitlines():
        assert json.loads(line)["consumed"] is True

def test_block_capped_at_five_older_collapsed(tmp_path):
    l = tmp_path / "c.jsonl"
    _w(str(l), [{"id": f"i{n}", "class": "code_edit", "path": f"f{n}.py", "report": f"r{n}"} for n in range(8)])
    block = consume_changes(None, str(l))
    assert "and 3 earlier" in block

def test_consumed_entries_skipped(tmp_path):
    l = tmp_path / "c.jsonl"
    _w(str(l), [
        {"id": "a", "class": "code_edit", "path": "a.py", "report": "ra", "consumed": True},
        {"id": "b", "class": "new_skill", "path": "b.py", "report": "rb"},
    ])
    block = consume_changes(None, str(l))
    assert "- rb" in block and "- ra" not in block

def test_kill_switch_returns_empty(tmp_path, monkeypatch):
    l = tmp_path / "c.jsonl"
    _w(str(l), [{"id": "a", "class": "new_skill", "path": "x", "report": "r"}])
    monkeypatch.setenv("ZARA_SENTINEL", "0")
    assert consume_changes(None, str(l)) == ""
    # entry NOT consumed when kill-switch is on (retry later)
    assert json.loads(l.read_text().splitlines()[0])["consumed"] is False


# ── adoption ─────────────────────────────────────────────────────────────
def _dummy_fn(args, ctx=None):
    return "ok"

def test_adopt_free_api_spec_registers_new(tmp_path, monkeypatch):
    monkeypatch.setattr(importlib, "reload", lambda m: m)  # keep monkeypatched SPECS
    fake = {"name": "fake_weather_xyz", "description": "fake",
            "parameters": {"type": "object"}, "always_on": False, "tags": []}
    monkeypatch.setattr("tools.free_api.SPECS", [fake])
    monkeypatch.setattr("tools.free_api.build_skill",
                        lambda spec: (_dummy_fn, {"type": "object", "properties": {}}))
    reg = SkillRegistry()
    _adopt(reg, [{"id": "x", "class": "free_api_spec", "path": "tools/free_api.py"}])
    assert reg.has("fake_weather_xyz")

def test_adopt_code_edit_is_noop():
    reg = SkillRegistry()
    before = len(reg)
    _adopt(reg, [{"id": "x", "class": "code_edit", "path": "gateway/foo.py"}])
    assert len(reg) == before

def test_adopt_none_registry_is_noop():
    _adopt(None, [{"id": "x", "class": "free_api_spec", "path": "tools/free_api.py"}])  # must not raise

def test_consume_with_real_registry_adopts_and_blocks(tmp_path, monkeypatch):
    monkeypatch.setattr(importlib, "reload", lambda m: m)  # keep monkeypatched SPECS
    fake = {"name": "fake_e2e_abc", "description": "fake",
            "parameters": {"type": "object"}, "always_on": False, "tags": []}
    monkeypatch.setattr("tools.free_api.SPECS", [fake])
    monkeypatch.setattr("tools.free_api.build_skill",
                        lambda spec: (_dummy_fn, {"type": "object", "properties": {}}))
    reg = SkillRegistry()
    l = tmp_path / "c.jsonl"
    _w(str(l), [{"id": "a", "class": "free_api_spec", "path": "tools/free_api.py",
                 "report": "edited: tools/free_api.py — SPECs re-scanned, new ones live."}])
    block = consume_changes(reg, str(l))
    assert reg.has("fake_e2e_abc")
    assert "free_api.py" in block
    assert json.loads(l.read_text().splitlines()[0])["consumed"] is True
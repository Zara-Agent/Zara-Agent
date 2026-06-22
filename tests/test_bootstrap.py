"""tests/test_bootstrap.py — unit tests for BootstrapStore."""
from __future__ import annotations

import os
import sys
import tempfile

# project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memory_layer.bootstrap import (
    BootstrapStore,
    BOOTSTRAP_FILES,
    _remove_containing_block,
    _render_snapshot,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _tmp_store():
    d = tempfile.mkdtemp()
    return BootstrapStore(base_dir=d)


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------

def test_default_files_created():
    store = _tmp_store()
    for name in BOOTSTRAP_FILES:
        text = store.read_file(name)
        assert text.startswith("# "), f"{name} should start with a heading"
    print("PASS: default files created")


def test_read_unknown_file_raises():
    store = _tmp_store()
    try:
        store.read_file("nope.md")
        assert False, "should have raised ValueError"
    except ValueError as e:
        assert "unknown bootstrap file" in str(e)
    print("PASS: unknown file raises")


def test_add_operation():
    store = _tmp_store()
    ok = store.update_file("explicit.md", "add", "", "Owner loves matcha.")
    assert ok is True
    text = store.read_file("explicit.md")
    assert "Owner loves matcha." in text
    print("PASS: add operation")


def test_replace_operation():
    store = _tmp_store()
    store.update_file("explicit.md", "add", "", "old fact here")
    ok = store.update_file("explicit.md", "replace", "old fact here", "new fact here")
    assert ok is True
    text = store.read_file("explicit.md")
    assert "new fact here" in text
    assert "old fact here" not in text
    print("PASS: replace operation")


def test_replace_missing_old_text_returns_false():
    store = _tmp_store()
    ok = store.update_file("explicit.md", "replace", "missing", "new")
    assert ok is False
    print("PASS: replace missing old_text returns False")


def test_remove_operation():
    store = _tmp_store()
    store.update_file("explicit.md", "add", "", "paragraph one\n\nparagraph two")
    ok = store.update_file("explicit.md", "remove", "paragraph two", "")
    assert ok is True
    text = store.read_file("explicit.md")
    assert "paragraph two" not in text
    assert "paragraph one" in text
    print("PASS: remove operation")


def test_snapshot_budget_truncation():
    store = _tmp_store()
    # fill explicit.md with a lot of text
    store.update_file("explicit.md", "add", "", "x" * 3000)
    snapshot = store.build_snapshot(budget=500)
    assert len(snapshot) <= 530  # allow some margin for markers
    assert "truncated" in snapshot or len(snapshot) <= 500
    print("PASS: snapshot budget truncation")


def test_snapshot_cache_invalidation():
    store = _tmp_store()
    snap1 = store.build_snapshot(budget=4000)
    store.update_file("explicit.md", "add", "", "new thing")
    snap2 = store.build_snapshot(budget=4000)
    assert "new thing" in snap2
    assert snap1 != snap2
    print("PASS: snapshot cache invalidation")


def test_pii_guard_blocks_dirty_text():
    store = _tmp_store()
    # Policy change: generic first-name detection was REMOVED (it
    # false-positived on ordinary words). PII = email/phone (+ names listed
    # explicitly). An email must still be blocked; a bare generic name is not.
    ok = store.update_file("explicit.md", "add", "", "reach me at john@example.com")
    assert ok is False
    text = store.read_file("explicit.md")
    assert "john@example.com" not in text
    # a generic name with no high-confidence PII is allowed through now
    ok2 = store.update_file("explicit.md", "add", "", "John is a friend.")
    assert ok2 is True
    print("PASS: PII guard blocks email, allows generic name")


def test_inject_into_prompt():
    store = _tmp_store()
    result = store.inject_into_prompt("system prompt here", budget=4000)
    assert "system prompt here" in result
    assert "Bootstrap context" in result
    assert "identity.md" in result
    print("PASS: inject_into_prompt")


# ---------------------------------------------------------------------------
# internal helpers
# ---------------------------------------------------------------------------

def test_remove_containing_block():
    text = "a\n\nb\n\nc"
    assert _remove_containing_block(text, "b") == "a\n\nc\n"
    assert _remove_containing_block(text, "z") is None
    print("PASS: _remove_containing_block")


def test_render_snapshot():
    data = [("a.md", 1.0, "hello"), ("b.md", 2.0, "world")]
    snap = _render_snapshot(data)
    assert "<!-- a.md -->" in snap
    assert "<!-- b.md -->" in snap
    assert "hello" in snap
    assert "world" in snap
    print("PASS: _render_snapshot")


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------

def _run_all():
    failures = []
    for name, fn in globals().items():
        if name.startswith("test_"):
            try:
                fn()
            except Exception as e:
                failures.append((name, e))
                print(f"FAIL: {name} — {e}")
    print(f"\n{len([n for n in globals() if n.startswith('test_')]) - len(failures)} passed, {len(failures)} failed")
    return failures


if __name__ == "__main__":
    _run_all()

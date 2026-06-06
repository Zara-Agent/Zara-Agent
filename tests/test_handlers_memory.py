"""
tests/test_handlers_memory.py — tests for handlers_memory.py.

Run:  python tests/test_handlers_memory.py

Covers:
  - _render_status with no store returns "not enabled"
  - _render_status lists recent turns
  - _render_status surfaces pending PII
  - _render_status shows meta
  - _render_recall with no store returns "not enabled"
  - _render_recall with no query returns usage
  - _render_recall returns the recall block
  - _render_recall returns "(no matches)" for non-matching query
  - _fmt_rel handles never, seconds, minutes, hours, days
  - _set_meta_getter wires the meta hook

The handlers themselves are thin Telethon glue; we test the
renderers directly.
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory_layer.handlers_memory import (
    _fmt_rel, _render_recall, _render_status, _set_meta_getter,
)
from memory_layer.store import Store


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _seeded_store() -> Store:
    s = Store(base_dir=Path(tempfile.mkdtemp(prefix="handlers_test_")))
    s.append_turn("2026-06-04", "2026-06-04T14:23:05", "user",
                  "let's talk about the migration")
    s.append_turn("2026-06-04", "2026-06-04T14:25:00", "assistant",
                  "ok sounds good")
    return s


# ---------------------------------------------------------------------------
# _render_status
# ---------------------------------------------------------------------------

def test_memory_status_no_store():
    out = _render_status(None, {}, chat_id=1)
    assert "not enabled" in out


def test_memory_status_lists_recent_turns():
    s = _seeded_store()
    out = _render_status(s, {}, chat_id=1)
    assert "[memory]" in out
    assert "day files: 1" in out
    assert "recent turns" in out
    # the user turn preview is in there
    assert "migration" in out


def test_memory_status_surfaces_pending_pii():
    s = _seeded_store()
    from memory_layer.write_gate import WriteGate
    g = WriteGate(s, session_id=1)
    g.offer("ping me at owner@example.com about the deploy", "ok")
    out = _render_status(s, {1: g}, chat_id=1)
    assert "pending PII write" in out
    assert "PII" in out


def test_memory_status_shows_meta():
    s = _seeded_store()
    # set a fake meta getter
    now = time.time()
    meta = {
        "last_user_activity": str(now - 30),
        "last_maint_ts": str(now - 30 * 3600),
        "last_nudge_ts": str(0),  # never
    }
    _set_meta_getter(meta.get)
    out = _render_status(s, {}, chat_id=1)
    assert "last_user_activity" in out
    assert "30s ago" in out
    assert "30.0h ago" in out
    assert "(never)" in out
    # reset
    _set_meta_getter(None)


# ---------------------------------------------------------------------------
# _render_recall
# ---------------------------------------------------------------------------

def test_memory_recall_no_store():
    out = _render_recall(None, "anything")
    assert "not enabled" in out


def test_memory_recall_empty_query():
    s = _seeded_store()
    out = _render_recall(s, "")
    assert "usage" in out


def test_memory_recall_handler_echoes_top_hit():
    s = _seeded_store()
    out = _render_recall(s, "migration")
    # the prompt block
    assert "## Relevant past conversations" in out
    assert "migration" in out.lower()


def test_memory_recall_handles_empty_query_zero_results():
    s = _seeded_store()
    out = _render_recall(s, "zulu xray alpha")
    assert "(no matches)" in out


# ---------------------------------------------------------------------------
# _fmt_rel
# ---------------------------------------------------------------------------

def test_fmt_rel_never():
    assert _fmt_rel(0) == "(never)"


def test_fmt_rel_seconds():
    assert "s ago" in _fmt_rel(time.time() - 5)


def test_fmt_rel_minutes():
    assert "m ago" in _fmt_rel(time.time() - 120)


def test_fmt_rel_hours():
    assert "h ago" in _fmt_rel(time.time() - 7200)


def test_fmt_rel_days():
    assert "d ago" in _fmt_rel(time.time() - 86400 * 3)


# ---------------------------------------------------------------------------
# _set_meta_getter
# ---------------------------------------------------------------------------

def test_set_meta_getter_wires_hook():
    _set_meta_getter(lambda k: "12345" if k == "foo" else "")
    # import the module to check the global
    import memory_layer.handlers_memory as handlers_memory
    assert handlers_memory._meta_getter is not None
    # reset
    _set_meta_getter(None)
    assert handlers_memory._meta_getter is None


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

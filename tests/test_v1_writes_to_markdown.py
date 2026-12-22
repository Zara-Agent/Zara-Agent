"""
tests/test_v1_writes_to_markdown.py — Phase 13 v1 path writes to
the markdown memory store.

Run:  python tests/test_v1_writes_to_markdown.py

Covers:
  - test_v1_writes_user_turn             — enqueue + bg → entry in store
  - test_v1_writes_assistant_turn        — same, assistant role
  - test_v1_pii_blocks_write             — dirty turn dropped silently
  - test_v1_no_store_is_noop             — no store, no exception
  - test_v1_helper_returns_fast          — returns while the write is still blocked
  - test_v1_dedupes_on_same_ts_iso       — idempotent on (day,ts,role)
  - test_v1_handles_mixed_roles          — user+assistant in same second
"""

from __future__ import annotations

import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory_layer.store import Store

# We import AndroidAgent lazily inside each test so that an import
# error in agent.py doesn't kill the whole module — and so the test
# can skip the heavy agent module when only the store is needed.


def _build_agent_with_store() -> tuple:
    """Build an AndroidAgent with a real Store.  Returns (agent, store)."""
    from core.android_agent import AndroidAgent
    s = Store(base_dir=Path(tempfile.mkdtemp(prefix="v1w_")))
    a = AndroidAgent(memory_store=s)
    return a, s


def _wait_for_threads(agent, timeout: float = 2.0) -> None:
    """Block until all daemon threads spawned by ``_enqueue_memory_write``
    complete.  We don't keep refs to the threads (they're fire-and-
    forget), so we sleep briefly and re-check the store state."""
    time.sleep(0.05)
    # Give them up to 2s in pathological cases
    deadline = time.time() + timeout
    main = threading.current_thread()
    while time.time() < deadline:
        alive = [t for t in threading.enumerate()
                 if t is not main and t.daemon
                 and t.name.startswith("Thread-")]
        if not alive:
            return
        time.sleep(0.05)


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------

def test_v1_writes_user_turn():
    a, s = _build_agent_with_store()
    a._enqueue_memory_write(1, "user", "hello world", ts_iso="2026-06-04T10:00:00")
    _wait_for_threads(a)
    entries = list(s.iter_entries())
    assert len(entries) == 1
    e = entries[0]
    assert e.role == "user"
    assert e.day == "2026-06-04"
    assert "hello world" in s.read_day("2026-06-04")


def test_v1_writes_assistant_turn():
    a, s = _build_agent_with_store()
    a._enqueue_memory_write(1, "assistant", "echoed reply",
                           ts_iso="2026-06-04T10:00:05")
    _wait_for_threads(a)
    entries = list(s.iter_entries())
    assert len(entries) == 1
    assert entries[0].role == "assistant"


def test_v1_pii_blocks_write():
    a, s = _build_agent_with_store()
    # PII: real email → blocked
    a._enqueue_memory_write(
        1, "user",
        "ping me at owner@example.com about the deploy",
        ts_iso="2026-06-04T10:00:00",
    )
    _wait_for_threads(a)
    entries = list(s.iter_entries())
    # turn is dropped, no entry
    assert len(entries) == 0
    # the day file is also absent (or empty)
    day_file = s.base_dir / "2026-06-04.md"
    assert not day_file.exists() or day_file.read_text() == ""


def test_v1_no_store_is_noop():
    from core.android_agent import AndroidAgent
    a = AndroidAgent()  # default memory_store=None
    # must not raise
    a._enqueue_memory_write(1, "user", "hello", ts_iso="2026-06-04T10:00:00")
    a._enqueue_memory_write(1, "user",
                            "ping me at owner@example.com",
                            ts_iso="2026-06-04T10:00:00")
    # wait a tick to let any (non-existent) thread finish
    time.sleep(0.05)


def test_v1_helper_returns_fast():
    """The caller must not wait for the write. Judged by ordering, not by a
    wall-clock limit that a loaded machine can miss."""
    a, _ = _build_agent_with_store()
    release, done = threading.Event(), threading.Event()

    def slow_write(*_args):
        release.wait(5)
        done.set()

    a._write_turn_bg = slow_write
    a._enqueue_memory_write(1, "user", "quick check",
                            ts_iso="2026-06-04T10:00:00")
    returned_first = not done.is_set()
    release.set()
    assert returned_first, "helper waited for the write"
    assert done.wait(5), "the write never ran"


def test_v1_dedupes_on_same_ts_iso():
    a, s = _build_agent_with_store()
    ts = "2026-06-04T10:00:00"
    a._enqueue_memory_write(1, "user", "first", ts_iso=ts)
    a._enqueue_memory_write(1, "user", "second", ts_iso=ts)
    _wait_for_threads(a)
    entries = list(s.iter_entries())
    # same (day, ts_iso, role) → store dedupes → exactly 1 entry
    assert len(entries) == 1


def test_v1_handles_mixed_roles():
    a, s = _build_agent_with_store()
    # user + assistant in the same second — different roles, both kept
    a._enqueue_memory_write(1, "user",      "ask",        ts_iso="2026-06-04T10:00:00")
    a._enqueue_memory_write(1, "assistant", "answer",     ts_iso="2026-06-04T10:00:00")
    _wait_for_threads(a)
    entries = list(s.iter_entries())
    roles = {e.role for e in entries}
    assert roles == {"user", "assistant"}


def test_v1_handles_v1_current_ts_format():
    """The v1 code passes `current_ts` like "2026-06-04 14:23:05"
    (space, not T).  The helper should normalize."""
    a, s = _build_agent_with_store()
    a._enqueue_memory_write(1, "user", "with space",
                           ts_iso="2026-06-04 14:23:05")
    _wait_for_threads(a)
    entries = list(s.iter_entries())
    assert len(entries) == 1
    assert entries[0].ts_iso == "2026-06-04T14:23:05"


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

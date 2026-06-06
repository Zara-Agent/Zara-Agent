"""
tests/test_memory_idle.py — tests for cron/memory_jobs.py.

Run:  python tests/test_memory_idle.py

Covers:
  - should_fire when both stale
  - should_fire False when activity is recent
  - should_fire False when maint is recent
  - send_telegram called on archive failure (no debounce)
  - send_telegram debounced under 48h
  - send_telegram resends after 48h
  - quiet hours skip the nudge
  - archive called with prune_after_push=True
  - bootstrap is idempotent
  - memory_idle_job has the right schedule and tags
  - tick_memory_idle returns "skipped (not bootstrapped)" before bootstrap
  - tick_memory_idle returns "skip (user not idle)" when activity is recent

The tests use a fake ``ConversationMemory`` and a fake
``Store``-like object; we don't touch the filesystem. We monkeypatch
``archive_to_github`` so we can simulate success/failure without
hitting git.
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cron.memory_jobs import (
    IDLE_AFTER_HOURS, MAINT_EVERY_HOURS, NUDGE_DEBOUNCE_HOURS,
    QUIET_END, QUIET_START, _is_quiet, _should_fire,
    bootstrap, memory_idle_job, tick_memory_idle,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _reset_module_state():
    """Reset module-level singletons between tests."""
    import cron.memory_jobs as mj
    mj._memory = None
    mj._memory_store = None
    mj._telethon_client = None
    mj._bootstrap_done = False


def _fake_memory(*, last_user_activity: float = 0.0,
                 last_maint_ts: float = 0.0,
                 last_nudge_ts: float = 0.0) -> MagicMock:
    """A fake ConversationMemory with the 3 meta keys."""
    m = MagicMock()
    m.get_last_user_activity.return_value = last_user_activity
    meta = {
        "last_maint_ts": str(last_maint_ts) if last_maint_ts else "",
        "last_nudge_ts": str(last_nudge_ts) if last_nudge_ts else "",
    }
    def _meta_get(chat_id, key):
        return meta.get(key, "")
    def _meta_set(chat_id, key, val):
        meta[key] = val
    m._meta_get.side_effect = _meta_get
    m._meta_set.side_effect = _meta_set
    return m


def _fake_store() -> MagicMock:
    s = MagicMock()
    s.iter_entries.return_value = iter([])
    return s


# ---------------------------------------------------------------------------
# should_fire
# ---------------------------------------------------------------------------

def test_should_fire_when_both_stale():
    now = time.time()
    fire, reason = _should_fire(
        last_user_activity=now - 30 * 3600,  # 30h ago
        last_maint_ts=now - 30 * 3600,        # 30h ago
        last_nudge_ts=0,
        now=now,
    )
    assert fire
    assert "idle+stale" in reason


def test_should_fire_false_when_activity_recent():
    now = time.time()
    fire, reason = _should_fire(
        last_user_activity=now - 3600,        # 1h ago
        last_maint_ts=now - 30 * 3600,
        last_nudge_ts=0,
        now=now,
    )
    assert not fire
    assert "not idle" in reason


def test_should_fire_false_when_maint_recent():
    now = time.time()
    fire, reason = _should_fire(
        last_user_activity=now - 30 * 3600,
        last_maint_ts=now - 3600,             # 1h ago
        last_nudge_ts=0,
        now=now,
    )
    assert not fire
    assert "maint recent" in reason


# ---------------------------------------------------------------------------
# quiet hours
# ---------------------------------------------------------------------------

def test_is_quiet_in_window():
    # QUIET_START=23, QUIET_END=8, crosses midnight
    assert _is_quiet(23)
    assert _is_quiet(2)
    assert _is_quiet(7)
    # 8 is the END hour (exclusive? inclusive? the function says
    # < end so 8 is NOT quiet)
    assert not _is_quiet(8)
    assert not _is_quiet(15)


# ---------------------------------------------------------------------------
# bootstrap
# ---------------------------------------------------------------------------

def test_bootstrap_is_idempotent():
    _reset_module_state()
    m1 = _fake_memory()
    s1 = _fake_store()
    bootstrap(m1, s1)
    import cron.memory_jobs as mj
    assert mj._memory is m1
    assert mj._memory_store is s1
    # call again with different instances; should be a no-op
    m2 = _fake_memory()
    s2 = _fake_store()
    bootstrap(m2, s2)
    assert mj._memory is m1  # still the first one
    assert mj._memory_store is s1


# ---------------------------------------------------------------------------
# memory_idle_job
# ---------------------------------------------------------------------------

def test_memory_idle_job_metadata():
    job = memory_idle_job()
    assert job.name == "memory_idle"
    assert "memory" in job.tags
    assert "idle" in job.tags
    assert "background" in job.tags
    assert job.quiet is not None
    assert job.quiet.start_hour == QUIET_START
    assert job.quiet.end_hour == QUIET_END


# ---------------------------------------------------------------------------
# tick_memory_idle: not bootstrapped
# ---------------------------------------------------------------------------

def test_tick_skips_when_not_bootstrapped():
    _reset_module_state()
    out = asyncio_run(tick_memory_idle())
    assert "not bootstrapped" in out


def asyncio_run(coro):
    import asyncio
    return asyncio.get_event_loop().run_until_complete(coro)


# ---------------------------------------------------------------------------
# tick_memory_idle: skip paths
# ---------------------------------------------------------------------------

def test_tick_skips_when_activity_recent():
    _reset_module_state()
    m = _fake_memory(last_user_activity=time.time() - 3600)  # 1h
    s = _fake_store()
    bootstrap(m, s)
    out = asyncio_run(tick_memory_idle())
    assert out.startswith("skip")
    assert "not idle" in out


# ---------------------------------------------------------------------------
# tick_memory_idle: archive called
# ---------------------------------------------------------------------------

def test_tick_calls_archive_with_prune():
    _reset_module_state()
    now = time.time()
    m = _fake_memory(
        last_user_activity=now - 30 * 3600,  # 30h ago
        last_maint_ts=now - 30 * 3600,
        last_nudge_ts=0,
    )
    s = _fake_store()
    bootstrap(m, s)
    with patch("cron.memory_jobs.archive_to_github") as mock_arc:
        from memory_layer.archive import ArchiveResult
        mock_arc.return_value = ArchiveResult(
            committed=True, pushed=True, pruned=True,
            commit_sha="abc123", duration_ms=42,
        )
        out = asyncio_run(tick_memory_idle())
    assert out.startswith("ok")
    # archive was called with the store + prune
    assert mock_arc.called
    kwargs = mock_arc.call_args.kwargs
    assert kwargs.get("prune_after_push") is True
    assert kwargs.get("_memory_store") is None  # should be the store itself
    # the store was passed positionally
    args = mock_arc.call_args.args
    assert args[0] is s
    # and last_maint_ts was bumped
    assert float(m._meta_get(0, "last_maint_ts")) > 0


# ---------------------------------------------------------------------------
# tick_memory_idle: archive fails → nudge (debounced)
# ---------------------------------------------------------------------------

def test_tick_nudge_debounced_under_48h():
    _reset_module_state()
    now = time.time()
    m = _fake_memory(
        last_user_activity=now - 30 * 3600,
        last_maint_ts=now - 30 * 3600,
        last_nudge_ts=now - 24 * 3600,  # only 24h ago
    )
    s = _fake_store()
    # set the hour to a non-quiet time
    import cron.memory_jobs as mj
    real_is_quiet = mj._is_quiet
    mj._is_quiet = lambda h: False
    try:
        bootstrap(m, s)
        class FakeClient:
            def __init__(self):
                self.sent = []
            async def send_message(self, chat_id, text):
                self.sent.append((chat_id, text))
                return True
        fc = FakeClient()
        mj._telethon_client = fc
        with patch("cron.memory_jobs.archive_to_github") as mock_arc:
            from memory_layer.archive import ArchiveResult
            mock_arc.return_value = ArchiveResult(error="boom")
            out = asyncio_run(tick_memory_idle())
        # nudge was debounced → no send
        assert "archive-error" in out
        assert fc.sent == []
    finally:
        mj._is_quiet = real_is_quiet


def test_tick_nudge_skipped_during_quiet_hours():
    _reset_module_state()
    now = time.time()
    m = _fake_memory(
        last_user_activity=now - 30 * 3600,
        last_maint_ts=now - 30 * 3600,
        last_nudge_ts=0,
    )
    s = _fake_store()
    import cron.memory_jobs as mj
    real_is_quiet = mj._is_quiet
    mj._is_quiet = lambda h: True  # always quiet
    try:
        bootstrap(m, s)
        class FakeClient:
            def __init__(self):
                self.sent = []
            async def send_message(self, chat_id, text):
                self.sent.append((chat_id, text))
                return True
        fc = FakeClient()
        mj._telethon_client = fc
        with patch("cron.memory_jobs.archive_to_github") as mock_arc:
            from memory_layer.archive import ArchiveResult
            mock_arc.return_value = ArchiveResult(error="boom")
            out = asyncio_run(tick_memory_idle())
        # quiet hours → no send
        assert "archive-error" in out
        assert fc.sent == []
    finally:
        mj._is_quiet = real_is_quiet


def test_tick_nudge_resends_after_48h():
    _reset_module_state()
    now = time.time()
    m = _fake_memory(
        last_user_activity=now - 30 * 3600,
        last_maint_ts=now - 30 * 3600,
        last_nudge_ts=now - 50 * 3600,  # 50h ago, > 48h
    )
    s = _fake_store()
    import cron.memory_jobs as mj
    real_is_quiet = mj._is_quiet
    mj._is_quiet = lambda h: False
    try:
        bootstrap(m, s)
        class FakeClient:
            def __init__(self):
                self.sent = []
            async def send_message(self, chat_id, text):
                self.sent.append((chat_id, text))
                return True
        fc = FakeClient()
        mj._telethon_client = fc
        with patch("cron.memory_jobs.archive_to_github") as mock_arc:
            from memory_layer.archive import ArchiveResult
            mock_arc.return_value = ArchiveResult(error="boom")
            out = asyncio_run(tick_memory_idle())
        # nudge was sent
        assert "archive-error" in out
        assert len(fc.sent) == 1
        chat_id, text = fc.sent[0]
        assert "memory idle" in text
        # last_nudge_ts was bumped
        assert float(m._meta_get(0, "last_nudge_ts")) > 0
    finally:
        mj._is_quiet = real_is_quiet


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

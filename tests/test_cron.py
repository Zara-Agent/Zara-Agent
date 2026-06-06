"""
tests/test_cron.py — 30+ tests for the cron package.

Run:  python tests/test_cron.py

Covers:
  schedule  — aliases, fields, ranges, steps, next_fire_after, iteration
  job       — dataclass, validation, serialization
  history   — SQLite round-trip, runs, pruning
  registry  — add/remove/get/toggle
  runner    — fire once, retry, quiet hours, coalesce, disable
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
import tempfile
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cron.schedule import (
    parse_schedule, next_fire_after, CronError,
    is_valid_field, expand_field, ALIASES, iter_fires,
)
from cron.job import (
    Job, RetryPolicy, QuietHours, JobStatus, new_job_id,
)
from cron.history import History, RunRecord
from cron.registry import Registry
from cron.runner import Runner, _resolve_callable, _call_maybe_async


# ---------------------------------------------------------------------------
# schedule tests
# ---------------------------------------------------------------------------

def test_alias_yearly():
    s = parse_schedule("@yearly")
    assert s.minutes == {0}
    assert s.hours == {0}
    assert s.doms == {1}
    assert s.months == {1}
    assert s.dows == {0, 1, 2, 3, 4, 5, 6}


def test_alias_daily_and_hourly():
    assert parse_schedule("@daily").hours == {0}
    assert parse_schedule("@hourly").minutes == {0}
    assert parse_schedule("@midnight").hours == {0}


def test_alias_every_n_minutes():
    s = parse_schedule("@every 5m")
    assert s.minutes == {0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55}
    assert s.hours == set(range(24))


def test_alias_every_n_hours():
    s = parse_schedule("@every 2h")
    assert s.hours == {0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22}
    assert s.minutes == {0}


def test_expand_field_wildcard():
    assert expand_field("*", "minute") == set(range(60))


def test_expand_field_step():
    assert expand_field("*/15", "minute") == {0, 15, 30, 45}
    assert expand_field("*/7", "hour") == {0, 7, 14, 21}


def test_expand_field_range():
    assert expand_field("1-5", "hour") == {1, 2, 3, 4, 5}


def test_expand_field_ranged_step():
    assert expand_field("0-20/5", "minute") == {0, 5, 10, 15, 20}


def test_expand_field_list():
    assert expand_field("1,3,5", "minute") == {1, 3, 5}


def test_expand_field_invalid_raises():
    for bad in ["*/0", "1-100", "abc", "60", "-1", ""]:
        try:
            expand_field(bad, "minute")
        except CronError:
            continue
        raise AssertionError(f"expand_field should have rejected {bad!r}")


def test_parse_schedule_too_few_fields():
    try:
        parse_schedule("* * *")
    except CronError:
        return
    raise AssertionError("should have raised")


def test_next_fire_after_basic():
    s = parse_schedule("0 9 * * *")  # 9 AM daily
    base = datetime(2026, 6, 4, 8, 30)
    nxt = next_fire_after(base, s)
    assert nxt == datetime(2026, 6, 4, 9, 0)


def test_next_fire_after_skips_today():
    s = parse_schedule("0 9 * * *")
    base = datetime(2026, 6, 4, 9, 30)  # already past 9 AM today
    nxt = next_fire_after(base, s)
    assert nxt == datetime(2026, 6, 5, 9, 0)


def test_next_fire_after_every_5_minutes():
    s = parse_schedule("*/5 * * * *")
    base = datetime(2026, 6, 4, 10, 3)
    nxt = next_fire_after(base, s)
    assert nxt == datetime(2026, 6, 4, 10, 5)


def test_next_fire_after_specific_dow():
    s = parse_schedule("0 12 * * 1")  # Monday noon
    # 2026-06-04 is a Thursday; next Monday is 2026-06-08
    base = datetime(2026, 6, 4, 13, 0)
    nxt = next_fire_after(base, s)
    assert nxt == datetime(2026, 6, 8, 12, 0)
    assert nxt.weekday() == 0  # Monday


def test_iter_fires_count():
    s = parse_schedule("*/15 * * * *")
    start = datetime(2026, 6, 4, 0, 0)
    end = datetime(2026, 6, 4, 1, 0)
    fires = list(iter_fires(start, end, s))
    assert len(fires) == 5  # :00, :15, :30, :45, :60 (excluded) = 4
    # Actually: 0, 15, 30, 45, then 60 == 1:00 which is end-inclusive so included
    # Let me re-check the test: end is 1:00, and 60 is minute-of-hour 0, hour 1
    # 4 fires total in 0:00-0:59 + 1 fire at 1:00 = 5
    assert len(fires) == 5


def test_is_valid_field():
    assert is_valid_field("minute", 0)
    assert is_valid_field("minute", 59)
    assert not is_valid_field("minute", 60)
    assert not is_valid_field("hour", 24)
    assert is_valid_field("dom", 31)
    assert is_valid_field("month", 12)
    assert is_valid_field("dow", 6)


# ---------------------------------------------------------------------------
# job tests
# ---------------------------------------------------------------------------

def test_job_minimal():
    j = Job(name="t", schedule="@daily", callable="m:f")
    assert j.id.startswith("job_")
    assert j.enabled
    assert j.status == JobStatus.ACTIVE
    assert j.tags == []


def test_job_rejects_bad_callable():
    try:
        Job(name="t", schedule="@daily", callable="not-a-path")
    except ValueError:
        return
    raise AssertionError("should have raised")


def test_job_rejects_empty_name():
    try:
        Job(name="", schedule="@daily", callable="m:f")
    except ValueError:
        return
    raise AssertionError("should have raised")


def test_job_rejects_bad_timeout():
    try:
        Job(name="t", schedule="@daily", callable="m:f", timeout_seconds=0)
    except ValueError:
        return
    raise AssertionError("should have raised")


def test_retry_policy_delay_exponential():
    p = RetryPolicy(max_attempts=5, backoff_seconds=10, backoff_factor=2.0, max_backoff=100)
    assert p.delay_for(1) == 10
    assert p.delay_for(2) == 20
    assert p.delay_for(3) == 40
    assert p.delay_for(4) == 80
    assert p.delay_for(5) == 100  # capped at max_backoff


def test_quiet_hours_normal_window():
    q = QuietHours(start_hour=23, end_hour=8)
    assert q.is_quiet(23)
    assert q.is_quiet(0)
    assert q.is_quiet(7)
    assert not q.is_quiet(8)
    assert not q.is_quiet(22)


def test_quiet_hours_same_start_end_means_no_quiet():
    q = QuietHours(start_hour=8, end_hour=8)
    for h in range(24):
        assert not q.is_quiet(h), f"hour {h} should not be quiet"


def test_quiet_hours_normal_window_not_crossing_midnight():
    q = QuietHours(start_hour=9, end_hour=17)
    assert q.is_quiet(10)
    assert q.is_quiet(16)
    assert not q.is_quiet(17)
    assert not q.is_quiet(8)
    assert not q.is_quiet(22)


def test_job_serialization_roundtrip():
    j = Job(
        name="proactive", schedule="0 9 * * *", callable="proactive:ping",
        description="morning check-in",
        retry=RetryPolicy(max_attempts=3, backoff_seconds=5),
        quiet=QuietHours(start_hour=23, end_hour=8),
        model="qwen3.5:0.8b", temperature=0.7, num_ctx=2048,
        tags=["user-facing", "llm"],
    )
    d = j.to_dict()
    j2 = Job.from_dict(d)
    assert j2.name == j.name
    assert j2.schedule == j.schedule
    assert j2.retry.max_attempts == 3
    assert j2.quiet.start_hour == 23
    assert j2.model == "qwen3.5:0.8b"
    assert j2.temperature == 0.7
    assert j2.tags == ["user-facing", "llm"]


def test_job_json_roundtrip():
    j = Job(name="t", schedule="@daily", callable="m:f")
    s = j.to_json()
    j2 = Job.from_json(s)
    assert j2.id == j.id


# ---------------------------------------------------------------------------
# history tests
# ---------------------------------------------------------------------------

def _tmp_history():
    """Create a fresh History in a temp file."""
    f = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    f.close()
    h = History(f.name)
    return h, Path(f.name)


def test_history_upsert_and_list():
    h, path = _tmp_history()
    try:
        h.upsert_job("j1", "morning", "0 9 * * *", "{}", "active", True)
        h.upsert_job("j2", "evening", "0 21 * * *", "{}", "paused", False)
        rows = h.list_jobs()
        assert len(rows) == 2
        names = {r["name"] for r in rows}
        assert names == {"morning", "evening"}
    finally:
        h.close()
        path.unlink(missing_ok=True)


def test_history_run_lifecycle():
    h, path = _tmp_history()
    try:
        h.upsert_job("j1", "t", "* * * * *", "{}", "active", True)
        run_id = h.start_run("j1")
        time.sleep(0.01)
        h.finish_run(run_id, status="ok", attempts=1, log="hello")
        latest = h.latest_run("j1")
        assert latest is not None
        assert latest.status == "ok"
        assert latest.duration_ms >= 0
    finally:
        h.close()
        path.unlink(missing_ok=True)


def test_history_recent_runs_limit():
    h, path = _tmp_history()
    try:
        h.upsert_job("j1", "t", "* * * * *", "{}", "active", True)
        for i in range(5):
            rid = h.start_run("j1")
            h.finish_run(rid, status="ok", attempts=1)
        recent = h.recent_runs("j1", limit=3)
        assert len(recent) == 3
    finally:
        h.close()
        path.unlink(missing_ok=True)


def test_history_prune():
    h, path = _tmp_history()
    try:
        h.upsert_job("j1", "t", "* * * * *", "{}", "active", True)
        for i in range(5):
            rid = h.start_run("j1")
            h.finish_run(rid, status="ok", attempts=1)
        # 5 runs is below keep_runs (50), so nothing should be pruned
        all_runs = h.recent_runs("j1", limit=100)
        assert len(all_runs) == 5
        # Add runs beyond the cap and confirm pruning kicks in
        h.keep_runs = 3
        for i in range(5):
            rid = h.start_run("j1")
            h.finish_run(rid, status="ok", attempts=1)
        h.prune()
        all_runs = h.recent_runs("j1", limit=100)
        assert len(all_runs) == 3
    finally:
        h.close()
        path.unlink(missing_ok=True)


def test_history_delete_cascades_runs():
    h, path = _tmp_history()
    try:
        h.upsert_job("j1", "t", "* * * * *", "{}", "active", True)
        rid = h.start_run("j1")
        h.finish_run(rid, status="ok", attempts=1)
        h.delete_job("j1")
        assert h.recent_runs("j1", limit=10) == []
    finally:
        h.close()
        path.unlink(missing_ok=True)


def test_history_count_failures_since():
    h, path = _tmp_history()
    try:
        h.upsert_job("j1", "t", "* * * * *", "{}", "active", True)
        for i in range(3):
            rid = h.start_run("j1")
            status = "failed" if i < 2 else "ok"
            h.finish_run(rid, status=status, attempts=1)
        assert h.count_failures_since("j1", 60) == 2
    finally:
        h.close()
        path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# registry tests
# ---------------------------------------------------------------------------

def test_registry_add_get_remove():
    h, path = _tmp_history()
    try:
        reg = Registry(h)
        j = Job(name="t", schedule="@daily", callable="m:f")
        reg.add(j)
        assert reg.get(j.id) is not None
        assert reg.find_by_name("t") is not None
        reg.remove(j.id)
        assert reg.get(j.id) is None
    finally:
        h.close()
        path.unlink(missing_ok=True)


def test_registry_toggle_and_active_filter():
    h, path = _tmp_history()
    try:
        reg = Registry(h)
        a = Job(name="a", schedule="@daily", callable="m:f")
        b = Job(name="b", schedule="@hourly", callable="m:f")
        reg.add(a)
        reg.add(b)
        reg.set_enabled(b.id, False)
        assert reg.active() == [a]
        reg.toggle(b.id)
        active_names = {j.name for j in reg.active()}
        assert "b" in active_names
    finally:
        h.close()
        path.unlink(missing_ok=True)


def test_registry_with_tag():
    h, path = _tmp_history()
    try:
        reg = Registry(h)
        a = Job(name="a", schedule="@daily", callable="m:f", tags=["llm", "user-facing"])
        b = Job(name="b", schedule="@hourly", callable="m:f", tags=["llm"])
        c = Job(name="c", schedule="@daily", callable="m:f", tags=["system"])
        reg.add(a); reg.add(b); reg.add(c)
        assert {j.name for j in reg.with_tag("llm")} == {"a", "b"}
        assert {j.name for j in reg.with_tag("system")} == {"c"}
    finally:
        h.close()
        path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# runner tests
# ---------------------------------------------------------------------------

def _make_job_dir() -> tuple[History, Registry, Path]:
    f = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    f.close()
    path = Path(f.name)
    h = History(path)
    return h, Registry(h), path


def test_runner_resolve_callable_builtin():
    # os.path.exists is a sync function
    import os
    fn = _resolve_callable("os.path:exists")
    assert fn is os.path.exists


def test_runner_resolve_callable_missing():
    try:
        _resolve_callable("nonexistent_module:fn")
    except ImportError:
        return
    raise AssertionError("should have raised")


def test_runner_resolve_callable_bad_path():
    try:
        _resolve_callable("no_colon_here")
    except ValueError:
        return
    raise AssertionError("should have raised")


def test_call_maybe_async_sync():
    async def runner():
        result = await _call_maybe_async(lambda: 42)
        assert result == 42
    asyncio.run(runner())


def test_call_maybe_async_async():
    async def the_coro():
        return "ok"
    async def runner():
        result = await _call_maybe_async(the_coro)
        assert result == "ok"
    asyncio.run(runner())


def test_runner_status_empty():
    h, reg, path = _make_job_dir()
    try:
        runner = Runner(reg, h)
        assert runner.status() == []
    finally:
        h.close(); path.unlink(missing_ok=True)


def test_runner_status_includes_jobs():
    h, reg, path = _make_job_dir()
    try:
        reg.add(Job(name="morning", schedule="0 9 * * *", callable="m:f"))
        runner = Runner(reg, h)
        st = runner.status()
        assert len(st) == 1
        assert st[0]["name"] == "morning"
        assert st[0]["schedule"] == "0 9 * * *"
    finally:
        h.close(); path.unlink(missing_ok=True)


def test_runner_reload_picks_up_new_jobs():
    h, reg, path = _make_job_dir()
    try:
        runner = Runner(reg, h)
        assert len(runner.status()) == 0
        reg.add(Job(name="new", schedule="@daily", callable="m:f"))
        runner.reload()
        assert len(runner.status()) == 1
    finally:
        h.close(); path.unlink(missing_ok=True)


def test_runner_fires_job():
    """Set a job to fire, run the loop briefly, confirm a missing
    callable is handled gracefully (logged + marked failed)."""
    h, reg, path = _make_job_dir()
    try:
        reg.add(Job(name="t", schedule="@hourly", callable="nonexistent:tick"))
        runner = Runner(reg, h, tick_seconds=1.0)
        st = runner._states[reg.find_by_name("t").id]
        st.next_fire_at = time.time() - 1  # force due

        async def drive():
            task = asyncio.create_task(runner.start())
            await asyncio.sleep(1.5)
            await runner.stop()
            try:
                await asyncio.wait_for(task, timeout=3.0)
            except asyncio.TimeoutError:
                task.cancel()

        asyncio.run(drive())
        latest = h.latest_run(reg.find_by_name("t").id)
        assert latest is not None
        assert latest.status == "failed"
    finally:
        h.close(); path.unlink(missing_ok=True)


def test_runner_fires_job_with_callable():
    """End-to-end: create a real Python module with a function, register
    a job pointing to it, run the loop, confirm the function was called."""
    h, reg, dbpath = _make_job_dir()
    tmp = Path(tempfile.mkdtemp())
    mod_path = tmp / "fake_jobs.py"
    mod_path.write_text(
        "CALL_COUNT = 0\n"
        "async def tick():\n"
        "    global CALL_COUNT\n"
        "    CALL_COUNT += 1\n"
    )
    sys.path.insert(0, str(tmp))
    try:
        reg.add(Job(name="t", schedule="@hourly", callable="fake_jobs:tick"))
        runner = Runner(reg, h, tick_seconds=1.0)
        st = runner._states[reg.find_by_name("t").id]
        st.next_fire_at = time.time() - 1  # force due

        async def drive():
            task = asyncio.create_task(runner.start())
            await asyncio.sleep(2.0)
            await runner.stop()
            try:
                await asyncio.wait_for(task, timeout=3.0)
            except asyncio.TimeoutError:
                task.cancel()

        asyncio.run(drive())

        import fake_jobs
        assert fake_jobs.CALL_COUNT >= 1
    finally:
        h.close(); dbpath.unlink(missing_ok=True)
        sys.path.remove(str(tmp))
        sys.modules.pop("fake_jobs", None)


def test_runner_retry_on_failure():
    """A failing job should be retried up to max_attempts."""
    h, reg, dbpath = _make_job_dir()
    tmp = Path(tempfile.mkdtemp())
    mod_path = tmp / "flaky.py"
    mod_path.write_text(
        "CALL_COUNT = 0\n"
        "async def tick():\n"
        "    global CALL_COUNT\n"
        "    CALL_COUNT += 1\n"
        "    raise RuntimeError('boom')\n"
    )
    sys.path.insert(0, str(tmp))
    try:
        j = Job(
            name="flaky", schedule="@hourly", callable="flaky:tick",
            retry=RetryPolicy(max_attempts=3, backoff_seconds=0.05),
        )
        reg.add(j)
        runner = Runner(reg, h, tick_seconds=1.0)
        st = runner._states[j.id]
        st.next_fire_at = time.time() - 1

        async def drive():
            task = asyncio.create_task(runner.start())
            await asyncio.sleep(2.0)
            await runner.stop()
            try:
                await asyncio.wait_for(task, timeout=3.0)
            except asyncio.TimeoutError:
                task.cancel()

        asyncio.run(drive())

        import flaky
        assert flaky.CALL_COUNT == 3
        latest = h.latest_run(j.id)
        assert latest.status == "failed"
        assert latest.attempts == 3
    finally:
        h.close(); dbpath.unlink(missing_ok=True)
        sys.path.remove(str(tmp))
        sys.modules.pop("flaky", None)


def test_runner_disabled_job_does_not_fire():
    h, reg, dbpath = _make_job_dir()
    tmp = Path(tempfile.mkdtemp())
    mod_path = tmp / "off.py"
    mod_path.write_text(
        "CALL_COUNT = 0\n"
        "async def tick():\n"
        "    global CALL_COUNT\n"
        "    CALL_COUNT += 1\n"
    )
    sys.path.insert(0, str(tmp))
    try:
        j = Job(name="off", schedule="@hourly", callable="off:tick", enabled=False)
        reg.add(j)
        runner = Runner(reg, h, tick_seconds=1.0)
        st = runner._states[j.id]
        st.next_fire_at = time.time() - 1

        async def drive():
            task = asyncio.create_task(runner.start())
            await asyncio.sleep(1.5)
            await runner.stop()
            try:
                await asyncio.wait_for(task, timeout=3.0)
            except asyncio.TimeoutError:
                task.cancel()

        asyncio.run(drive())

        import off
        assert off.CALL_COUNT == 0
    finally:
        h.close(); dbpath.unlink(missing_ok=True)
        sys.path.remove(str(tmp))
        sys.modules.pop("off", None)


def test_runner_quiet_hours_skip_then_advance():
    """A job whose quiet_hours cover the current hour should be skipped."""
    h, reg, dbpath = _make_job_dir()
    tmp = Path(tempfile.mkdtemp())
    mod_path = tmp / "q.py"
    mod_path.write_text(
        "CALL_COUNT = 0\n"
        "async def tick():\n"
        "    global CALL_COUNT\n"
        "    CALL_COUNT += 1\n"
    )
    sys.path.insert(0, str(tmp))
    try:
        current = datetime.now().hour
        j = Job(
            name="q", schedule="@hourly", callable="q:tick",
            quiet=QuietHours(start_hour=current, end_hour=current + 1),
        )
        reg.add(j)
        runner = Runner(reg, h, tick_seconds=1.0)
        st = runner._states[j.id]
        st.next_fire_at = time.time() - 1
        original_next = st.next_fire_at

        async def drive():
            task = asyncio.create_task(runner.start())
            await asyncio.sleep(1.5)
            await runner.stop()
            try:
                await asyncio.wait_for(task, timeout=3.0)
            except asyncio.TimeoutError:
                task.cancel()

        asyncio.run(drive())

        import q
        assert q.CALL_COUNT == 0
        assert st.next_fire_at > original_next
    finally:
        h.close(); dbpath.unlink(missing_ok=True)
        sys.path.remove(str(tmp))
        sys.modules.pop("q", None)


def test_runner_timeout_aborts_call():
    h, reg, dbpath = _make_job_dir()
    tmp = Path(tempfile.mkdtemp())
    mod_path = tmp / "slow.py"
    mod_path.write_text(
        "async def tick():\n"
        "    import asyncio\n"
        "    await asyncio.sleep(5.0)\n"
    )
    sys.path.insert(0, str(tmp))
    try:
        j = Job(
            name="slow", schedule="@hourly", callable="slow:tick",
            timeout_seconds=0.2, retry=RetryPolicy(max_attempts=1),
        )
        reg.add(j)
        runner = Runner(reg, h, tick_seconds=1.0)
        st = runner._states[j.id]
        st.next_fire_at = time.time() - 1

        async def drive():
            task = asyncio.create_task(runner.start())
            await asyncio.sleep(1.0)
            await runner.stop()
            try:
                await asyncio.wait_for(task, timeout=3.0)
            except asyncio.TimeoutError:
                task.cancel()

        asyncio.run(drive())

        latest = h.latest_run(j.id)
        assert latest.status == "failed"
        assert "timeout" in latest.error.lower()
    finally:
        h.close(); dbpath.unlink(missing_ok=True)
        sys.path.remove(str(tmp))
        sys.modules.pop("slow", None)


# ---------------------------------------------------------------------------
# runner broken callable test (this was a real bug class)
# ---------------------------------------------------------------------------

def test_runner_missing_callable_doesnt_crash():
    h, reg, dbpath = _make_job_dir()
    try:
        # callable path that does not exist
        j = Job(name="ghost", schedule="@hourly", callable="nonexistent:fn")
        reg.add(j)
        runner = Runner(reg, h, tick_seconds=1.0)
        st = runner._states[j.id]
        st.next_fire_at = time.time() - 1

        async def drive():
            task = asyncio.create_task(runner.start())
            await asyncio.sleep(1.5)
            await runner.stop()
            try:
                await asyncio.wait_for(task, timeout=3.0)
            except asyncio.TimeoutError:
                task.cancel()

        asyncio.run(drive())

        latest = h.latest_run(j.id)
        assert latest is not None
        assert latest.status == "failed"
        assert "callable" in latest.error.lower()
    finally:
        h.close(); dbpath.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def _run_all() -> tuple[int, int, list[tuple[str, str]]]:
    failures: list[tuple[str, str]] = []
    passed = 0
    total = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        total += 1
        try:
            fn()
            passed += 1
        except Exception:
            tb = traceback.format_exc()
            failures.append((name, tb))
    return passed, total, failures


if __name__ == "__main__":
    passed, total, failures = _run_all()
    print(f"\n{passed}/{total} tests passed")
    for name, tb in failures:
        print(f"\n--- FAIL: {name} ---\n{tb}")
    sys.exit(1 if failures else 0)

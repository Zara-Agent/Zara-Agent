"""test_cron_integration.py — stage 4c/4e.

Verifies Gateway.start_cron() / stop_cron() wire the cron package
(History + Registry + Runner) into the gateway correctly:

  - start_cron seeds the 8 default jobs into a fresh cron db
    (6 proactive loops + memory_idle + user_reminders)
  - the runner starts as a background task and is introspectable
  - start_cron is idempotent (second call is a no-op)
  - seed_defaults=False on an empty db leaves the registry empty
  - stop_cron is safe even if cron was never started
  - stop_cron actually tears the runner down

These construct a real Gateway with a noop LLM and a real cron sqlite
on a tmpdir.  No Ollama, no network.  Run on the VPS (the default
jobs import core.config + the tick callables).

Run:  python tests/test_cron_integration.py
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gateway.gateway import Gateway, GatewayConfig
from gateway import LLMResponse


def _make_gateway() -> Gateway:
    cfg = GatewayConfig(model="test", data_dir=Path(tempfile.mkdtemp()))
    async def noop(req):
        return LLMResponse(content="x")
    return Gateway(cfg, noop)


def test_start_cron_seeds_defaults():
    gw = _make_gateway()
    db = Path(tempfile.mkdtemp()) / "cron.db"

    async def run():
        runner = await gw.start_cron(db_path=db, background=True)
        # Give the background task a tick to enter its loop.
        await asyncio.sleep(0.05)
        jobs = runner.registry.all()
        await gw.stop_cron()
        return jobs

    jobs = asyncio.run(run())
    names = set(j.name for j in jobs)
    # Assert the original core defaults are all seeded. More jobs have been
    # added since (autonomy, skill_health, portfolio_digest, …) — check a
    # subset, not a frozen list, so this doesn't go stale on every new job.
    core = {
        "dreaming", "german_tutor", "memory_idle", "nightly_job_applier",
        "proactive_messenger", "routine_scheduler", "sensory_autonomy",
        "user_reminders",
    }
    assert core.issubset(names), f"missing core jobs: {core - names}"


def test_start_cron_is_idempotent():
    gw = _make_gateway()
    db = Path(tempfile.mkdtemp()) / "cron.db"

    async def run():
        r1 = await gw.start_cron(db_path=db)
        r2 = await gw.start_cron(db_path=db)  # second call → no-op
        same = r1 is r2
        await gw.stop_cron()
        return same

    assert asyncio.run(run()) is True


def test_start_cron_no_seed_leaves_empty():
    gw = _make_gateway()
    db = Path(tempfile.mkdtemp()) / "cron.db"

    async def run():
        runner = await gw.start_cron(db_path=db, seed_defaults=False)
        n = len(runner.registry)
        await gw.stop_cron()
        return n

    assert asyncio.run(run()) == 0


def test_stop_cron_safe_when_never_started():
    gw = _make_gateway()

    async def run():
        await gw.stop_cron()  # must not raise
        return True

    assert asyncio.run(run()) is True


def test_stop_cron_tears_down_runner():
    gw = _make_gateway()
    db = Path(tempfile.mkdtemp()) / "cron.db"

    async def run():
        await gw.start_cron(db_path=db)
        await asyncio.sleep(0.05)
        await gw.stop_cron()
        return gw._cron_runner, gw._cron_task

    runner, task = asyncio.run(run())
    assert runner is None, "runner ref should be cleared after stop"
    assert task is None, "task ref should be cleared after stop"


def test_start_cron_runner_is_live_and_scheduled():
    """Stage 4e contract: after start_cron the runner is actually
    running and has computed a future fire time for every seeded job.
    (Actual firing is covered by test_cron.py at the runner level;
    @every only supports minute granularity so we can't fire inside a
    fast unit test.)"""
    import time as _time
    gw = _make_gateway()
    db = Path(tempfile.mkdtemp()) / "cron.db"

    async def run():
        runner = await gw.start_cron(db_path=db)
        await asyncio.sleep(0.1)  # let runner.start() populate state
        running = runner._running
        states = dict(runner._states)
        await gw.stop_cron()
        return running, states

    running, states = asyncio.run(run())
    assert running is True, "runner should be live after start_cron"
    assert len(states) >= 8, f"expected >=8 scheduled jobs, got {len(states)}"
    now = _time.time()
    for name, st in states.items():
        assert st.next_fire_at > now, (
            f"job {name!r} has no future fire time: {st.next_fire_at} <= {now}"
        )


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
        except Exception as exc:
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

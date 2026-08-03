"""tests/test_nightly_applier.py — the 2026-08-04 repeated-firing fix.

The applier is scheduled `@every 30m` and is supposed to gate itself to one
run per night. On the night of 2026-08-04 it ran FIVE times — 00:00, 00:30,
01:00, 01:30, 02:00 — mailing a job-application report each time.

Three compounding defects:
  1. The run marker was written only AFTER the whole run succeeded. The run
     searches four portals and drives a sub-agent over two postings; any
     failure along the way meant the marker never landed and the next tick
     started over.
  2. `_save_state` swallowed write errors. The root filesystem was 100%
     full, so even successful runs could not persist the marker.
  3. `self._running` existed on the class but `tick()` never checked it, so
     a run outlasting the 30m interval overlapped itself.

This job submits applications and sends mail, so repeats are not harmless.
"""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import traceback
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import proactive  # noqa: E402
from proactive import NightlyJobApplier  # noqa: E402


class _FakeClient:
    def __init__(self):
        self.sent = []

    async def send_message(self, chat_id, text, *a, **kw):
        self.sent.append(text)


def _applier(tmp: Path) -> NightlyJobApplier:
    a = NightlyJobApplier()
    a.STATE_FILE = tmp / ".nightly_applier_state.json"
    return a


def _at_night(monkey_hour=1):
    """Patch datetime.now() inside proactive to a time in the 00-04 window."""
    real = proactive.datetime

    class _DT(real):
        @classmethod
        def now(cls, tz=None):
            return real(2026, 8, 4, monkey_hour, 0, 0)

    proactive.datetime = _DT
    return real


def test_marker_is_claimed_before_the_work_starts():
    """The core fix. If the run explodes immediately, the night must still
    be marked so the next 30m tick does not start over."""
    tmp = Path(tempfile.mkdtemp())
    a = _applier(tmp)
    real = _at_night()
    saved_client = proactive.telethon_client
    try:
        client = _FakeClient()
        proactive.telethon_client = client

        # Blow up at the first thing the run does after claiming.
        async def _boom(*args, **kw):
            raise RuntimeError("portal search died (simulated)")
        client.send_message = _boom

        asyncio.run(a.tick())

        state = json.loads(a.STATE_FILE.read_text())
        assert state["last_run"] == "2026-08-04", state
    finally:
        proactive.datetime = real
        proactive.telethon_client = saved_client


def test_second_tick_same_night_does_nothing():
    """The symptom: five runs in one night."""
    tmp = Path(tempfile.mkdtemp())
    a = _applier(tmp)
    real = _at_night()
    saved_client = proactive.telethon_client
    try:
        client = _FakeClient()
        proactive.telethon_client = client
        starts = []

        async def _count(chat_id, text, *a_, **kw):
            # Count only the run's opening message. The error path also
            # sends (an "❌ ..." report), and counting that too would make
            # a single failed run look like two runs.
            if "Initiating" in text:
                starts.append(1)
                raise RuntimeError("stop here")
        client.send_message = _count

        for _ in range(5):          # 00:00, 00:30, 01:00, 01:30, 02:00
            asyncio.run(a.tick())

        assert len(starts) == 1, f"applier started {len(starts)} times, expected 1"
    finally:
        proactive.datetime = real
        proactive.telethon_client = saved_client


def test_refuses_to_run_when_marker_cannot_be_persisted():
    """If the marker can't be written (a full disk, as on 2026-08-04) the
    run must be skipped — running anyway is what caused the repeats."""
    a = _applier(Path(tempfile.mkdtemp()))
    a.STATE_FILE = Path("/proc/nonexistent/state.json")   # unwritable
    real = _at_night()
    saved_client = proactive.telethon_client
    try:
        client = _FakeClient()
        proactive.telethon_client = client
        asyncio.run(a.tick())
        assert client.sent == [], \
            f"ran despite an unpersistable marker: {client.sent}"
    finally:
        proactive.datetime = real
        proactive.telethon_client = saved_client


def test_save_state_reports_failure_instead_of_swallowing():
    a = _applier(Path(tempfile.mkdtemp()))
    assert a._save_state({"last_run": "2026-08-04"}) is True
    a.STATE_FILE = Path("/proc/nonexistent/state.json")
    assert a._save_state({"last_run": "x"}) is False


def test_reentrancy_guard_blocks_overlapping_runs():
    """A run can outlast the 30m tick interval."""
    tmp = Path(tempfile.mkdtemp())
    a = _applier(tmp)
    real = _at_night()
    saved_client = proactive.telethon_client
    try:
        proactive.telethon_client = _FakeClient()
        a._running = True                  # pretend a run is in flight
        asyncio.run(a.tick())
        assert not a.STATE_FILE.exists(), \
            "claimed the night while another run was in progress"
    finally:
        proactive.datetime = real
        proactive.telethon_client = saved_client


def test_guard_released_even_when_the_run_raises():
    """One crash must not wedge the applier until the next restart."""
    tmp = Path(tempfile.mkdtemp())
    a = _applier(tmp)
    real = _at_night()
    saved_client = proactive.telethon_client
    try:
        client = _FakeClient()
        proactive.telethon_client = client

        async def _boom(*args, **kw):
            raise RuntimeError("boom")
        client.send_message = _boom

        asyncio.run(a.tick())
        assert a._running is False, "re-entrancy guard left set after a crash"
    finally:
        proactive.datetime = real
        proactive.telethon_client = saved_client


def test_outside_the_window_is_still_a_no_op():
    tmp = Path(tempfile.mkdtemp())
    a = _applier(tmp)
    real = proactive.datetime

    class _Noon(real):
        @classmethod
        def now(cls, tz=None):
            return real(2026, 8, 4, 12, 0, 0)

    proactive.datetime = _Noon
    saved_client = proactive.telethon_client
    try:
        proactive.telethon_client = _FakeClient()
        asyncio.run(a.tick())
        assert not a.STATE_FILE.exists(), "ran outside the 00-04 window"
    finally:
        proactive.datetime = real
        proactive.telethon_client = saved_client


if __name__ == "__main__":
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    passed = failed = 0
    for name, fn in fns:
        try:
            fn()
            print(f"  ✓ {name}")
            passed += 1
        except Exception:
            print(f"  ✗ {name}")
            traceback.print_exc()
            failed += 1
    print(f"\n{passed}/{passed + failed} passed")
    sys.exit(1 if failed else 0)

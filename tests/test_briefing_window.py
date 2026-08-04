"""tests/test_briefing_window.py — the morning briefing must not fire at night.

The gate was only "past 08:30", with no upper bound, so any tick after the
briefing time would send one. Whenever the bot started late or was restarted
after a quiet morning, the first tick fired a "morning" briefing hours late.
Observed duplicates all had that shape: 2026-08-04 20:52, 2026-08-03 19:34,
2026-07-31 14:36.
"""
import asyncio
import sys
from datetime import datetime
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cron import morning  # noqa: E402


class FakeMemory:
    def __init__(self, flag=""):
        self.meta = {(0, morning._META_KEY): flag} if flag else {}

    def _meta_get(self, chat_id, key, default=""):
        return self.meta.get((chat_id, key), default)

    def _meta_set(self, chat_id, key, value):
        self.meta[(chat_id, key)] = value

    def add(self, *a, **kw):
        pass


def _run_at(hour, minute, flag="", client=object()):
    """maybe_send with the clock pinned. Returns (status, memory)."""
    mem = FakeMemory(flag)
    fake_now = datetime(2026, 8, 5, hour, minute)

    class FakeDT(datetime):
        @classmethod
        def now(cls, tz=None):
            return fake_now

    with mock.patch.object(morning, "datetime", FakeDT), \
         mock.patch.object(morning, "_get_client", lambda: client), \
         mock.patch.object(morning, "compose_briefing", create=True):
        status = asyncio.run(morning.maybe_send(mem))
    return status, mem


def test_before_briefing_time_does_nothing():
    status, mem = _run_at(7, 0)
    assert status == ""
    assert not mem.meta


def test_late_night_does_not_send():
    """THE bug: 20:52 used to send a morning briefing."""
    status, mem = _run_at(20, 52)
    assert "window-passed" in status, status


def test_late_night_marks_day_done():
    """Otherwise it re-evaluates every minute until midnight."""
    _, mem = _run_at(20, 52)
    assert mem._meta_get(0, morning._META_KEY, "") == "2026-08-05"


def test_already_sent_today_is_skipped():
    status, _ = _run_at(9, 0, flag="2026-08-05")
    assert status == ""


def test_other_observed_duplicates_blocked():
    for hh, mm in ((19, 34), (14, 36), (22, 0)):
        status, _ = _run_at(hh, mm)
        assert "window-passed" in status, f"{hh}:{mm} -> {status!r}"


def test_inside_window_is_not_blocked():
    """A slightly late start must still get its briefing."""
    status, _ = _run_at(9, 0)
    assert "window-passed" not in status, status


def test_window_edge_is_inclusive():
    """08:30 + 4h = 12:30 still sends; 12:31 does not."""
    assert "window-passed" not in _run_at(12, 30)[0]
    assert "window-passed" in _run_at(12, 31)[0]


def _run_all():
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    ok = 0
    for name, fn in fns:
        try:
            fn()
            print(f"ok    {name}")
            ok += 1
        except Exception as e:
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{ok}/{len(fns)} tests passed")
    return ok == len(fns)


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)

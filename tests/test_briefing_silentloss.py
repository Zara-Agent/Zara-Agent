"""test_briefing_silentloss.py — the morning briefing must not be silently
lost when compose/send hangs or fails.

Root cause this pins down (2026-08-13): cron/morning.py::maybe_send marked
`last_briefing_day = today` BEFORE composing/sending. When the ml_intern
news sub-agent stalled (core/briefing.py::_ai_news_bullets had no asyncio
timebox), the 300s cron tick cancelled the task; CancelledError is a
BaseException, so `except Exception` never caught it, the mark persisted,
and every later tick no-op'd on `last_briefing_day == today`. The whole
day's briefing vanished with zero error log.

Guarantees this suite enforces:
  1. mark-after-send: the day is only marked done AFTER a confirmed send.
     A failure/hang must NOT mark the day, so it can retry within the
     4h window.
  2. attempt throttle: a failed attempt records `last_briefing_attempt_ts`,
     not the day; a retry inside the throttle window is skipped (no spam),
     but after the window it sends.
  3. news timebox: _ai_news_bullets can't stall compose_briefing — a
     hanging ml_intern is cut off and the section omitted.
"""
import os, sys, asyncio, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class FakeMemory:
    def __init__(self):
        self.meta = {}
    def _meta_get(self, uid, key, default=""):
        return self.meta.get((uid, key), default)
    def _meta_set(self, uid, key, value):
        self.meta[(uid, key)] = value
    def add(self, *a, **k):
        pass


class FakeClient:
    """Records what the day-marker was AT send time — proves mark-after-send."""
    def __init__(self, memory, fail=False):
        self.memory = memory
        self.fail = fail
        self.sent = []
        self.meta_at_send = None
    async def send_message(self, chat_id, chunk, parse_mode=None):
        # capture the day-marker state the moment we actually send
        self.meta_at_send = self.memory._meta_get(0, "last_briefing_day", "")
        if self.fail:
            raise RuntimeError("simulated send failure")
        self.sent.append(chunk)


async def _fake_compose(*, gateway=None, reflection="", include_news=True,
                        surface="default"):
    return ("Good morning babu!", [("Today's tasks", "do the thing")])


def _patch(monkeypatch, memory, client):
    import cron.morning as M
    import core.config as cfg
    import core.briefing as B
    monkeypatch.setattr(M, "_get_client", lambda: client)
    monkeypatch.setattr(M, "_get_gateway", lambda: None)
    monkeypatch.setattr(B, "compose_briefing", _fake_compose)
    monkeypatch.setattr(cfg, "ALLOWED_CHAT_IDS", [123])


class _FixedDateTime:
    """Replacement for cron.morning.datetime so maybe_send sees a fixed now."""
    def __init__(self, fixed_dt):
        self._fixed = fixed_dt
    def now(self):
        return self._fixed


def test_mark_happens_only_after_send(monkeypatch):
    import cron.morning as M
    from datetime import datetime as RealDt
    fixed = RealDt(2026, 8, 13, 9, 0, 0)  # inside the 08:30 + 4h window
    monkeypatch.setattr(M, "datetime", _FixedDateTime(fixed))

    mem = FakeMemory()
    client = FakeClient(mem, fail=False)
    _patch(monkeypatch, mem, client)

    assert mem._meta_get(0, "last_briefing_day", "") != "2026-08-13"
    note = asyncio.run(M.maybe_send(mem))

    assert note == " briefing-sent"
    assert client.sent, "message was actually sent"
    # the key assertion: at send time the day was NOT yet marked done
    assert client.meta_at_send != "2026-08-13", (
        "day marked BEFORE send — a hang/cancel here would lose the whole day")
    # and AFTER a successful send it is marked (so later ticks no-op)
    assert mem._meta_get(0, "last_briefing_day", "") == "2026-08-13"


def test_failure_does_not_mark_day_done(monkeypatch):
    import cron.morning as M
    from datetime import datetime as RealDt
    fixed = RealDt(2026, 8, 13, 9, 0, 0)
    monkeypatch.setattr(M, "datetime", _FixedDateTime(fixed))

    mem = FakeMemory()
    client = FakeClient(mem, fail=True)
    _patch(monkeypatch, mem, client)

    note = asyncio.run(M.maybe_send(mem))
    assert note == " briefing-error"
    # day must NOT be marked — a failure has to be retryable
    assert mem._meta_get(0, "last_briefing_day", "") != "2026-08-13"
    # but an attempt timestamp was recorded (so we throttle, not spam)
    assert float(mem._meta_get(0, "last_briefing_attempt_ts", "0")) > 0


def test_throttle_blocks_retry_inside_window(monkeypatch):
    import cron.morning as M
    from datetime import datetime as RealDt
    fixed = RealDt(2026, 8, 13, 9, 0, 5)
    monkeypatch.setattr(M, "datetime", _FixedDateTime(fixed))

    mem = FakeMemory()
    client = FakeClient(mem, fail=False)
    _patch(monkeypatch, mem, client)
    # a failed attempt 3 seconds ago — inside the 10-min throttle
    mem._meta_set(0, "last_briefing_attempt_ts", str(fixed.timestamp() - 3))

    note = asyncio.run(M.maybe_send(mem))
    assert note == ""          # throttled — no send, no error
    assert client.sent == []   # nothing sent


def test_retry_after_throttle_window(monkeypatch):
    import cron.morning as M
    from datetime import datetime as RealDt
    fixed = RealDt(2026, 8, 13, 9, 11, 0)
    monkeypatch.setattr(M, "datetime", _FixedDateTime(fixed))

    mem = FakeMemory()
    client = FakeClient(mem, fail=False)
    _patch(monkeypatch, mem, client)
    # an attempt 11 minutes ago — outside the 10-min throttle
    mem._meta_set(0, "last_briefing_attempt_ts", str(fixed.timestamp() - 660))

    note = asyncio.run(M.maybe_send(mem))
    assert note == " briefing-sent"
    assert client.sent  # actually sent on the retry


def test_news_bullets_timebox_hangs():
    """_ai_news_bullets must return '' within the timebox when ml_intern hangs,
    not stall compose_briefing past the cron tick (the original silent loss)."""
    import core.briefing as B
    import agents.deep_research as dr

    B._NEWS_TIMEOUT_S = 2  # short for the test

    async def hang(*a, **k):
        await asyncio.sleep(1000)  # would stall forever
    dr.deep_research = hang  # _ai_news_bullets imports this lazily each call

    async def go():
        t0 = time.time()
        # outer guard so the test FAILS fast instead of hanging the suite
        # for 1000s when the internal timebox is absent (the original bug).
        out = await asyncio.wait_for(B._ai_news_bullets(None), timeout=10)
        return out, time.time() - t0

    out, dt = asyncio.run(go())
    assert out == "", "a hanging ml_intern must yield empty news, not stall"
    assert dt < 8, f"news section took {dt:.1f}s — timebox not enforced"


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))
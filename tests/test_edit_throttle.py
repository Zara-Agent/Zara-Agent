"""tests/test_edit_throttle.py — pacing and backoff for streamed edits.

Pins the behaviour that was missing on 2026-08-18, when a 250 ms debounce
plus `except Exception: pass` turned Telegram's rate limit into a
three-minute outage that silently dropped Owner's replies.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.edit_throttle import (  # noqa: E402
    DEFAULT_MIN_INTERVAL, EditThrottle, flood_seconds,
)


class Clock:
    def __init__(self, t=1000.0): self.t = t
    def __call__(self): return self.t
    def advance(self, d): self.t += d


class FakeFloodWait(Exception):
    """Shaped like telethon's FloodWaitError."""
    def __init__(self, seconds):
        self.seconds = seconds
        super().__init__(
            f"A wait of {seconds} seconds is required "
            f"(caused by EditMessageRequest)")


def _t(**kw):
    c = Clock()
    return EditThrottle(clock=c, **kw), c


# ── flood detection ────────────────────────────────────────────────────────

def test_flood_seconds_from_attribute():
    assert flood_seconds(FakeFloodWait(271)) == 271.0


def test_flood_seconds_from_message_when_attribute_missing():
    """Some wrappers re-raise the text without .seconds."""
    e = RuntimeError("A wait of 210 seconds is required "
                     "(caused by EditMessageRequest)")
    assert flood_seconds(e) == 210.0


def test_flood_seconds_returns_none_for_ordinary_errors():
    for e in (ValueError("boom"),
              RuntimeError("Message was not modified"),
              RuntimeError("message to edit not found")):
        assert flood_seconds(e) is None, e


def test_flood_seconds_handles_zero_and_float():
    assert flood_seconds(FakeFloodWait(0)) == 0.0
    e = RuntimeError("A wait of 1.5 seconds is required")
    assert flood_seconds(e) == 1.5


def test_flood_seconds_ignores_a_negative_attribute():
    class Weird(Exception):
        seconds = -5
    assert flood_seconds(Weird()) is None


# ── pacing ─────────────────────────────────────────────────────────────────

def test_first_edit_is_always_allowed():
    th, _ = _t()
    assert th.ready() is True


def test_pacing_blocks_a_too_soon_edit():
    """THE regression: 250 ms token edits were ~10x Telegram's budget."""
    th, c = _t(min_interval=1.5)
    th.mark_sent()
    c.advance(0.25)                     # the old debounce
    assert th.ready() is False
    c.advance(1.30)                     # now past 1.5s total
    assert th.ready() is True


def test_default_interval_is_well_above_the_old_debounce():
    assert DEFAULT_MIN_INTERVAL >= 1.0


def test_zero_interval_allows_everything():
    th, _ = _t(min_interval=0)
    th.mark_sent()
    assert th.ready() is True


# ── backoff ────────────────────────────────────────────────────────────────

def test_flood_starts_a_cooldown_that_blocks_edits():
    th, c = _t()
    th.handle(FakeFloodWait(271))
    assert th.cooling is True
    assert th.ready() is False
    c.advance(270)
    assert th.ready() is False
    # +1.5s beyond the cooldown: pacing restarts when it lapses, so the
    # first post-cooldown edit still waits min_interval. See
    # test_pacing_restarts_after_a_cooldown.
    c.advance(1.1 + DEFAULT_MIN_INTERVAL)
    assert th.ready() is True


def test_cooldowns_extend_and_never_shorten():
    """A short flood arriving during a long one must not release us early."""
    th, c = _t()
    th.handle(FakeFloodWait(271))
    c.advance(10)
    th.handle(FakeFloodWait(5))         # shorter
    assert th.cooldown_remaining() > 250


def test_handle_returns_none_for_non_flood_errors():
    th, _ = _t()
    assert th.handle(ValueError("nope")) is None
    assert th.cooling is False


def test_flood_and_skip_counters():
    th, _ = _t()
    th.handle(FakeFloodWait(30))
    th.skip(); th.skip()
    s = th.stats()
    assert s["floods"] == 1 and s["skipped"] == 2 and s["cooldown_s"] == 30.0


def test_pacing_restarts_after_a_cooldown():
    """We must not fire the instant the cooldown lapses."""
    th, c = _t(min_interval=1.5)
    th.handle(FakeFloodWait(10))
    c.advance(10.01)
    assert th.ready() is False          # cooldown over, pacing still holds
    c.advance(1.5)
    assert th.ready() is True


# ── the finaliser ──────────────────────────────────────────────────────────

def test_sleep_for_final_is_zero_when_clear():
    th, _ = _t()
    assert th.sleep_for_final() == 0.0


def test_sleep_for_final_waits_out_a_short_flood():
    """Waiting beats delete+resend: the message is already on screen, and a
    resend can fail outright and lose the answer (what happened at 04:46)."""
    th, _ = _t()
    th.handle(FakeFloodWait(30))
    assert th.sleep_for_final() == 30.0


def test_sleep_for_final_is_capped():
    th, _ = _t(max_sleep=120)
    th.handle(FakeFloodWait(600))
    assert th.sleep_for_final() == 120.0


def test_sleep_for_final_shrinks_as_time_passes():
    th, c = _t()
    th.handle(FakeFloodWait(60))
    c.advance(45)
    assert 14.0 <= th.sleep_for_final() <= 15.0


def _run_all():
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    ok = 0
    for name, fn in fns:
        try:
            fn(); print(f"ok    {name}"); ok += 1
        except Exception as e:
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{ok}/{len(fns)} tests passed")
    return ok == len(fns)


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)

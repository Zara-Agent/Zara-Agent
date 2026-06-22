"""test_recent_context.py — Store.recent_context windowing.

The proactive messenger must reference RECENT talk (last ~2 days), not
stale week-old turns. recent_context:
  - returns only turns within max_days of today,
  - newest last,
  - capped at `limit`,
  - skips Zara's own [Proactive] pings and tool-plumbing junk,
  - returns "" when nothing is recent.

Run:  python tests/test_recent_context.py
"""

from __future__ import annotations

import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory_layer.store import Store


def _store():
    d = tempfile.mkdtemp()
    return Store(base_dir=Path(d))


def _day(offset: int) -> str:
    return (date.today() - timedelta(days=offset)).isoformat()


def test_only_recent_days_returned():
    s = _store()
    old = _day(7)
    recent = _day(0)
    s.append_turn(old, f"{old}T10:00:00", "user", "week old talk about taxes")
    s.append_turn(recent, f"{recent}T10:00:00", "user", "today talk about the gym")
    ctx = s.recent_context(max_days=2)
    assert "gym" in ctx, ctx
    assert "taxes" not in ctx, ctx


def test_newest_last():
    s = _store()
    d = _day(0)
    s.append_turn(d, f"{d}T09:00:00", "user", "first thing")
    s.append_turn(d, f"{d}T18:00:00", "user", "later thing")
    ctx = s.recent_context(max_days=2)
    assert ctx.index("later thing") > ctx.index("first thing"), ctx


def test_limit_caps_count():
    s = _store()
    d = _day(0)
    for i in range(20):
        s.append_turn(d, f"{d}T10:{i:02d}:00", "user", f"msg number {i}")
    ctx = s.recent_context(max_days=2, limit=5)
    assert len(ctx.splitlines()) == 5, len(ctx.splitlines())
    # the 5 kept should be the newest (15..19)
    assert "msg number 19" in ctx and "msg number 0" not in ctx


def test_skips_proactive_and_tooljunk():
    s = _store()
    d = _day(0)
    s.append_turn(d, f"{d}T10:00:00", "assistant", "[Proactive] hey how's it going")
    s.append_turn(d, f"{d}T10:01:00", "assistant", '{"ok": true, "result": 1}')
    s.append_turn(d, f"{d}T10:02:00", "user", "real message here")
    ctx = s.recent_context(max_days=2)
    assert "real message here" in ctx
    assert "Proactive" not in ctx, ctx
    assert '"ok"' not in ctx, ctx


def test_empty_when_nothing_recent():
    s = _store()
    old = _day(30)
    s.append_turn(old, f"{old}T10:00:00", "user", "ancient")
    assert s.recent_context(max_days=2) == ""


def _run_all():
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {e!r}")
    print(f"\n{'ALL GREEN' if fails == 0 else f'{fails} FAILURES'}")
    return fails


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)

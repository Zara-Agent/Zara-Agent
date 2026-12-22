"""test_reminders.py — user-defined reminder store + tick.

Covers cron/reminders.py:
  - add_reminder validates the schedule and stores a record
  - add_reminder rejects a bad schedule (CronError) and empty text
  - list_reminders filters by chat
  - cancel_reminder removes by id and respects chat ownership
  - tick fires due reminders, reschedules, and returns a summary
  - tick is a no-op when nothing is due

Pure-python (no telethon import at module load).  We point the store
at a tmpfile and use a fake client to capture sends.

Run:  python tests/test_reminders.py
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cron import reminders
from cron.schedule import CronError


class _FakeClient:
    def __init__(self):
        self.sent = []  # (chat_id, text)

    async def send_message(self, chat_id, text):
        self.sent.append((chat_id, text))


def _fresh_store():
    """Point the module store at a brand-new tmp file."""
    tmp = Path(tempfile.mkdtemp()) / "reminders.json"
    reminders._STORE_PATH = tmp
    reminders.telethon_client = None
    # reminders.tick() also drives the daily health self-check; isolate it
    # (point its stamp at a fresh tmp + mark it "just ran") so a real health
    # alert (e.g. "backup repo empty") can't pollute these assertions.
    try:
        from cron import health_check
        health_check._STAMP = Path(tempfile.mkdtemp()) / "hc_last"
        health_check._STAMP.write_text(str(time.time()), encoding="utf-8")
    except Exception:
        pass
    return tmp


def test_add_reminder_stores_and_validates():
    _fresh_store()
    item = reminders.add_reminder(123, "@every 15m", "drink water")
    assert item["chat_id"] == 123
    assert item["text"] == "drink water"
    assert item["schedule"] == "@every 15m"
    assert item["enabled"] is True
    assert item["next_fire"] > time.time()
    assert len(item["id"]) == 8
    # persisted
    assert len(reminders.list_reminders()) == 1


def test_add_reminder_rejects_bad_schedule():
    _fresh_store()
    try:
        reminders.add_reminder(1, "every fortnight maybe", "x")
    except CronError:
        pass
    else:
        raise AssertionError("expected CronError for a bad schedule")
    assert reminders.list_reminders() == []


def test_add_reminder_rejects_empty_text():
    _fresh_store()
    try:
        reminders.add_reminder(1, "@every 1h", "   ")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for empty text")


def test_list_reminders_filters_by_chat():
    _fresh_store()
    reminders.add_reminder(1, "@every 1h", "a")
    reminders.add_reminder(2, "@every 1h", "b")
    reminders.add_reminder(1, "@every 2h", "c")
    assert len(reminders.list_reminders()) == 3
    assert len(reminders.list_reminders(1)) == 2
    assert len(reminders.list_reminders(2)) == 1


def test_cancel_reminder_respects_ownership():
    _fresh_store()
    a = reminders.add_reminder(1, "@every 1h", "a")
    # chat 2 cannot cancel chat 1's reminder
    assert reminders.cancel_reminder(a["id"], chat_id=2) is False
    assert len(reminders.list_reminders()) == 1
    # the owner can
    assert reminders.cancel_reminder(a["id"], chat_id=1) is True
    assert reminders.list_reminders() == []


def test_tick_fires_due_and_reschedules():
    _fresh_store()
    client = _FakeClient()
    reminders.telethon_client = client
    item = reminders.add_reminder(777, "@every 1m", "stretch")
    # force it due
    items = reminders._load()
    items[0]["next_fire"] = time.time() - 5
    reminders._save(items)
    old_next = items[0]["next_fire"]

    result = asyncio.run(reminders.tick())
    # tick() now also drives scheduled_agents, so the status is
    # "reminders: <x> | agents: <y>" — assert on the reminder portion.
    assert "reminders: fired 1" in result, f"got {result!r}"
    assert client.sent == [(777, "⏰ stretch")], f"got {client.sent!r}"
    # rescheduled into the future
    after = reminders._load()[0]
    assert after["next_fire"] > old_next
    assert after["next_fire"] > time.time()


def test_tick_none_due_is_noop():
    _fresh_store()
    client = _FakeClient()
    reminders.telethon_client = client
    reminders.add_reminder(1, "@every 2h", "later")  # next_fire in the future
    result = asyncio.run(reminders.tick())
    assert "reminders: none due" in result, f"got {result!r}"
    assert client.sent == []


def test_tick_empty_store():
    _fresh_store()
    result = asyncio.run(reminders.tick())
    assert "reminders: none due" in result
    assert ("agents: none due" in result or "agents: no scheduled agents" in result
            or "agents:error" in result)
    assert "health: not due" in result or "health:error" in result


def test_oneshot_at_in_creates_once_reminder():
    _fresh_store()
    item = reminders.add_reminder(1, "@in 30m", "call mom")
    assert item["once"] is True
    assert item["next_fire"] > time.time() + 60  # ~30 min out
    item2 = reminders.add_reminder(1, "@at 23:59", "sleep")
    assert item2["once"] is True


def test_oneshot_fires_then_deletes():
    _fresh_store()
    client = _FakeClient()
    reminders.telethon_client = client
    r = reminders.add_reminder(5, "@in 1h", "ping")
    items = reminders._load()
    items[0]["next_fire"] = time.time() - 1  # force due
    reminders._save(items)
    res = asyncio.run(reminders.tick())
    assert "reminders: fired 1" in res, res
    assert client.sent == [(5, "⏰ ping")]
    # one-shot is gone after firing
    assert reminders.list_reminders() == []


def test_recurring_survives_firing():
    _fresh_store()
    client = _FakeClient()
    reminders.telethon_client = client
    reminders.add_reminder(5, "@every 1m", "stand up")
    items = reminders._load()
    items[0]["next_fire"] = time.time() - 1
    reminders._save(items)
    asyncio.run(reminders.tick())
    assert len(reminders.list_reminders()) == 1  # recurring stays


def test_snooze_pushes_next_fire():
    _fresh_store()
    r = reminders.add_reminder(1, "@every 1h", "x")
    before = reminders.list_reminders()[0]["next_fire"]
    ok = reminders.snooze_reminder(r["id"], 30)
    assert ok
    after = reminders.list_reminders()[0]["next_fire"]
    assert after >= before + 30 * 60 - 5


def test_bad_oneshot_at_raises():
    _fresh_store()
    try:
        reminders.add_reminder(1, "@at not-a-time", "x")
    except CronError:
        pass
    else:
        raise AssertionError("expected CronError for bad @at")


def _run_all() -> None:
    tests = sorted(
        (name, fn) for name, fn in globals().items()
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
    passed = len(tests) - failed
    print(f"\n{passed}/{len(tests)} tests passed" + (f", {failed} failed" if failed else ""))
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    _run_all()

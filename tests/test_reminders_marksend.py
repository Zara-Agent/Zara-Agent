"""reminders.tick() must not persist a fire that never went out.

_save() used to run BEFORE the asyncio.gather that actually sent, so a
one-shot reminder was deleted and a recurring one advanced regardless of
whether Telegram accepted the message. A failed send lost the reminder with
nothing left to retry -- the mark-before-send shape that cost three days of
morning briefings on 2026-08-11..13.
"""
import asyncio
import json

import pytest

import cron.reminders as R


class _Client:
    """Telethon stand-in. boom=True makes every send raise."""

    def __init__(self, boom=False):
        self.boom = boom
        self.sent = []

    async def send_message(self, chat_id, text):
        if self.boom:
            raise RuntimeError("Telegram unreachable")
        self.sent.append((chat_id, text))
        return True


@pytest.fixture
def store(tmp_path, monkeypatch):
    p = tmp_path / "reminders.json"
    monkeypatch.setattr(R, "_PATH", str(p), raising=False)
    saved = {}

    def _load():
        return json.loads(json.dumps(saved.get("items", [])))

    def _save(items):
        saved["items"] = json.loads(json.dumps(items))

    monkeypatch.setattr(R, "_load", _load)
    monkeypatch.setattr(R, "_save", _save)
    return saved


def _one_shot():
    return [{"id": "r1", "enabled": True, "next_fire": 0, "once": True,
             "chat_id": 123, "text": "take a break"}]


def _recurring():
    return [{"id": "r2", "enabled": True, "next_fire": 0, "once": False,
             "schedule": "*/5 * * * *", "chat_id": 123, "text": "stand up"}]


def test_oneshot_survives_a_failed_send(store, monkeypatch):
    """The regression. A send that raises must NOT delete the reminder."""
    store["items"] = _one_shot()
    monkeypatch.setattr(R, "telethon_client", _Client(boom=True))
    asyncio.run(R.tick())
    ids = [r["id"] for r in store["items"]]
    assert "r1" in ids, "one-shot was dropped despite the send failing"
    assert store["items"][0]["fail_count"] == 1
    assert store["items"][0]["enabled"] is True, "must stay due for a retry"


def test_oneshot_is_dropped_after_a_successful_send(store, monkeypatch):
    store["items"] = _one_shot()
    c = _Client()
    monkeypatch.setattr(R, "telethon_client", c)
    asyncio.run(R.tick())
    assert c.sent == [(123, "⏰ take a break")]
    assert [r["id"] for r in store["items"]] == []


def test_recurring_does_not_advance_on_a_failed_send(store, monkeypatch):
    store["items"] = _recurring()
    monkeypatch.setattr(R, "telethon_client", _Client(boom=True))
    asyncio.run(R.tick())
    r = store["items"][0]
    assert r["next_fire"] == 0, "advanced past a fire that never happened"
    assert r["fail_count"] == 1


def test_recurring_advances_on_success(store, monkeypatch):
    store["items"] = _recurring()
    monkeypatch.setattr(R, "telethon_client", _Client())
    asyncio.run(R.tick())
    assert store["items"][0]["next_fire"] > 0


def test_repeated_failures_disable_rather_than_loop_forever(store, monkeypatch):
    """Unbounded retry would re-fire every minute against a dead chat."""
    store["items"] = _one_shot()
    monkeypatch.setattr(R, "telethon_client", _Client(boom=True))
    for _ in range(R._MAX_SEND_FAILS):
        asyncio.run(R.tick())
    r = store["items"][0]
    assert r["fail_count"] == R._MAX_SEND_FAILS
    assert r["enabled"] is False, "should be disabled, not retried forever"


def test_fail_count_clears_after_recovery(store, monkeypatch):
    store["items"] = _recurring()
    monkeypatch.setattr(R, "telethon_client", _Client(boom=True))
    asyncio.run(R.tick())
    assert store["items"][0]["fail_count"] == 1
    monkeypatch.setattr(R, "telethon_client", _Client())
    asyncio.run(R.tick())
    assert "fail_count" not in store["items"][0]

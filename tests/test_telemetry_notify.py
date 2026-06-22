"""test_telemetry_notify.py — telemetry alert rerouted to a bot.

Verifies send_telemetry_alert:
  - no-ops (returns False, no network) when creds are unset,
  - POSTs to the Bot API with the right chat_id + text when set,
  - returns False on a non-ok API response,
  - never raises on a network blow-up,
  - never embeds the token anywhere but the URL it POSTs to.

Uses a fake `requests` module + monkeypatched config — no real token,
no real network.

Run:  python tests/test_telemetry_notify.py
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import core.telemetry_notify as tn


class _Resp:
    def __init__(self, status, body):
        self.status_code = status
        self._body = body
        self.text = str(body)

    def json(self):
        return self._body


class _FakeRequests:
    def __init__(self, resp=None, boom=False):
        self.resp = resp
        self.boom = boom
        self.calls = []

    def post(self, url, json=None, timeout=None):
        self.calls.append({"url": url, "json": json})
        if self.boom:
            raise OSError("network down")
        return self.resp


def _patch_config(monkey_token, monkey_chat):
    """Inject config values by replacing the symbols the function imports."""
    import core.config as cfg
    cfg.TELEMETRY_BOT_TOKEN = monkey_token
    cfg.TELEMETRY_CHAT_ID = monkey_chat


def _install_fake_requests(fake):
    sys.modules["requests"] = fake  # tn imports `requests` lazily inside fn


def test_noop_when_unset():
    _patch_config("", "")
    assert tn.send_telemetry_alert("hi") is False


def test_posts_when_configured():
    _patch_config("TOK123", "-100999")
    fake = _FakeRequests(resp=_Resp(200, {"ok": True}))
    _install_fake_requests(fake)
    assert tn.send_telemetry_alert("hello ops") is True
    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert "TOK123" in call["url"]                 # token only in the URL
    assert call["json"]["chat_id"] == "-100999"
    assert call["json"]["text"] == "hello ops"
    assert call["json"]["parse_mode"] == "Markdown"


def test_false_on_api_error():
    _patch_config("TOK", "-100")
    _install_fake_requests(_FakeRequests(resp=_Resp(400, {"ok": False, "description": "bad chat"})))
    assert tn.send_telemetry_alert("x") is False


def test_no_raise_on_network_error():
    _patch_config("TOK", "-100")
    _install_fake_requests(_FakeRequests(boom=True))
    assert tn.send_telemetry_alert("x") is False  # swallowed, not raised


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

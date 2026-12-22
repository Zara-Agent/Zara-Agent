"""Tests for tools/sentinel_event.py::page_events — the Telegram push for
high-signal sentinel events (new_skill / code_break / upstream_release).
Reuses the watchdog telemetry bot creds. stdlib-only, never raises, no-op
if creds missing.

Run on the Pi: cd ~/zara/files && python3 -m pytest tests/test_sentinel_page.py -v
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tools.sentinel_event as se


class _Resp:
    def __init__(self, status=200, body='{"ok":true}'):
        self.status = status
        self._body = body.encode()
    def read(self):
        return self._body
    def __enter__(self):
        return self
    def __exit__(self, *a):
        return False


def _patch_urlopen(monkeypatch, sink):
    monkeypatch.setattr(se.urllib.request, "urlopen",
                        lambda req, timeout=10: (sink.append(req), _Resp())[1])


def test_skips_non_page_classes(monkeypatch):
    sink = []
    _patch_urlopen(monkeypatch, sink)
    monkeypatch.setenv("TELEMETRY_BOT_TOKEN", "tok")
    monkeypatch.setenv("TELEMETRY_CHAT_ID", "123")
    n = se.page_events([{"class": "code_edit", "report": "r1"},
                        {"class": "new_skill", "report": "r2"}])
    assert n == 1 and len(sink) == 1   # only new_skill paged


def test_noop_without_creds(monkeypatch):
    called = []
    _patch_urlopen(monkeypatch, called)
    monkeypatch.delenv("TELEMETRY_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEMETRY_CHAT_ID", raising=False)
    n = se.page_events([{"class": "new_skill", "report": "r"}])
    assert n == 0 and called == []     # never touches the network


def test_never_raises_on_network_error(monkeypatch):
    def boom(*a, **k):
        raise OSError("net down")
    monkeypatch.setattr(se.urllib.request, "urlopen", boom)
    monkeypatch.setenv("TELEMETRY_BOT_TOKEN", "tok")
    monkeypatch.setenv("TELEMETRY_CHAT_ID", "123")
    n = se.page_events([{"class": "code_break", "report": "r"}])
    assert n == 0                     # failed send swallowed, not raised


def test_pages_each_page_class(monkeypatch):
    sink = []
    _patch_urlopen(monkeypatch, sink)
    monkeypatch.setenv("TELEMETRY_BOT_TOKEN", "tok")
    monkeypatch.setenv("TELEMETRY_CHAT_ID", "123")
    events = [{"class": c, "report": c}
              for c in ("new_skill", "code_break", "upstream_release")]
    n = se.page_events(events)
    assert n == 3 and len(sink) == 3


def test_message_text_carries_class_and_report(monkeypatch):
    sink = []
    _patch_urlopen(monkeypatch, sink)
    monkeypatch.setenv("TELEMETRY_BOT_TOKEN", "tok")
    monkeypatch.setenv("TELEMETRY_CHAT_ID", "123")
    se.page_events([{"class": "new_skill", "report": "new skill live: x_skill"}])
    import json
    body = json.loads(sink[0].data.decode())
    assert "new_skill" in body["text"]
    assert "x_skill" in body["text"]
    assert body["chat_id"] == "123"
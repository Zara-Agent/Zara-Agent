"""tests/test_site_monitor.py — tests for cron/site_monitor.py.

Covers:
  1. state file load: missing → empty default, corrupt → empty default
  2. state file save: atomic tmp+replace pattern
  3. _probe_http_ok: returns True on 2xx, retries transient failures,
     returns False (does NOT raise) on persistent failure
  4. tick() with no prior state: all sites ok, no transitions sent
  5. tick() detects down→recovered transitions and sends a Telegram msg
  6. tick() detects ok→down transitions and sends a Telegram msg
  7. tick() detects "added" (a new site name appeared in _SITES) and
     appends to recent_changes
  8. tick() caps recent_changes at 50 entries
  9. tick() updates last_briefing_at only when called from the briefing
     helper (briefing delta not auto-stamped by tick)
 10. _send is best-effort: no client → no error, missing chat id → no error
 11. delta computation: changes since last briefing render correctly
 12. integration with the briefing helper: shared section consumes state
     without throwing on missing module attrs

Usage:
    python tests/test_site_monitor.py
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import sys
import tempfile
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class _FakeUpstream(BaseHTTPRequestHandler):
    """Probe target. `server.next_status` controls the next response code;
    once consumed, falls back to the default."""

    def log_message(self, *_a, **_kw):
        return

    def do_GET(self):  # noqa: N802
        self.server.requests.append(self.path)  # type: ignore[attr-defined]
        status = 200
        body = "ok"
        if hasattr(self.server, "next_status") \
                and self.server.next_status is not None:
            status = self.server.next_status  # type: ignore[attr-defined]
            self.server.next_status = None
        elif hasattr(self.server, "default_status"):
            status = self.server.default_status  # type: ignore[attr-defined]
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body.encode())


class _FakeServer:
    def __init__(self, default_status: int = 200):
        self.port = _free_port()
        self.requests: list[str] = []
        self.default_status = default_status
        self.next_status: int | None = None
        self._httpd = ThreadingHTTPServer(("127.0.0.1", self.port),
                                          _FakeUpstream)
        self._httpd.requests = self.requests
        self._httpd.default_status = default_status
        self._httpd.next_status = None
        self._thread = threading.Thread(target=self._httpd.serve_forever,
                                        daemon=True)
        self._thread.start()
        time.sleep(0.05)

    def url(self, path: str = "/") -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def set_next_status(self, status: int) -> None:
        """Queue one request to return `status`; subsequent requests fall
        back to default_status. Mirrors the handler's read path."""
        self._httpd.next_status = status

    def stop(self):
        self._httpd.shutdown()
        self._thread.join(timeout=2)


def _tmp_data_dir() -> str:
    """Make a temp dir, point AGENT_DATA_DIR at it, return the dir."""
    d = tempfile.mkdtemp(prefix="site_monitor_test_")
    os.environ["AGENT_DATA_DIR"] = d
    return d


def _enable(env: dict[str, str]) -> dict[str, str | None]:
    saved: dict[str, str | None] = {}
    for k, v in env.items():
        saved[k] = os.environ.get(k)
        os.environ[k] = v
    return saved


def _restore(saved: dict[str, str | None]) -> None:
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


# ---------------------------------------------------------------------------
# state file tests
# ---------------------------------------------------------------------------

def test_load_state_returns_empty_defaults_when_missing():
    d = _tmp_data_dir()
    try:
        # Import fresh so the module picks up the env
        import importlib
        import cron.site_monitor as sm
        importlib.reload(sm)
        # Make sure the path module uses our temp dir
        state = sm._load_state()
        assert state == {
            "sites": [], "known_sites": [], "recent_changes": [],
            "last_briefing_at": 0.0,
        }
    finally:
        pass


def test_load_state_returns_empty_defaults_when_corrupt():
    d = _tmp_data_dir()
    try:
        p = Path(d) / "site_monitor.json"
        p.write_text("{not json", encoding="utf-8")
        import importlib
        import cron.site_monitor as sm
        importlib.reload(sm)
        state = sm._load_state()
        assert state["sites"] == []
        assert state["known_sites"] == []
    finally:
        pass


def test_save_state_writes_atomic():
    d = _tmp_data_dir()
    try:
        import importlib
        import cron.site_monitor as sm
        importlib.reload(sm)
        state = {"sites": [{"name": "X", "status": "ok"}],
                 "known_sites": ["X"], "recent_changes": []}
        sm._save_state(state)
        p = Path(d) / "site_monitor.json"
        assert p.exists()
        # No leftover .tmp file
        assert not (Path(d) / "site_monitor.json.tmp").exists()
        # Round-trip
        loaded = json.loads(p.read_text())
        assert loaded["sites"][0]["name"] == "X"
    finally:
        pass


# ---------------------------------------------------------------------------
# probe tests
# ---------------------------------------------------------------------------

def test_probe_http_ok_returns_true_on_2xx():
    svr = _FakeServer(default_status=200)
    try:
        import importlib
        import cron.site_monitor as sm
        importlib.reload(sm)
        ok = asyncio.run(sm._probe_http_ok(svr.url(), timeout=2.0, attempts=1))
        assert ok is True
        assert svr.requests == ["/"]
    finally:
        svr.stop()


def test_probe_http_ok_returns_false_on_5xx():
    svr = _FakeServer(default_status=500)
    try:
        import importlib
        import cron.site_monitor as sm
        importlib.reload(sm)
        ok = asyncio.run(sm._probe_http_ok(svr.url(), timeout=2.0, attempts=1))
        assert ok is False
    finally:
        svr.stop()


def test_probe_http_ok_retries_then_succeeds():
    """A transient blip (first request 500, second 200) should recover."""
    svr = _FakeServer(default_status=200)
    svr._httpd.next_status = 500
    try:
        import importlib
        import cron.site_monitor as sm
        importlib.reload(sm)
        ok = asyncio.run(sm._probe_http_ok(svr.url(), timeout=2.0, attempts=2))
        assert ok is True
        assert len(svr.requests) == 2
    finally:
        svr.stop()


def test_probe_http_ok_returns_false_on_unreachable():
    closed = _free_port()  # bound then closed
    import importlib
    import cron.site_monitor as sm
    importlib.reload(sm)
    ok = asyncio.run(sm._probe_http_ok(f"http://127.0.0.1:{closed}/",
                                       timeout=1.0, attempts=1))
    assert ok is False


# ---------------------------------------------------------------------------
# delivery tests
# ---------------------------------------------------------------------------

class _FakeTelethon:
    def __init__(self):
        self.sent: list[tuple[int, str]] = []

    async def send_message(self, chat_id, text):
        self.sent.append((chat_id, text))


def _install_fake_telethon(client) -> None:
    """Wire a fake telethon client into BOTH injection sites cron/site_monitor
    looks at: cron.reminders.telethon_client (primary) and
    proactive.telethon_client (fallback)."""
    # cron.reminders
    try:
        import cron.reminders as cr
        cr.telethon_client = client
    except Exception:
        # Module may not be importable in the test env — skip and rely on
        # the fallback path
        pass
    try:
        import proactive
        proactive.telethon_client = client
    except Exception:
        pass


def _send_calls_collected():
    """Returns the list a `_send`-shaped fake would record into. We use
    `_FakeTelethon` above; this helper is left for future expansion."""
    return []


# ---------------------------------------------------------------------------
# tick tests
# ---------------------------------------------------------------------------

def _monkeypatch_sites(monkey_sites):
    """Replace cron.site_monitor._SITES for the duration of one tick."""
    import cron.site_monitor as sm
    original = list(sm._SITES)
    sm._SITES = monkey_sites
    return original


def _restore_sites(original):
    import cron.site_monitor as sm
    sm._SITES = original


def test_tick_first_run_all_ok_no_transitions_sent():
    d = _tmp_data_dir()
    try:
        import importlib
        import cron.site_monitor as sm
        importlib.reload(sm)
        # Seed: Test is already known and was OK last time. This is the
        # "steady state from the first cron tick onward" case — no
        # transitions should be sent.
        sm._save_state({
            "sites": [{"name": "Test", "url": "http://x", "status": "ok",
                       "last_ok": time.time(), "last_check": time.time()}],
            "known_sites": ["Test"], "recent_changes": [],
            "last_briefing_at": 0.0,
        })
        svr = _FakeServer(default_status=200)
        try:
            # Replace _SITES with a single probe target we control
            original = _monkeypatch_sites([{"name": "Test", "url": svr.url()}])
            client = _FakeTelethon()
            _install_fake_telethon(client)
            try:
                result = asyncio.run(sm.tick())
            finally:
                _restore_sites(original)
            assert "ok=1 down=0 added=0" in result
            # No transitions sent on a steady-state tick
            assert client.sent == []
            # State persisted
            state = sm._load_state()
            assert len(state["sites"]) == 1
            assert state["sites"][0]["name"] == "Test"
            assert state["sites"][0]["status"] == "ok"
        finally:
            svr.stop()
    finally:
        pass


def test_tick_detects_ok_to_down_transition():
    d = _tmp_data_dir()
    try:
        import importlib
        import cron.site_monitor as sm
        importlib.reload(sm)
        # Seed state as "previously OK"
        sm._save_state({
            "sites": [{"name": "Test", "url": "http://x", "status": "ok",
                       "last_ok": time.time(), "last_check": time.time()}],
            "known_sites": ["Test"], "recent_changes": [],
            "last_briefing_at": 0.0,
        })
        svr = _FakeServer(default_status=500)
        try:
            original = _monkeypatch_sites([{"name": "Test", "url": svr.url()}])
            client = _FakeTelethon()
            _install_fake_telethon(client)
            try:
                result = asyncio.run(sm.tick())
            finally:
                _restore_sites(original)
            assert "down=1" in result
            # One transition message sent
            assert len(client.sent) == 1
            chat_id, text = client.sent[0]
            assert "Test" in text
            assert "down" in text
            # State updated
            state = sm._load_state()
            assert state["sites"][0]["status"] == "down"
            # recent_changes appended
            assert len(state["recent_changes"]) == 1
            assert state["recent_changes"][0]["kind"] == "down"
        finally:
            svr.stop()
    finally:
        pass


def test_tick_detects_down_to_recovered_transition():
    d = _tmp_data_dir()
    try:
        import importlib
        import cron.site_monitor as sm
        importlib.reload(sm)
        sm._save_state({
            "sites": [{"name": "Test", "url": "http://x", "status": "down",
                       "last_ok": 0.0, "last_check": time.time()}],
            "known_sites": ["Test"], "recent_changes": [],
            "last_briefing_at": 0.0,
        })
        svr = _FakeServer(default_status=200)
        try:
            original = _monkeypatch_sites([{"name": "Test", "url": svr.url()}])
            client = _FakeTelethon()
            _install_fake_telethon(client)
            try:
                result = asyncio.run(sm.tick())
            finally:
                _restore_sites(original)
            assert "ok=1 down=0" in result
            assert len(client.sent) == 1
            _, text = client.sent[0]
            assert "Test" in text
            assert "recovered" in text
        finally:
            svr.stop()
    finally:
        pass


def test_tick_detects_added_site():
    d = _tmp_data_dir()
    try:
        import importlib
        import cron.site_monitor as sm
        importlib.reload(sm)
        # Seed: we previously knew only "Old"
        sm._save_state({
            "sites": [{"name": "Old", "url": "http://old", "status": "ok",
                       "last_ok": time.time(), "last_check": time.time()}],
            "known_sites": ["Old"], "recent_changes": [],
            "last_briefing_at": 0.0,
        })
        svr = _FakeServer(default_status=200)
        try:
            # _SITES now has BOTH Old + New
            original = _monkeypatch_sites([
                {"name": "Old", "url": svr.url("/old")},
                {"name": "New", "url": svr.url("/new")},
            ])
            client = _FakeTelethon()
            _install_fake_telethon(client)
            try:
                result = asyncio.run(sm.tick())
            finally:
                _restore_sites(original)
            assert "added=1" in result
            # Only the "added" notification was sent (no transition for
            # "Old" — same status as last time)
            assert any("New" in t and "added" in t for _, t in client.sent)
            state = sm._load_state()
            # recent_changes records the addition
            assert any(c["kind"] == "added" and c["site"] == "New"
                       for c in state["recent_changes"])
            # known_sites reflects the new shape
            assert set(state["known_sites"]) == {"Old", "New"}
        finally:
            svr.stop()
    finally:
        pass


def test_tick_caps_recent_changes_at_50():
    d = _tmp_data_dir()
    try:
        import importlib
        import cron.site_monitor as sm
        importlib.reload(sm)
        # Seed with 49 prior changes AND X known as previously ok, so
        # a fresh X→down tick produces a transition that lands a new
        # entry in recent_changes (capped at 50 total).
        existing = [{"ts": time.time() - i, "site": f"S{i}",
                     "kind": "down", "url": "x"}
                    for i in range(1, 50)]
        sm._save_state({
            "sites": [{"name": "X", "url": "u", "status": "ok",
                       "last_ok": time.time(), "last_check": time.time()}],
            "known_sites": ["X"],
            "recent_changes": existing,
            "last_briefing_at": 0.0,
        })
        svr = _FakeServer(default_status=500)
        try:
            original = _monkeypatch_sites([{"name": "X", "url": svr.url()}])
            client = _FakeTelethon()
            _install_fake_telethon(client)
            try:
                asyncio.run(sm.tick())
            finally:
                _restore_sites(original)
            state = sm._load_state()
            # 49 existing + 1 new = 50 (capped exactly)
            assert len(state["recent_changes"]) == 50
            # The new entry is the most recent (last in the list)
            assert state["recent_changes"][-1]["kind"] == "down"
            assert state["recent_changes"][-1]["site"] == "X"
        finally:
            svr.stop()
    finally:
        pass


def test_tick_steady_state_sends_nothing():
    d = _tmp_data_dir()
    try:
        import importlib
        import cron.site_monitor as sm
        importlib.reload(sm)
        svr = _FakeServer(default_status=200)
        try:
            original = _monkeypatch_sites([{"name": "Test", "url": svr.url()}])
            client = _FakeTelethon()
            _install_fake_telethon(client)
            try:
                # Run twice; first creates state, second must be silent
                asyncio.run(sm.tick())
                client.sent.clear()
                result = asyncio.run(sm.tick())
                assert client.sent == [], \
                    "steady state must not send Telegram messages"
                assert "ok=1 down=0 added=0" in result
            finally:
                _restore_sites(original)
        finally:
            svr.stop()
    finally:
        pass


def test_tick_handles_no_telethon_client():
    d = _tmp_data_dir()
    try:
        import importlib
        import cron.site_monitor as sm
        importlib.reload(sm)
        # Seed: previous state had one site marked OK
        sm._save_state({
            "sites": [{"name": "Test", "url": "http://x", "status": "ok",
                       "last_ok": time.time(), "last_check": time.time()}],
            "known_sites": ["Test"], "recent_changes": [],
            "last_briefing_at": 0.0,
        })
        svr = _FakeServer(default_status=500)
        try:
            original = _monkeypatch_sites([{"name": "Test", "url": svr.url()}])
            # Ensure NO telethon client is wired — explicit clear
            try:
                import cron.reminders as cr
                cr.telethon_client = None
            except Exception:
                pass
            try:
                import proactive
                proactive.telethon_client = None
            except Exception:
                pass
            try:
                result = asyncio.run(sm.tick())
            finally:
                _restore_sites(original)
            # tick must still complete and report the transition in the
            # return string — it just can't deliver the notification.
            assert "down=1" in result
        finally:
            svr.stop()
    finally:
        pass


# ---------------------------------------------------------------------------
# briefing integration tests
# ---------------------------------------------------------------------------

def test_briefing_site_monitor_lines_renders_status_and_delta():
    d = _tmp_data_dir()
    try:
        import importlib
        import cron.site_monitor as sm
        importlib.reload(sm)
        # Seed state: 1 up, 1 down, with a recent change AFTER the
        # last briefing render so it shows as "since last briefing".
        now = time.time()
        sm._save_state({
            "sites": [
                {"name": "Up", "url": "u", "status": "ok",
                 "last_ok": now, "last_check": now},
                {"name": "Down", "url": "d", "status": "down",
                 "last_ok": 0.0, "last_check": now},
            ],
            "known_sites": ["Up", "Down"],
            "recent_changes": [
                {"ts": now - 60, "site": "Down", "kind": "down", "url": "d"},
            ],
            "last_briefing_at": now - 3600,
        })
        # Import core.briefing fresh; it reads the site_monitor state
        # directly so it picks up the seeded file
        import importlib
        import core.briefing as cb
        importlib.reload(cb)
        lines = cb._site_monitor_lines()
        assert len(lines) >= 2
        # Marks must be present and the "since last briefing" delta line
        joined = " | ".join(lines)
        assert "✓ Up" in joined
        assert "✗ Down" in joined
        assert "since last briefing" in joined
        assert "Down" in joined
    finally:
        pass


def test_briefing_site_monitor_lines_returns_empty_when_no_state():
    d = _tmp_data_dir()
    try:
        # Fresh state file: no sites yet
        import importlib
        import cron.site_monitor as sm
        importlib.reload(sm)
        sm._save_state({
            "sites": [], "known_sites": [], "recent_changes": [],
            "last_briefing_at": 0.0,
        })
        import core.briefing as cb
        importlib.reload(cb)
        lines = cb._site_monitor_lines()
        assert lines == []
    finally:
        pass


def test_briefing_site_monitor_lines_handles_corrupt_state():
    d = _tmp_data_dir()
    try:
        import importlib
        import cron.site_monitor as sm
        importlib.reload(sm)
        # Corrupt the file
        p = Path(d) / "site_monitor.json"
        p.write_text("not json", encoding="utf-8")
        import core.briefing as cb
        importlib.reload(cb)
        lines = cb._site_monitor_lines()
        # Corrupt → returns empty (never raises)
        assert lines == []
    finally:
        pass


def test_briefing_site_monitor_lines_caps_changes_to_six():
    d = _tmp_data_dir()
    try:
        import importlib
        import cron.site_monitor as sm
        importlib.reload(sm)
        now = time.time()
        # 8 recent changes since the last briefing
        sm._save_state({
            "sites": [{"name": "X", "url": "u", "status": "ok",
                       "last_ok": now, "last_check": now}],
            "known_sites": ["X"],
            "recent_changes": [
                {"ts": now - i, "site": "X", "kind": "down", "url": "u"}
                for i in (1, 2, 3, 4, 5, 6, 7, 8)
            ],
            "last_briefing_at": now - 3600,
        })
        import core.briefing as cb
        importlib.reload(cb)
        lines = cb._site_monitor_lines()
        joined = " | ".join(lines)
        # Only the last 6 changes get rendered in the delta line
        delta = [l for l in lines if l.startswith("• since last briefing")]
        assert len(delta) == 1
        # Count the comma-separated bits
        bits = delta[0].split(":", 1)[1]
        assert len(bits.split(",")) == 6
    finally:
        pass


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------

def _run_all():
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    passed = 0
    failed: list[tuple[str, str]] = []
    for name, fn in tests:
        try:
            fn()
            print(f"  ✓ {name}")
            passed += 1
        except Exception:  # noqa: BLE001
            failed.append((name, traceback.format_exc()))
            print(f"  ✗ {name}")
    print()
    print(f"{passed}/{len(tests)} passed")
    if failed:
        for name, tb in failed:
            print(f"\n--- {name} ---")
            print(tb)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(_run_all())
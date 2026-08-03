"""tests/test_trendshift.py — tests for the TrendShift.io bridge.

Covers:
  1. default-off behaviour: every entry point returns _disabled
  2. import + module-level config attrs
  3. _parse_trending_html extracts repo cards from a real-looking HTML page
  4. _parse_trending_html applies language filter + limit
  5. _parse_trending_html is robust to markup shifts (missing fields → "")
  6. _get returns an _error dict (not an exception) on connection refused
  7. _get returns an _error dict with status on 4xx/5xx
  8. trendshift_trending_fn builds the right path for week/month
  9. trendshift_trending_fn clamps limit, validates since
 10. trendshift_trending_fn returns a clear note when parsing yields 0 repos
 11. The gateway registers trendshift_trending as a long-tail skill tagged
     trendshift + research.

Usage:
    python tests/test_trendshift.py
"""

from __future__ import annotations

import json
import os
import socket
import sys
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


_SAMPLE_HTML = """
<html><body>
<ul class="repo-list">
  <li class="repo-list-item">
    <a href="https://github.com/ownerA/cool-thing">
      <img alt="ownerA/cool-thing" />
      <span class="repo-name">cool-thing</span>
      <p class="repo-description">A really nice thing</p>
      <span class="repo-language">Python</span>
      <span class="repo-stars">+123 stars today</span>
    </a>
  </li>
  <li class="repo-list-item">
    <a href="https://github.com/ownerB/other-thing">
      <img alt="ownerB/other-thing" />
      <span class="repo-name">other-thing</span>
      <p class="repo-description">Built in Rust, ships fast</p>
      <span class="repo-language">Rust</span>
      <span class="repo-stars">+456 stars this week</span>
    </a>
  </li>
  <li class="repo-list-item">
    <a href="https://github.com/ownerC/typo">
      <img alt="ownerC/typo" />
    </a>
  </li>
  <li class="repo-list-item">
    <a href="https://github.com/ownerD/webtoon-bot">
      <img alt="ownerD/webtoon-bot" />
      <p class="repo-description">Webtoon scraper in Go</p>
      <span class="repo-language">Go</span>
      <span class="repo-stars">+12 stars today</span>
    </a>
  </li>
</ul>
</body></html>
"""


class _FakeUpstream(BaseHTTPRequestHandler):
    def log_message(self, *_a, **_kw):
        return

    def do_GET(self):  # noqa: N802
        self.server.requests.append(("GET", self.path))  # type: ignore[attr-defined]
        status = self.server.status  # type: ignore[attr-defined]
        body = self.server.body  # type: ignore[attr-defined]
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        body_bytes = body.encode("utf-8")
        self.send_header("Content-Length", str(len(body_bytes)))
        self.end_headers()
        self.wfile.write(body_bytes)


class _FakeServer:
    def __init__(self, *, status: int = 200, body: str = ""):
        self.port = _free_port()
        self.requests: list[tuple[str, str]] = []
        self.status = status
        self.body = body
        self._httpd = ThreadingHTTPServer(("127.0.0.1", self.port),
                                          _FakeUpstream)
        self._httpd.requests = self.requests
        self._httpd.status = status
        self._httpd.body = body
        self._thread = threading.Thread(target=self._httpd.serve_forever,
                                        daemon=True)
        self._thread.start()
        time.sleep(0.05)

    def url(self, prefix: str = "") -> str:
        return f"http://127.0.0.1:{self.port}{prefix}"

    def stop(self):
        self._httpd.shutdown()
        self._thread.join(timeout=2)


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
# tests
# ---------------------------------------------------------------------------

def test_module_imports_and_config():
    os.environ["ZARA_TRENDSHIFT"] = "0"
    import importlib
    import tools.trendshift as t
    importlib.reload(t)
    assert hasattr(t, "ZARA_TRENDSHIFT")
    assert hasattr(t, "TRENDSHIFT_URL")
    assert hasattr(t, "TRENDSHIFT_TIMEOUT")
    assert t.ZARA_TRENDSHIFT is False
    assert t.TRENDSHIFT_URL == "https://trendshift.io"
    assert t.TRENDSHIFT_TIMEOUT == 15.0
    assert callable(t.trendshift_trending_fn)
    # Signature accepts (args, *, ctx)
    import inspect
    sig = inspect.signature(t.trendshift_trending_fn)
    assert "ctx" in sig.parameters or any(
        p.kind is p.VAR_KEYWORD for p in sig.parameters.values())


def test_disabled_by_default_blocks_entry_point():
    os.environ["ZARA_TRENDSHIFT"] = "0"
    import importlib
    import tools.trendshift as t
    importlib.reload(t)
    out = t.trendshift_trending_fn({}, ctx=None)
    assert "[error]" in out
    assert "OFF" in out
    # No fetch attempted when disabled
    assert "trendshift fetch failed" not in out


def test_parse_trending_html_extracts_repo_cards():
    os.environ["ZARA_TRENDSHIFT"] = "1"
    import importlib
    import tools.trendshift as t
    importlib.reload(t)
    repos = t._parse_trending_html(_SAMPLE_HTML, limit=10, since="today")
    assert len(repos) == 4
    # First card sanity
    a = repos[0]
    assert a["full_name"] == "ownerA/cool-thing"
    assert a["url"] == "https://github.com/ownerA/cool-thing"
    assert a["description"] == "A really nice thing"
    assert a["language"] == "Python"
    assert a["stars_today"] == "+123"
    assert a["momentum_window"] == "today"
    # Rust entry
    assert repos[1]["language"] == "Rust"
    assert repos[1]["stars_today"] == "+456"
    # Card with minimal markup still appears (description/language empty)
    assert repos[2]["full_name"] == "ownerC/typo"
    assert repos[2]["description"] == ""
    assert repos[2]["language"] == ""


def test_parse_trending_html_respects_language_filter():
    os.environ["ZARA_TRENDSHIFT"] = "1"
    import importlib
    import tools.trendshift as t
    importlib.reload(t)
    py_only = t._parse_trending_html(_SAMPLE_HTML, language="python",
                                     limit=10, since="today")
    assert all(r["language"].lower() == "python" for r in py_only)
    assert {r["full_name"] for r in py_only} == {"ownerA/cool-thing"}
    go_only = t._parse_trending_html(_SAMPLE_HTML, language="go",
                                     limit=10, since="today")
    assert {r["full_name"] for r in go_only} == {"ownerD/webtoon-bot"}


def test_parse_trending_html_respects_limit():
    os.environ["ZARA_TRENDSHIFT"] = "1"
    import importlib
    import tools.trendshift as t
    importlib.reload(t)
    limited = t._parse_trending_html(_SAMPLE_HTML, limit=2, since="today")
    assert len(limited) == 2
    assert limited[0]["full_name"] == "ownerA/cool-thing"
    assert limited[1]["full_name"] == "ownerB/other-thing"


def test_get_returns_error_dict_on_connection_refused():
    os.environ["ZARA_TRENDSHIFT"] = "1"
    closed = _free_port()
    import importlib
    import tools.trendshift as t
    importlib.reload(t)
    # Point the module at the closed port
    saved = _enable({"TRENDSHIFT_URL": f"http://127.0.0.1:{closed}",
                     "TRENDSHIFT_TIMEOUT": "2"})
    try:
        importlib.reload(t)
        body = t._get("")
        assert "_error" in body, f"expected _error, got {body!r}"
        assert "unreachable" in body["_error"].lower() or \
               "Connection" in body["_error"] or \
               "refused" in body["_error"].lower()
        assert body["_status"] == 0
    finally:
        _restore(saved)


def test_get_returns_error_dict_on_5xx():
    svr = _FakeServer(status=503, body="<html>down</html>")
    saved = _enable({"TRENDSHIFT_URL": svr.url(),
                     "TRENDSHIFT_TIMEOUT": "5"})
    try:
        import importlib
        import tools.trendshift as t
        importlib.reload(t)
        body = t._get("")
        assert "_error" in body, f"expected _error, got {body!r}"
        assert body["_status"] == 503
        assert "503" in body["_error"]
    finally:
        _restore(saved)
        svr.stop()


def test_get_wraps_html_in_dict():
    svr = _FakeServer(status=200, body=_SAMPLE_HTML)
    saved = _enable({"TRENDSHIFT_URL": svr.url(),
                     "TRENDSHIFT_TIMEOUT": "5"})
    try:
        import importlib
        import tools.trendshift as t
        importlib.reload(t)
        body = t._get("")
        assert "_html" in body
        assert "ownerA/cool-thing" in body["_html"]
        # Server saw the request at the right path
        assert ("GET", "/") in svr.requests
    finally:
        _restore(saved)
        svr.stop()


def test_trending_routes_week_and_month_to_correct_paths():
    svr = _FakeServer(status=200, body=_SAMPLE_HTML)
    saved = _enable({"TRENDSHIFT_URL": svr.url(),
                     "TRENDSHIFT_TIMEOUT": "5"})
    try:
        import importlib
        import tools.trendshift as t
        importlib.reload(t)
        t.trendshift_trending_fn({"since": "week", "limit": 3}, ctx=None)
        t.trendshift_trending_fn({"since": "month", "limit": 3}, ctx=None)
        t.trendshift_trending_fn({"since": "today", "limit": 3}, ctx=None)
        # week → /trending, month → /trending/monthly, today → /
        paths = [p for _, p in svr.requests]
        assert "/trending" in paths
        assert "/trending/monthly" in paths
        assert "/" in paths
    finally:
        _restore(saved)
        svr.stop()


def test_trending_clamps_limit_and_validates_since():
    svr = _FakeServer(status=200, body=_SAMPLE_HTML)
    saved = _enable({"TRENDSHIFT_URL": svr.url(),
                     "TRENDSHIFT_TIMEOUT": "5"})
    try:
        import importlib
        import tools.trendshift as t
        importlib.reload(t)
        # Limit over the max (25) → clamp
        out = t.trendshift_trending_fn({"limit": 9999}, ctx=None)
        parsed = json.loads(out)
        assert len(parsed["results"]) <= 25
        # Limit below 1 → clamp to 1 (we have 4 cards)
        out = t.trendshift_trending_fn({"limit": 0}, ctx=None)
        parsed = json.loads(out)
        assert len(parsed["results"]) <= 1
        # Bad since → defaults to today
        out = t.trendshift_trending_fn({"since": "yesterday"}, ctx=None)
        parsed = json.loads(out)
        assert parsed["since"] == "today"
        # Non-int limit → defaults to 10
        out = t.trendshift_trending_fn({"limit": "abc"}, ctx=None)
        parsed = json.loads(out)
        assert isinstance(parsed, dict)
    finally:
        _restore(saved)
        svr.stop()


def test_trending_returns_clear_note_when_parse_yields_zero_repos():
    empty_html = "<html><body><p>no repos</p></body></html>"
    svr = _FakeServer(status=200, body=empty_html)
    saved = _enable({"TRENDSHIFT_URL": svr.url(),
                     "TRENDSHIFT_TIMEOUT": "5"})
    try:
        import importlib
        import tools.trendshift as t
        importlib.reload(t)
        out = t.trendshift_trending_fn({"limit": 10}, ctx=None)
        parsed = json.loads(out)
        assert parsed["results"] == []
        # Note explains the situation so the model can quote it
        assert "_note" in parsed
        assert "parseable" in parsed["_note"].lower() or \
               "no parseable" in parsed["_note"].lower() or \
               "markup may have shifted" in parsed["_note"].lower()
        assert "_url" in parsed
    finally:
        _restore(saved)
        svr.stop()


def test_trending_handles_fetch_error_as_clear_string():
    svr = _FakeServer(status=502, body="<html>bad gateway</html>")
    saved = _enable({"TRENDSHIFT_URL": svr.url(),
                     "TRENDSHIFT_TIMEOUT": "5"})
    try:
        import importlib
        import tools.trendshift as t
        importlib.reload(t)
        out = t.trendshift_trending_fn({}, ctx=None)
        assert "[error]" in out
        assert "502" in out
    finally:
        _restore(saved)
        svr.stop()


def test_gateway_registers_skill():
    """The wiring in gateway.py must expose trendshift_trending as a
    long-tail skill, tagged for both brand ('trendshift') and topic
    ('research')."""
    import tempfile
    os.environ.setdefault("AGENT_DATA_DIR", tempfile.mkdtemp())
    # Force the env flag on so the import path doesn't suppress anything
    os.environ["ZARA_TRENDSHIFT"] = "1"
    from gateway.gateway import Gateway, GatewayConfig, LLMResponse
    cfg = GatewayConfig(model="test", data_dir=Path(tempfile.mkdtemp()))

    async def noop(req):
        return LLMResponse(content="x")
    gw = Gateway(cfg, noop)
    assert gw.registry.has("trendshift_trending")
    s = gw.registry.get("trendshift_trending")
    # Long-tail: model should discover via search_tools, not auto-on
    assert s.always_on is False
    assert "trendshift" in s.tags
    assert "research" in s.tags
    # search_tools finds it for both the brand and the topic
    hits = {h.name for h in gw.registry.search("trendshift github trending")}
    assert "trendshift_trending" in hits
    # describe returns a usable spec
    desc = gw.registry.describe("trendshift_trending")
    assert desc is not None
    assert "language" in desc["parameters"]["properties"]
    assert "limit" in desc["parameters"]["properties"]
    assert "since" in desc["parameters"]["properties"]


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
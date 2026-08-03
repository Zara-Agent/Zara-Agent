"""tests/test_trendshift.py — tests for the TrendShift.io bridge.

Covers:
  1. default-off behaviour: every entry point returns _disabled
  2. import + module-level config attrs
  3. _parse_trending extracts repo cards from a real-looking HTML page
  4. _parse_trending applies language filter + limit
  5. _parse_trending is robust to markup shifts (missing fields → "")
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


# A trendshift.io page in its REAL shape: no trending markup at all, just
# a Next.js RSC flight payload in `self.__next_f.push([1,"..."])` chunks
# whose argument is a JSON string literal. The two <a href="github.com/...">
# anchors below are footer links — deliberately present, because the old
# scraper matched exactly those and reported them as "trending".
def _flight_page(rows: list[dict], *, split: bool = True) -> str:
    """Build a page embedding `rows` the way trendshift really does."""
    inner = json.dumps({"initialData": rows}, ensure_ascii=False)
    # The site wraps it in more RSC scaffolding; the leading `29:["$",...`
    # prefix mimics that so the parser can't rely on the payload starting
    # cleanly at the key.
    payload = '29:["$","$L2a",null,' + inner + ']\n'
    literal = json.dumps(payload)          # -> a JSON string literal
    if split:
        # Real pages break the payload across many push() calls.
        mid = len(literal) // 2
        head, tail = literal[:mid], literal[mid:]
        chunks = (f'<script>self.__next_f.push([1,{head}"])</script>'
                  f'<script>self.__next_f.push([1,"{tail}])</script>')
    else:
        chunks = f'<script>self.__next_f.push([1,{literal}])</script>'
    return (
        "<html><body>"
        '<a href="https://github.com/liweiyi88/onedump">footer link</a>'
        '<a href="https://github.com/liweiyi88/gosnakego">footer link</a>'
        f"{chunks}"
        "</body></html>"
    )


_ROWS = [
    {"id": 1, "date": "2026-08-03T00:00:00Z", "rank": 1, "score": 13475,
     "full_name": "ownerA/cool-thing", "language": "Python",
     "repository_stars": 15341, "repository_stars_gained": 2111,
     "repository_forks": 2279,
     "repository_description": "A really nice thing"},
    {"id": 2, "date": "2026-08-03T00:00:00Z", "rank": 2, "score": 9000,
     "full_name": "ownerB/other-thing", "language": "Rust",
     "repository_stars": 9244, "repository_stars_gained": 456,
     "repository_forks": 100,
     "repository_description": "Built in Rust, ships fast"},
    {"id": 3, "date": "2026-08-03T00:00:00Z", "rank": 3, "score": 500,
     "full_name": "ownerC/typo", "language": "",
     "repository_stars": 12, "repository_stars_gained": 1,
     "repository_forks": 0, "repository_description": ""},
    {"id": 4, "date": "2026-08-03T00:00:00Z", "rank": 4, "score": 400,
     "full_name": "ownerD/webtoon-bot", "language": "Go",
     "repository_stars": 700, "repository_stars_gained": 12,
     "repository_forks": 9,
     "repository_description": "Webtoon scraper in Go"},
]

_SAMPLE_HTML = _flight_page(_ROWS)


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


def test_parse_trending_extracts_repo_cards():
    os.environ["ZARA_TRENDSHIFT"] = "1"
    import importlib
    import tools.trendshift as t
    importlib.reload(t)
    repos = t._parse_trending(_SAMPLE_HTML, limit=10, since="today")
    assert len(repos) == 4, repos
    a = repos[0]
    assert a["full_name"] == "ownerA/cool-thing"
    assert a["url"] == "https://github.com/ownerA/cool-thing"
    assert a["description"] == "A really nice thing"
    assert a["language"] == "Python"
    assert a["rank"] == 1
    assert a["stars"] == 15341
    assert a["stars_gained"] == 2111
    assert a["momentum_window"] == "today"
    assert repos[1]["language"] == "Rust"
    assert repos[1]["stars_gained"] == 456
    # A row with empty description/language still appears
    assert repos[2]["full_name"] == "ownerC/typo"
    assert repos[2]["description"] == ""
    assert repos[2]["language"] == ""


def test_parse_ignores_footer_github_anchors():
    """The exact bug this parser replaced. The old regex scraper matched
    <a href="github.com/..."> anchors, and the only ones on a real
    trendshift page are the site author's two footer links — so it would
    hand Owner `liweiyi88/onedump` as today's #1 trending repo."""
    os.environ["ZARA_TRENDSHIFT"] = "1"
    import importlib
    import tools.trendshift as t
    importlib.reload(t)
    names = {r["full_name"]
             for r in t._parse_trending(_SAMPLE_HTML, limit=25, since="today")}
    assert "liweiyi88/onedump" not in names
    assert "liweiyi88/gosnakego" not in names


def test_parse_handles_payload_split_across_push_chunks():
    """Real pages break the flight payload over ~24 push() calls; the
    array we want straddles them."""
    os.environ["ZARA_TRENDSHIFT"] = "1"
    import importlib
    import tools.trendshift as t
    importlib.reload(t)
    for split in (True, False):
        page = _flight_page(_ROWS, split=split)
        repos = t._parse_trending(page, limit=25, since="today")
        assert len(repos) == 4, f"split={split} -> {repos}"


def test_parse_returns_empty_when_payload_shape_changes():
    """No fabrication: an unrecognised page yields [], and the entry point
    turns that into an explicit note rather than a plausible-looking list."""
    os.environ["ZARA_TRENDSHIFT"] = "1"
    import importlib
    import tools.trendshift as t
    importlib.reload(t)
    for page in ("<html><body>nothing here</body></html>",
                 '<script>self.__next_f.push([1,"not json at all"])</script>',
                 '<script>self.__next_f.push([1,"{\\"initialData\\":[}"])</script>'):
        assert t._parse_trending(page, limit=10, since="today") == []


def test_parse_trending_respects_language_filter():
    os.environ["ZARA_TRENDSHIFT"] = "1"
    import importlib
    import tools.trendshift as t
    importlib.reload(t)
    py_only = t._parse_trending(_SAMPLE_HTML, language="python",
                                     limit=10, since="today")
    assert all(r["language"].lower() == "python" for r in py_only)
    assert {r["full_name"] for r in py_only} == {"ownerA/cool-thing"}
    go_only = t._parse_trending(_SAMPLE_HTML, language="go",
                                     limit=10, since="today")
    assert {r["full_name"] for r in go_only} == {"ownerD/webtoon-bot"}


def test_parse_trending_respects_limit():
    os.environ["ZARA_TRENDSHIFT"] = "1"
    import importlib
    import tools.trendshift as t
    importlib.reload(t)
    limited = t._parse_trending(_SAMPLE_HTML, limit=2, since="today")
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
        # week → /weekly, month → /monthly, today → /.  The original
        # version asserted /trending and /trending/monthly — both 404 on
        # the real site, so this test passed while the feature was dead.
        paths = [p for _, p in svr.requests]
        assert "/weekly" in paths, paths
        assert "/monthly" in paths, paths
        assert "/" in paths, paths
        assert not any(p.startswith("/trending") for p in paths), \
            f"/trending* 404s on the real site: {paths}"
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


# ---------------------------------------------------------------------------
# live contract (opt-in: ZARA_LIVE_CONTRACT=1)
# ---------------------------------------------------------------------------
# Every test above mocks the upstream, which is exactly why the original
# module shipped green while being completely non-functional against the
# real site. These hit trendshift.io for real.

_LIVE = os.environ.get("ZARA_LIVE_CONTRACT") == "1"


def test_live_all_since_paths_return_200():
    if not _LIVE:
        print("    (skipped — set ZARA_LIVE_CONTRACT=1)")
        return
    os.environ["ZARA_TRENDSHIFT"] = "1"
    import importlib
    import tools.trendshift as t
    importlib.reload(t)
    # Go through _get, not a bare urlopen — trendshift 403s the default
    # python-urllib User-Agent, so a raw request would fail for a reason
    # that has nothing to do with the path being right.
    for since, path in t._SINCE_PATHS.items():
        body = t._get(path)
        assert "_error" not in body, (
            f"since={since!r} -> /{path} failed: {body['_error']}")
        assert body.get("_html"), f"since={since!r} -> /{path} returned no body"


def test_live_homepage_still_carries_a_parseable_payload():
    if not _LIVE:
        print("    (skipped — set ZARA_LIVE_CONTRACT=1)")
        return
    os.environ["ZARA_TRENDSHIFT"] = "1"
    import importlib
    import tools.trendshift as t
    importlib.reload(t)
    body = t._get("")
    assert "_html" in body, f"no html body: {body!r}"
    repos = t._parse_trending(body["_html"], limit=25, since="today")
    assert len(repos) >= 10, (
        f"only parsed {len(repos)} repos from the live homepage — the "
        "payload shape probably changed")
    top = repos[0]
    assert "/" in top["full_name"]
    assert top["stars"], "no star count on the #1 repo"
    assert top["description"], "no description on the #1 repo"
    # The author's footer links must never show up as trending.
    assert not any(r["full_name"].startswith("liweiyi88/") for r in repos)


def test_live_windows_disagree():
    """today/week/month must return genuinely different momentum numbers —
    if they were identical, the `since` arg would be decorative."""
    if not _LIVE:
        print("    (skipped — set ZARA_LIVE_CONTRACT=1)")
        return
    os.environ["ZARA_TRENDSHIFT"] = "1"
    import importlib
    import tools.trendshift as t
    importlib.reload(t)
    gained = {}
    for since in ("today", "month"):
        out = json.loads(t.trendshift_trending_fn(
            {"limit": 5, "since": since}, ctx=None))
        gained[since] = {r["full_name"]: r["stars_gained"]
                         for r in out.get("results", [])}
        assert gained[since], f"no results for since={since}"
    shared = set(gained["today"]) & set(gained["month"])
    if shared:
        assert any(gained["today"][k] != gained["month"][k] for k in shared), \
            "daily and monthly report identical gains — wrong page?"


if __name__ == "__main__":
    sys.exit(_run_all())
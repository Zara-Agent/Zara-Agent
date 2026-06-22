"""test_reach.py — native multi-platform reach (Agent-Reach, native).

No live network: reach._get and utils.web_utils.web_search/web_fetch are
faked so parsing + the platform routing / backup-chain logic is what's
under test.

Run:  python tests/test_reach.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import utils.reach as reach
from utils import web_utils


class FakeResp:
    def __init__(self, status=200, payload=None, text=""):
        self.status_code = status
        self._payload = payload
        self.text = text

    def json(self):
        return self._payload


def _patch_get(fn):
    reach._get = fn


def _restore():
    # reload the real _get + web backends after each test
    import importlib
    importlib.reload(reach)


# ── channel parsing ───────────────────────────────────────────────────────────
def test_hn_search_parses():
    reach._get = lambda *a, **k: FakeResp(payload={"hits": [
        {"objectID": "1", "title": "Async Rust", "url": "http://x", "points": 9,
         "num_comments": 3, "created_at": "2026-06-01T00:00:00Z"},
    ]})
    out = reach.reach_search("rust", platform="hackernews")
    assert "Async Rust" in out and "▲9" in out and "3 comments" in out
    _restore()


def test_github_search_parses():
    reach._get = lambda *a, **k: FakeResp(payload={"items": [
        {"full_name": "o/r", "html_url": "http://gh/o/r", "stargazers_count": 5,
         "language": "Python", "description": "a repo"},
    ]})
    out = reach.reach_search("voxel", platform="github")
    assert "o/r" in out and "★5" in out and "a repo" in out
    _restore()


def test_reddit_search_parses():
    rss = (
        '<feed><entry><title>Best kb</title>'
        '<link href="https://www.reddit.com/r/k/comments/1/best_kb/"/>'
        '<category term="..." label="r/k"/>'
        '<content type="html">my body text</content></entry></feed>'
    )
    reach._get = lambda *a, **k: FakeResp(text=rss)
    out = reach.reach_search("keyboard", platform="reddit")
    assert "Best kb" in out and "r/k" in out and "/comments/1/" in out
    _restore()


# ── routing / prefixes ────────────────────────────────────────────────────────
def test_query_prefix_selects_platform():
    seen = {}

    def fake_get(url, **k):
        seen["url"] = url
        return FakeResp(payload={"items": []})
    reach._get = fake_get
    # github returns nothing → should land on web fallback; assert it hit the
    # github api first (prefix routed correctly), not reddit/hn.
    web_utils.web_search = lambda q, n=5: f"WEB::{q}"
    out = reach.reach_search("gh: voxel engine")
    assert "api.github.com" in seen["url"]
    assert "site:github.com" in out and "voxel engine" in out
    _restore()


def test_empty_channel_falls_back_to_site_search():
    # reddit 403 (key-less .json blocked) → site-scoped web search
    reach._get = lambda *a, **k: FakeResp(status=403, payload={}, text="<html>")
    web_utils.web_search = lambda q, n=5: f"WEB::{q}"
    out = reach.reach_search("mechanical keyboard", platform="reddit")
    assert "site:reddit.com" in out and "channel returned nothing" in out
    _restore()


def test_web_platform_is_plain_search():
    web_utils.web_search = lambda q, n=5: f"WEB::{q}"
    out = reach.reach_search("how does RAG work", platform="web")
    assert out == "WEB::how does RAG work"
    _restore()


# ── reach_read auto-routing ───────────────────────────────────────────────────
def test_read_routes_github_by_host():
    calls = {}

    def fake_get(url, **k):
        calls["info"] = url
        return FakeResp(payload={"full_name": "o/r", "stargazers_count": 1,
                                 "language": "Py", "open_issues_count": 0,
                                 "description": "d", "topics": []})

    class FakeReq:
        @staticmethod
        def get(url, **k):
            return FakeResp(status=200, text="README BODY")
    reach._get = fake_get
    reach.requests = FakeReq
    out = reach.reach_read("https://github.com/o/r")
    assert out.startswith("[github]") and "o/r" in out and "README BODY" in out
    _restore()


def test_read_unknown_host_uses_web_fetch():
    web_utils.web_fetch = lambda url, summarize=True: f"FETCH::{url}"
    out = reach.reach_read("https://example.com/article")
    assert out == "FETCH::https://example.com/article"
    _restore()


def test_read_rejects_non_url():
    out = reach.reach_read("not a url")
    assert out.startswith("[error]")
    _restore()


# ── misc parsing ──────────────────────────────────────────────────────────────
def test_strip_tags():
    assert reach._strip_tags("<p>a &amp; b</p>") == "a & b"


def test_detect_platform():
    assert reach._detect_platform("https://www.reddit.com/r/x/1") == "reddit"
    assert reach._detect_platform("https://youtu.be/abc") == "youtube"
    assert reach._detect_platform("https://news.ycombinator.com/item?id=1") == "hackernews"
    assert reach._detect_platform("https://foo.bar/baz") == "web"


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

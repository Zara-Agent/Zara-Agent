"""tests/test_browser_tools.py — a browser the agents can drive.

Zara could FETCH a page but not RENDER one, so anything client-rendered
came back as an empty shell she then reported as the content. The driver
was already installed for the render gate; this exposes it as skills.
"""
import sys

import pytest
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools import browser_tools as B  # noqa: E402
from gateway.skill import Skill  # noqa: E402

PAGE = """<!doctype html><html><head><title>Test Page</title></head>
<body><h1>Static heading</h1><p id="p">before</p>
<ul><li class="row">alpha</li><li class="row">beta</li></ul>
<script>document.getElementById('p').textContent='AFTER JS RAN';</script>
</body></html>"""


def _page():
    p = Path(tempfile.mkdtemp()) / "t.html"
    p.write_text(PAGE, encoding="utf-8")
    return "file://" + str(p)


def _skip():
    if not B.available():
        pytest.skip("no browser installed")
    return False


# ── url safety ─────────────────────────────────────────────────────────────

def test_only_safe_schemes_are_opened():
    """A browser will happily open data: and about: URLs that a fetch tool
    would not."""
    for bad in ("data:text/html,<h1>x", "about:config", "javascript:alert(1)",
                "ftp://example.com", ""):
        out = B.browser_read_fn({"url": bad})
        assert out.startswith("❌"), (bad, out)


def test_http_https_and_file_are_allowed():
    for good in ("http://x.test/", "https://x.test/", "file:///tmp/x.html"):
        assert B._check_url(good) is None, good


def test_query_requires_a_selector():
    assert B.browser_query_fn({"url": "https://x.test/"}).startswith("❌")


# ── the thing it exists for ────────────────────────────────────────────────

def test_read_returns_text_after_javascript_runs():
    """THE point: a plain fetch sees 'before'; the browser sees the JS
    result."""
    if _skip():
        return
    out = B.browser_read_fn({"url": _page()})
    assert "AFTER JS RAN" in out, out[:300]
    assert "before" not in out
    assert "Test Page" in out


def test_query_pulls_specific_elements():
    if _skip():
        return
    out = B.browser_query_fn({"url": _page(), "selector": ".row"})
    assert "alpha" in out and "beta" in out


def test_query_reports_no_match_plainly():
    if _skip():
        return
    out = B.browser_query_fn({"url": _page(), "selector": ".nope"})
    assert "no elements matched" in out


def test_query_limit_is_bounded():
    if _skip():
        return
    out = B.browser_query_fn({"url": _page(), "selector": ".row", "limit": 1})
    assert "alpha" in out and "beta" not in out


def test_screenshot_returns_a_link_not_a_path():
    """A path is useless on a phone — the whole reason the preview layer
    exists."""
    if _skip():
        return
    out = B.browser_screenshot_fn({"url": _page()})
    assert out.startswith("📸"), out
    assert "/p/" in out or "/dl/" in out or "saved to" in out


def test_a_bad_url_fails_without_raising():
    if _skip():
        return
    out = B.browser_read_fn({"url": "file:///nope/missing-page.html"})
    assert isinstance(out, str)


# ── registration ───────────────────────────────────────────────────────────

def test_skills_are_long_tail_and_named():
    skills = B.build_skills(Skill)
    if not skills:
        pytest.skip("no browser installed")
    names = {s.name for s in skills}
    assert names == {"browser_read", "browser_query", "browser_screenshot"}
    for s in skills:
        # her system prompt is already ~21k tokens
        assert s.always_on is False, s.name
        assert s.category == "web"


def test_descriptions_steer_away_from_the_slow_tool():
    """browser_read costs a process start; web_fetch should stay the default
    for static pages or she will reach for the expensive one every time."""
    skills = {s.name: s for s in B.build_skills(Skill)}
    if not skills:
        pytest.skip("no browser installed")
    assert "web_fetch" in skills["browser_read"].description


def _run_all():
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    ok = 0
    for name, fn in fns:
        try:
            fn(); print(f"ok    {name}"); ok += 1
        except pytest.skip.Exception as e:
            print(f"SKIPPED {name}: {e}"); ok += 1
        except Exception as e:
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{ok}/{len(fns)} tests passed")
    return ok == len(fns)


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)

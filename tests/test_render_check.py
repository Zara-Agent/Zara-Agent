"""tests/test_render_check.py — the gate that can see a blank page.

Rhea shipped a portfolio, called it a success, and every check she ran
passed: well-formed markup, balanced tags, no external refs. The page was
completely blank — her IntersectionObserver was wired to an empty NodeList
before the class that hides content was added, so nothing was ever
revealed. Structural checks cannot see that. Only a browser can.

Two earlier approaches are recorded in the module docstring because both
LOOK like they work: chromium is a broken launcher here, and
firefox --screenshot passes the blank build outright (measured: 1094
colours, 4.46% ink) because it does not wait for the JS to settle.
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import render_check as R  # noqa: E402

FILLER = "<p>" + ("content here. " * 30) + "</p>"

VISIBLE = f"<!doctype html><html><body><section>{FILLER}</section></body></html>"

# The exact shape of the bug: JS hides everything and never reveals it.
BLANK = f"""<!doctype html><html><head><style>
.fade-in{{opacity:0}}</style></head><body>
<section>{FILLER}</section><section>{FILLER}</section>
<script>
document.addEventListener('DOMContentLoaded',function(){{
  var faders=document.querySelectorAll('.fade-in');       // matches NOTHING yet
  var io=new IntersectionObserver(function(es){{
    es.forEach(e=>{{if(e.isIntersecting)e.target.classList.add('visible');}});}});
  faders.forEach(f=>io.observe(f));                        // observes an empty list
  document.querySelectorAll('section').forEach(s=>s.classList.add('fade-in'));
}});
</script></body></html>"""


def _page(html):
    p = Path(tempfile.mkdtemp()) / "index.html"
    p.write_text(html, encoding="utf-8")
    return p


def _skip_if_no_driver():
    if not R.available():
        print("      (no firefox/geckodriver — inconclusive path only)")
        return True
    return False


# ── the regression ─────────────────────────────────────────────────────────

def test_catches_a_page_hidden_by_its_own_js():
    """THE bug. Structurally perfect, visually empty."""
    if _skip_if_no_driver():
        return
    v = R.check(_page(BLANK))
    assert v["conclusive"] is True
    assert v["ok"] is False, v["reason"]
    assert "hidden" in v["reason"] or "BLANK" in v["reason"]


def test_passes_a_page_that_actually_renders():
    if _skip_if_no_driver():
        return
    v = R.check(_page(VISIBLE))
    assert v["conclusive"] is True and v["ok"] is True, v["reason"]


def test_scroll_reveal_is_not_punished():
    """A legitimate reveal-on-scroll design must pass — the check scrolls
    first, so only content still hidden afterwards counts against it."""
    if _skip_if_no_driver():
        return
    html = BLANK.replace(
        "faders.forEach(f=>io.observe(f));",
        "document.querySelectorAll('section').forEach(s=>s.classList.add('fade-in'));"
        "document.querySelectorAll('.fade-in').forEach(f=>io.observe(f));")
    html = html.replace(".fade-in{opacity:0}",
                        ".fade-in{opacity:0}.fade-in.visible{opacity:1}")
    v = R.check(_page(html))
    assert v["ok"] is True, v["reason"]


# ── it must never block on its own failure ─────────────────────────────────

def test_missing_file_is_inconclusive_not_a_failure():
    v = R.check(Path("/nope/gone.html"))
    assert v["ok"] is True and v["conclusive"] is False


def test_unavailable_driver_is_inconclusive_not_a_failure(monkeypatch=None):
    """An inconclusive check must never accuse the coder."""
    orig = R.available
    R.available = lambda: False
    try:
        v = R.check(_page(VISIBLE))
        assert v["ok"] is True and v["conclusive"] is False
    finally:
        R.available = orig


def test_tiny_page_is_not_judged():
    if _skip_if_no_driver():
        return
    v = R.check(_page("<!doctype html><html><body><p>hi</p></body></html>"))
    assert v["ok"] is True


def test_describe_is_one_line():
    line = R.describe({"path": "/x/index.html", "ok": False, "reason": "blank"})
    assert line.startswith("[render FAIL]") and "\n" not in line


def test_thresholds_are_sane():
    assert 0 < R.MIN_VISIBLE_RATIO < 1
    assert R.MIN_TEXT_CHARS > 0


def _run_all():
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    ok = 0
    for name, fn in fns:
        try:
            fn(); print(f"ok    {name}"); ok += 1
        except Exception as e:
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{ok}/{len(fns)} tests passed")
    return ok == len(fns)


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)

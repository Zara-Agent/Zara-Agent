"""tests/test_artifact_checks.py — the harness verifies, not the model.

Rhea was told, in the brief, to paste the output of four named checks. She
replied "All verification checks pass" and pasted nothing. The 2026-08-18
brief had already said "do not claim a fix you have not run", and the next
reply asserted anyway — prompt text is the weakest layer in the stack, so
the checks moved into the harness where a claim cannot skip them.
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.artifact_checks import check_file, check_files, report_block  # noqa: E402


def _html(body, name="index.html"):
    p = Path(tempfile.mkdtemp()) / name
    p.write_text(body, encoding="utf-8")
    return p


def _by(results, name):
    return next(r for r in results if r["name"] == name)


GOOD = ('<!doctype html><html><body><div class="a"><span class="b">hi</span>'
        '</div>' + "<p>text</p>" * 60 + '</body></html>')


# ── the regression that shipped twice ──────────────────────────────────────

def test_catches_the_missing_closing_quote():
    """`class="tech-tag>` shipped twice and every lenient HTML parser called
    the file fine. It silently nests elements and drops styling."""
    bad = GOOD.replace('class="b"', 'class="b')
    r = _by(check_file(_html(bad)), "malformed-attr")
    assert r["ok"] is False and "closing quote" in r["detail"]


def test_clean_file_passes_malformed_attr():
    assert _by(check_file(_html(GOOD)), "malformed-attr")["ok"] is True


def test_catches_unbalanced_tags():
    r = _by(check_file(_html(GOOD + "<div>")), "tag-balance")
    assert r["ok"] is False and "div" in r["detail"]


def test_reports_external_refs():
    r = _by(check_file(_html(GOOD.replace("<body>",
            '<body><script src="https://cdn.example.com/x.js"></script>'))),
            "external-refs")
    assert "cdn.example.com" in r["detail"]


def test_flags_an_empty_artifact():
    assert _by(check_file(_html("<html></html>")), "non-empty")["ok"] is False


# ── scope ──────────────────────────────────────────────────────────────────

def test_only_markup_files_are_checked():
    for name in ("script.py", "data.csv", "notes.md", "bundle.zip"):
        assert check_file(_html(GOOD, name)) == []


def test_missing_file_is_safe():
    assert check_file(Path("/nope/gone.html")) == []


def test_unreadable_file_does_not_raise():
    p = Path(tempfile.mkdtemp()) / "x.html"
    p.write_bytes(b"\xff\xfe\x00broken")
    assert isinstance(check_file(p), list)


# ── the report ─────────────────────────────────────────────────────────────

def test_report_is_empty_when_nothing_applies():
    assert report_block([_html(GOOD, "thing.py")]) == ""
    assert report_block([]) == ""


def test_report_marks_failure_loudly():
    bad = GOOD.replace('class="b"', 'class="b')
    text = report_block([_html(bad)])
    assert "FAILED" in text and "[FAIL]" in text


def test_report_attributes_itself_to_the_harness():
    """The whole point is that this is OUR output, not the agent's."""
    text = report_block([_html(GOOD)])
    assert "not by the agent" in text


def test_failed_count_is_accurate():
    bad = GOOD.replace('class="b"', 'class="b') + "<div>"
    res = check_files([_html(bad)])
    assert res["checked"] == 1 and res["failed"] == 2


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

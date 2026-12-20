"""Tests for save_report pre-save validation (gateway module-level helpers).

Run from the project root:  python3 tests/test_save_report_validation.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import re
import sys

from gateway.gateway import (
    validate_report_title,
    validate_report_body,
    prepare_report_body,
    _meaningful_chars,
)


def test_title_empty_is_refused():
    title, err = validate_report_title("")
    assert title == ""
    assert err == "report title is empty; provide a non-empty title"


def test_title_only_whitespace_is_refused():
    title, err = validate_report_title("   \t\n")
    assert title == ""
    assert err is not None


def test_title_valid_passes():
    title, err = validate_report_title("Daily Defence Brief — 2026-12-18")
    assert title == "Daily Defence Brief — 2026-12-18"
    assert err is None


def test_title_over_120_is_truncated():
    long_title = "A " * 70  # 140 chars
    title, err = validate_report_title(long_title)
    assert len(title) <= 120
    assert err is None


def test_body_empty_is_refused():
    body, err = validate_report_body("")
    assert body == ""
    assert err is not None


def test_body_too_short_is_refused():
    body, err = validate_report_body("hi there")
    assert body == ""
    assert err is not None and "50 meaningful characters" in err


def test_body_valid_passes():
    body = "# Daily Defence Brief\n\n## Top Headlines\n- Item one about defence news\n- Item two about ISRO\n\n## Tech\n- DRDO update\n"
    body_out, err = validate_report_body(body)
    assert err is None
    assert body_out == body


def test_body_oversize_truncated():
    body = "x" * 60000
    body_out, err = validate_report_body(body)
    assert err is None
    assert len(body_out) == 4000


def test_unclosed_fence_closed():
    body = "some text\n```python\nprint('hi')\n"
    out = prepare_report_body(body)
    assert out.count("```") % 2 == 0


def test_unbalanced_opening_brackets_closed():
    body = "see [link and [another"
    out = prepare_report_body(body)
    assert out.count("[") == out.count("]")


def test_stray_closing_brackets_removed():
    body = "link] here] and ]more"
    out = prepare_report_body(body)
    assert out.count("[") == out.count("]")


def test_body_truncated_to_4000_at_line_boundary():
    body = ("line number %d\n" % i for i in range(1))
    body = "line %d\n" * 3000
    out = prepare_report_body(body)
    assert len(out) <= 4000
    assert out.endswith("...")


def test_meaningful_chars_strips_markdown():
    text = "# Hello **world** [link](x) `code`"
    cleaned = _meaningful_chars(text)
    # Only alphanumeric chars remain
    assert cleaned.isalnum() or cleaned == ""


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = failed = 0
    for t in tests:
        try:
            t()
            passed += 1
            print(f"PASS {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e}")
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)

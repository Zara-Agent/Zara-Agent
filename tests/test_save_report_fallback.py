"""Test save_report_fn fallback to save_to_inbox (Notion)."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.autonomy import save_report


def test_save_report_fallback_not_needed_for_valid_report():
    """Valid report should save to vault, not fall back."""
    tmp = Path(tempfile.mkdtemp())
    import core.autonomy as autonomy
    autonomy._REPORTS_DIR = tmp / "Zara"

    # A normal report with no extras (chat context) saves fine
    result = autonomy.save_report("Test", "Valid content", {})
    assert result.startswith("saved to vault"), f"Expected saved, got {result}"
    print("PASS: valid report saves to vault")


def test_save_report_refused_no_tools():
    """Report with no tools_ok should be refused."""
    tmp = Path(tempfile.mkdtemp())
    import core.autonomy as autonomy
    autonomy._REPORTS_DIR = tmp / "Zara"

    result = autonomy.save_report("Test", "Content", {"tool_allowlist": frozenset()})
    assert result.startswith("[refused]"), f"Expected refused, got {result}"
    print("PASS: refused when no tools_ok")


def test_save_report_advice_only_saves():
    """Advice-only reports should save without evidence check."""
    tmp = Path(tempfile.mkdtemp())
    import core.autonomy as autonomy
    autonomy._REPORTS_DIR = tmp / "Zara"

    result = autonomy.save_report("Advice", "Content with enough length to pass the minimum body requirement", {"tool_allowlist": frozenset(), "advice_only": True})
    assert result.startswith("saved"), f"Expected saved, got {result}"
    print("PASS: advice_only saves without evidence")


def test_save_report_refused_must_contain():
    """Report missing required must_contain items should be refused."""
    tmp = Path(tempfile.mkdtemp())
    import core.autonomy as autonomy
    autonomy._REPORTS_DIR = tmp / "Zara"

    result = autonomy.save_report("Test", "Content with enough length to pass the minimum body requirement", {
        "tool_allowlist": frozenset(),
        "tools_ok": True,
        "must_contain": ["99999"]
    })
    assert result.startswith("[refused]"), f"Expected refused, got {result}"
    assert "99999" in result
    print("PASS: refused for missing must_contain")


def test_save_report_large_body_truncated():
    """Large body should be truncated and saved."""
    tmp = Path(tempfile.mkdtemp())
    import core.autonomy as autonomy
    autonomy._REPORTS_DIR = tmp / "Zara"

    result = autonomy.save_report("Large", "x" * 5000, {"tool_allowlist": frozenset(), "advice_only": True})
    assert result.startswith("saved"), f"Expected saved, got {result}"
    # Check file was written and content is truncated
    files = list((tmp / "Zara").glob("*.md"))
    content = files[0].read_text()
    assert len(content) <= 4500, f"File too large: {len(content)} chars"
    assert "..." in content
    print("PASS: large body truncated and saved")


def _run_all():
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
            except Exception as e:
                fails += 1
                print(f"FAIL {name}: {e!r}")
    print(f"\n{'ALL GREEN' if fails == 0 else f'{fails} FAILURES'}")
    return fails


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
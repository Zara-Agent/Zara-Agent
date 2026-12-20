"""Test markdown truncation and validation in core.autonomy."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.autonomy import _truncate_and_validate_markdown, save_report


def test_truncation():
    """Body longer than 4KB should be truncated with ellipsis."""
    body = "x" * 5000
    result = _truncate_and_validate_markdown(body)
    assert len(result) <= 4096, f"Expected <= 4096, got {len(result)}"
    assert result.endswith("\n..."), f"Expected ellipsis at end, got {result[-10:]}"
    print("PASS test_truncation")


def test_fence_closing():
    """Unclosed code fences should be closed."""
    body = "test\n```python\ncode\n"
    result = _truncate_and_validate_markdown(body)
    assert result.count("```") == 2, f"Expected 2 fences, got {result.count('```')}"
    print("PASS test_fence_closing")


def test_normal_body_unchanged():
    """Normal body should pass through unchanged."""
    body = "normal body"
    result = _truncate_and_validate_markdown(body)
    assert result == "normal body", f"Expected unchanged, got {result}"
    print("PASS test_normal_body_unchanged")


def test_save_report_large_body():
    """save_report should handle large body by truncating."""
    tmp = Path(tempfile.mkdtemp())
    import core.autonomy as autonomy
    autonomy._REPORTS_DIR = tmp / "Zara"
    result = autonomy.save_report("Large", "x" * 5000)
    assert result.startswith("saved to vault"), f"Expected saved, got {result}"
    print("PASS test_save_report_large_body")


def test_save_report_unclosed_fence():
    """save_report should close unclosed fences."""
    tmp = Path(tempfile.mkdtemp())
    import core.autonomy as autonomy
    autonomy._REPORTS_DIR = tmp / "Zara"
    result = autonomy.save_report("Fence", "test\n```python\ncode\n")
    assert result.startswith("saved to vault"), f"Expected saved, got {result}"
    # Verify the written file has closed fence
    files = list((tmp / "Zara").glob("*.md"))
    content = files[0].read_text()
    assert content.count("```") == 2, f"Expected 2 fences in file, got {content.count('```')}"
    print("PASS test_save_report_unclosed_fence")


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
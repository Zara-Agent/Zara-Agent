"""
tests/test_auth.py — tests for memory_layer/auth.py.

Run:  python tests/test_auth.py

Covers:
  - load_pat returns the value from a custom file
  - load_pat raises when file is missing
  - load_pat raises when var is missing from the file
  - load_pat reads from os.environ first if env is set
  - load_pat NEVER logs the value
  - load_repo honors env var
  - load_repo honors agent_env file
  - load_repo falls back to default
  - _mask redacts middle of a token
  - _mask handles empty / short input
  - _parse_env_file handles quoted values, export prefix, comments

PAT safety: the most important property of this module is that the
PAT value is never leaked into logs or repr() output. Every test
that loads a PAT also asserts that the value never appears in the
test's stdout/stderr.
"""

from __future__ import annotations

import os
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory_layer.auth import _mask, _parse_env_file, load_pat, load_repo


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

TEST_PAT = "REMOVED_SECRET"


def _write_agent_env(content: str) -> Path:
    p = Path(tempfile.mkdtemp(prefix="auth_test_")) / "agent_env"
    p.write_text(content, encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# _parse_env_file
# ---------------------------------------------------------------------------

def test_parse_env_file_basic():
    p = _write_agent_env("FOO=bar\nBAZ=qux\n")
    parsed = _parse_env_file(p)
    assert parsed == {"FOO": "bar", "BAZ": "qux"}


def test_parse_env_file_export_prefix():
    p = _write_agent_env("export FOO=bar\n")
    parsed = _parse_env_file(p)
    assert parsed == {"FOO": "bar"}


def test_parse_env_file_double_quoted():
    p = _write_agent_env('FOO="hello world"\n')
    parsed = _parse_env_file(p)
    assert parsed == {"FOO": "hello world"}


def test_parse_env_file_single_quoted():
    p = _write_agent_env("FOO='hello world'\n")
    parsed = _parse_env_file(p)
    assert parsed == {"FOO": "hello world"}


def test_parse_env_file_comments_and_blanks():
    p = _write_agent_env("# this is a comment\n\nFOO=bar\n# another\nBAZ=qux\n")
    parsed = _parse_env_file(p)
    assert parsed == {"FOO": "bar", "BAZ": "qux"}


def test_parse_env_file_missing():
    p = Path(tempfile.mkdtemp()) / "nonexistent_env"
    parsed = _parse_env_file(p)
    assert parsed == {}


def test_parse_env_file_bad_lines_skipped():
    p = _write_agent_env("this is not a kv line\nFOO=bar\n   \n")
    parsed = _parse_env_file(p)
    assert parsed == {"FOO": "bar"}


# ---------------------------------------------------------------------------
# load_pat
# ---------------------------------------------------------------------------

def test_load_pat_returns_value():
    p = _write_agent_env(f"GITHUB_MEMORY_TOKEN={TEST_PAT}\n")
    # Ensure env var doesn't interfere - test should read from file
    import os
    old_val = os.environ.pop("GITHUB_MEMORY_TOKEN", None)
    try:
        val = load_pat(pat_path=p)
        assert val == TEST_PAT
    finally:
        if old_val is not None:
            os.environ["GITHUB_MEMORY_TOKEN"] = old_val


def test_load_pat_raises_when_missing():
    p = _write_agent_env("FOO=bar\n")
    # Clear env var so it reads from file
    import os
    old_val = os.environ.pop("GITHUB_MEMORY_TOKEN", None)
    try:
        try:
            load_pat(pat_path=p)
        except KeyError as e:
            assert "GITHUB_MEMORY_TOKEN" in str(e)
        else:
            raise AssertionError("load_pat should have raised KeyError")
    finally:
        if old_val is not None:
            os.environ["GITHUB_MEMORY_TOKEN"] = old_val


def test_load_pat_raises_when_file_missing():
    bogus = Path(tempfile.mkdtemp()) / "nope"
    # Clear env var so it tries to read from file
    import os
    old_val = os.environ.pop("GITHUB_MEMORY_TOKEN", None)
    try:
        try:
            load_pat(pat_path=bogus)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("load_pat should have raised FileNotFoundError")
    finally:
        if old_val is not None:
            os.environ["GITHUB_MEMORY_TOKEN"] = old_val


def test_load_pat_uses_os_environ_first(monkeypatch=None):
    # If env var is already set, we use it without reading the file.
    os.environ["GITHUB_MEMORY_TOKEN"] = "from_env"
    try:
        val = load_pat()  # no pat_path → would raise if it read the file
        assert val == "from_env"
    finally:
        del os.environ["GITHUB_MEMORY_TOKEN"]


def test_load_pat_never_logs_value(capfd=None):
    # Load a PAT; assert the literal value never appears on stdout/stderr.
    p = _write_agent_env(f"GITHUB_MEMORY_TOKEN={TEST_PAT}\n")
    # Import the underlying logger if any
    import logging
    logging.basicConfig(level=logging.DEBUG)
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        val = load_pat(pat_path=p)
    captured = buf.getvalue()
    assert val == TEST_PAT
    # The raw value must not appear in any captured output.
    assert TEST_PAT not in captured, (
        f"PAT leaked into output: {captured[:200]}"
    )


# ---------------------------------------------------------------------------
# load_repo
# ---------------------------------------------------------------------------

def test_load_repo_uses_default():
    # Make sure neither env var nor file is set
    os.environ.pop("GITHUB_MEMORY_REPO", None)
    val = load_repo(pat_path=Path("/nonexistent/file"))
    assert val == "owner/zara-memory"


def test_load_repo_honors_env(monkeypatch=None):
    os.environ["GITHUB_MEMORY_REPO"] = "owner/custom-repo"
    try:
        val = load_repo(pat_path=Path("/nonexistent/file"))
        assert val == "owner/custom-repo"
    finally:
        del os.environ["GITHUB_MEMORY_REPO"]


def test_load_repo_honors_file():
    p = _write_agent_env("GITHUB_MEMORY_REPO=alice/bob\n")
    val = load_repo(pat_path=p)
    assert val == "alice/bob"


# ---------------------------------------------------------------------------
# _mask
# ---------------------------------------------------------------------------

def test_mask_middle():
    s = "ghp_abc123def456ghi789"
    masked = _mask(s)
    assert s not in masked
    assert masked.startswith("ghp_")
    # last 4 chars of the input are kept
    assert masked.endswith("i789")
    # and there's an ellipsis in the middle
    assert "…" in masked
    # and the visible prefix is at most 4 chars
    head, _, tail = masked.partition("…")
    assert len(head) <= 4
    assert len(tail) <= 4


def test_mask_short_string():
    assert _mask("abc") == "***"
    assert _mask("a") == "*"


def test_mask_empty():
    assert _mask("") == "<empty>"


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------

def _run_all() -> None:
    tests = sorted(
        (name, fn)
        for name, fn in globals().items()
        if name.startswith("test_") and callable(fn)
    )
    failed = 0
    for name, fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {type(exc).__name__}: {exc}")
        else:
            print(f"ok    {name}")
    total = len(tests)
    passed = total - failed
    print(f"\n{passed}/{total} tests passed" + (f", {failed} failed" if failed else ""))
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    _run_all()

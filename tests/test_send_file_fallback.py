"""Tests for the bare-basename fallback in tool_send_file.

When the LLM calls ``send_file(file_path="system_prompt.py")`` with
just a bare basename, the tool would normally fail with
"File not found" because cwd is the project root.  The fallback
searches first-level subdirs for the basename and picks the first
match.  These tests exercise that fallback path without needing a
real Telethon client — we mock the client and check what file
path gets passed to ``client.send_file``.
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class _FakeSentMessage:
    def __init__(self, msg_id: int) -> None:
        self.id = msg_id


class _FakeClient:
    """Records send_file calls; no real network."""

    def __init__(self) -> None:
        self.sent: list[str] = []

    async def send_file(self, entity, file, **kwargs):
        # ``file`` is a str (the resolved path)
        self.sent.append(str(file))
        return _FakeSentMessage(len(self.sent))


def test_send_file_bare_basename_only_in_subdir_found():
    """A bare basename that exists only in a subdir (not in cwd) is
    resolved to the subdir.  This is the production failure mode:
    LLM asks for ``system_prompt.py`` after find_files showed
    it at ``core/system_prompt.py``."""
    from tools.telegram_tools import tool_send_file

    with tempfile.TemporaryDirectory() as tmp:
        old_cwd = os.getcwd()
        try:
            os.chdir(tmp)
            # core/ has the file, project root does NOT.
            (Path(tmp) / "core").mkdir()
            (Path(tmp) / "core" / "system_prompt.py").write_text("x")
            client = _FakeClient()
            params = {"target": "me", "file_path": "system_prompt.py"}
            result = asyncio.run(tool_send_file(client, params))
            assert result["status"] == "ok", f"got {result!r}"
            assert client.sent == [str(Path(tmp) / "core" / "system_prompt.py")], (
                f"got {client.sent!r}"
            )
        finally:
            os.chdir(old_cwd)


def test_send_file_bare_basename_in_root_no_fallback():
    """If the bare path resolves directly in cwd, no fallback is
    needed — the tool sends the local file as-is.  This is the
    happy path that doesn't exercise the fallback, but documents
    that the fallback doesn't break the simple case."""
    from tools.telegram_tools import tool_send_file

    with tempfile.TemporaryDirectory() as tmp:
        old_cwd = os.getcwd()
        try:
            os.chdir(tmp)
            (Path(tmp) / "README.md").write_text("x")
            client = _FakeClient()
            params = {"target": "me", "file_path": "README.md"}
            result = asyncio.run(tool_send_file(client, params))
            assert result["status"] == "ok", f"got {result!r}"
            # Sent as a relative path because the tool was given a
            # relative path that exists.
            assert client.sent == ["README.md"], f"got {client.sent!r}"
        finally:
            os.chdir(old_cwd)


def test_send_file_bare_basename_not_found_errors():
    """A bare basename that doesn't exist anywhere returns the
    'File not found' error dict, not a crash."""
    from tools.telegram_tools import tool_send_file

    with tempfile.TemporaryDirectory() as tmp:
        old_cwd = os.getcwd()
        try:
            os.chdir(tmp)
            (Path(tmp) / "core").mkdir()
            # A name guaranteed not to exist anywhere on the box (the
            # resolver now also searches ~/zara_downloads, Downloads, etc.,
            # so a real filename like 'system_prompt.py' could be found).
            client = _FakeClient()
            params = {"target": "me", "file_path": "zzz_no_such_file_9f3a1c.xyz"}
            result = asyncio.run(tool_send_file(client, params))
            assert result["status"] == "error"
            assert "not found" in result["message"].lower()
            assert client.sent == []
        finally:
            os.chdir(old_cwd)


def test_send_file_absolute_path_passes_through():
    """An absolute path that exists is sent as-is, no fallback needed."""
    from tools.telegram_tools import tool_send_file

    with tempfile.TemporaryDirectory() as tmp:
        old_cwd = os.getcwd()
        try:
            os.chdir(tmp)
            f = Path(tmp) / "elsewhere" / "data.py"
            f.parent.mkdir()
            f.write_text("x")
            client = _FakeClient()
            params = {"target": "me", "file_path": str(f)}
            result = asyncio.run(tool_send_file(client, params))
            assert result["status"] == "ok", f"got {result!r}"
            assert client.sent == [str(f)]
        finally:
            os.chdir(old_cwd)


def test_send_file_relative_with_slash_passes_through():
    """A relative path WITH a slash is not subject to the fallback —
    the tool would still try it as a relative path, and the file
    not found error returns as before.  The fallback only fires for
    bare basenames (no slashes, no ~, not absolute)."""
    from tools.telegram_tools import tool_send_file

    with tempfile.TemporaryDirectory() as tmp:
        old_cwd = os.getcwd()
        try:
            os.chdir(tmp)
            (Path(tmp) / "core").mkdir()
            (Path(tmp) / "core" / "x.py").write_text("x")
            client = _FakeClient()
            params = {"target": "me", "file_path": "core/nonexistent.py"}
            result = asyncio.run(tool_send_file(client, params))
            assert result["status"] == "error"
            assert "File not found" in result["message"]
        finally:
            os.chdir(old_cwd)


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
        except Exception as exc:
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

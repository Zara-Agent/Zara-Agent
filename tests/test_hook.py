"""
tests/test_hook.py — integration tests for the pre-commit hook.

Run:  python tests/test_hook.py

Covers:
  - hook blocks when PII is in the commit message
  - hook blocks when PII is in a staged file
  - hook allows a clean commit and writes an audit row
  - hook writes an audit row even when blocking (for postmortem)
  - binary files don't get scanned (decoded as utf-8 with errors=ignore)
  - [agent] prefix → actor=agent
  - [cron] prefix → actor=cron
  - no prefix → actor=operator
  - bad scan (import error) doesn't block legitimate commits

We test the hook by invoking it as a subprocess inside a fresh
``git init`` repo. The hook reads stdin from git; for our tests we
mimic git by passing the commit-msg file as $1 and staging files
ourselves.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# the project's root — the hook will be told to add this to PYTHONPATH
# so it can find the memory_layer package (the test repo is in a
# tempdir, so the hook's auto-detect won't find it).
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)

from memory_layer.audit import read_recent_audits


HOOK_SRC = Path(__file__).resolve().parent.parent / "memory_layer" / "hooks" / "pre-commit"


def _make_repo(tmp: Path) -> tuple[Path, Path]:
    """Init a fresh git repo in tmp, install the hook, return (repo, audit)."""
    repo = tmp / "repo"
    repo.mkdir()
    # git init + identity
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@x.com"],
                   check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"],
                   check=True)
    # install the hook
    hooks_dir = repo / ".git" / "hooks"
    hooks_dir.mkdir(parents=True, exist_ok=True)
    dst = hooks_dir / "pre-commit"
    dst.write_text(HOOK_SRC.read_text(encoding="utf-8"), encoding="utf-8")
    os.chmod(dst, 0o755)
    # audit path
    audit = repo / ".memory" / "agent_commits.jsonl"
    return repo, audit


def _write_msg(repo: Path, content: str) -> Path:
    """Write a commit-msg file mimicking git's $1."""
    path = repo / "msg.txt"
    path.write_text(content, encoding="utf-8")
    return path


def _stage(repo: Path, rel_path: str, content: str) -> None:
    """Write a file and `git add` it."""
    p = repo / rel_path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", rel_path], check=True)


def _run_hook(repo: Path, msg: str) -> tuple[int, str, str]:
    """Run the pre-commit hook in ``repo`` with ``msg`` as the commit
    message. Returns (returncode, stdout, stderr)."""
    msg_file = _write_msg(repo, msg)
    # we cd into the repo so the hook's ``git rev-parse --show-toplevel``
    # resolves correctly
    result = subprocess.run(
        ["bash", str(repo / ".git" / "hooks" / "pre-commit"), str(msg_file)],
        cwd=str(repo),
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "ZARA_AUDIT_PATH": str(repo / ".memory" / "agent_commits.jsonl"),
            # point the hook at the real memory_layer package
            "ZARA_PYTHONPATH": PROJECT_ROOT,
        },
    )
    return result.returncode, result.stdout, result.stderr


# ---------------------------------------------------------------------------
# blocking
# ---------------------------------------------------------------------------

def test_hook_blocks_email_in_commit_message():
    with tempfile.TemporaryDirectory() as d:
        repo, _audit = _make_repo(Path(d))
        _stage(repo, "data/2026-06-04.md", "clean content\n")
        rc, _out, err = _run_hook(repo, "ping me at owner@example.com please")
        assert rc != 0, f"hook should have blocked, got rc={rc}"
        assert "PII detected" in err or "PII" in err


def test_hook_blocks_phone_in_staged_file():
    with tempfile.TemporaryDirectory() as d:
        repo, _audit = _make_repo(Path(d))
        _stage(repo, "data/2026-06-04.md",
               "## 14:00 — user\n> call me at 415-555-1234\n")
        rc, _out, err = _run_hook(repo, "[agent] archive 2026-06-04")
        assert rc != 0
        assert "PII" in err


def test_hook_allows_generic_name():
    # Generic first-name detection was REMOVED from pii.py (a static name
    # list false-positived on ordinary words). Policy now: PII = email/phone
    # + names the operator lists EXPLICITLY (extra_blocked_names). The hook
    # scans with no extra names, so a bare generic name must NOT block.
    with tempfile.TemporaryDirectory() as d:
        repo, _audit = _make_repo(Path(d))
        _stage(repo, "data/2026-06-04.md",
               "## 14:00 — user\n> John said the deploy is on track\n")
        rc, _out, err = _run_hook(repo, "[agent] archive 2026-06-04")
        assert rc == 0, f"generic name should not block, got rc={rc}, err={err}"


# ---------------------------------------------------------------------------
# allowing
# ---------------------------------------------------------------------------

def test_hook_allows_clean_commit():
    with tempfile.TemporaryDirectory() as d:
        repo, audit = _make_repo(Path(d))
        _stage(repo, "data/2026-06-04.md",
               "## 14:00 — user\n> the deploy is on track\n")
        rc, _out, err = _run_hook(repo, "[agent] archive 2026-06-04")
        assert rc == 0, f"hook should have allowed, got rc={rc}, err={err}"
        # audit row written
        assert audit.exists()
        rows = read_recent_audits(audit)
        assert len(rows) == 1
        assert rows[0].pii_clean is True


def test_hook_allows_owner_name():
    # owner is on the allow-list
    with tempfile.TemporaryDirectory() as d:
        repo, _audit = _make_repo(Path(d))
        _stage(repo, "data/2026-06-04.md",
               "## 14:00 — user\n> Owner said the deploy is on track\n")
        rc, _out, err = _run_hook(repo, "[agent] archive 2026-06-04")
        assert rc == 0, f"err={err}"


# ---------------------------------------------------------------------------
# audit row on block
# ---------------------------------------------------------------------------

def test_hook_writes_audit_row_on_block():
    with tempfile.TemporaryDirectory() as d:
        repo, audit = _make_repo(Path(d))
        _stage(repo, "data/2026-06-04.md",
               "## 14:00 — user\n> contact alice@x.com\n")
        rc, _out, _err = _run_hook(repo, "fix the thing")
        assert rc != 0
        # audit row still present (postmortem)
        assert audit.exists()
        rows = read_recent_audits(audit)
        assert len(rows) == 1
        assert rows[0].pii_clean is False
        assert len(rows[0].pii_spans) >= 1


# ---------------------------------------------------------------------------
# binary files
# ---------------------------------------------------------------------------

def test_hook_skips_binary_files():
    # binary files can't be decoded as utf-8 cleanly. The hook uses
    # git diff --cached with -U0 which handles binary as a no-op (the
    # diff for a binary file is just "Binary files differ" with no
    # +/- lines). So PII in a binary file shouldn't trigger.
    with tempfile.TemporaryDirectory() as d:
        repo, audit = _make_repo(Path(d))
        # write a binary file that LOOKS like PII when decoded as latin-1
        binary = bytes([0xFF, 0xFE]) + b"call 415-555-1234\n" + bytes([0x00, 0x01])
        (repo / "image.bin").write_bytes(binary)
        subprocess.run(["git", "-C", str(repo), "add", "image.bin"], check=True)
        rc, _out, err = _run_hook(repo, "[agent] archive image")
        # binary file should not block (its diff has no +/- lines)
        assert rc == 0, f"binary file blocked: {err}"


# ---------------------------------------------------------------------------
# actor detection
# ---------------------------------------------------------------------------

def test_hook_actor_agent_from_prefix():
    with tempfile.TemporaryDirectory() as d:
        repo, audit = _make_repo(Path(d))
        _stage(repo, "data/2026-06-04.md", "clean content\n")
        rc, _, _ = _run_hook(repo, "[agent] archive 2026-06-04")
        assert rc == 0
        rows = read_recent_audits(audit)
        assert rows[0].actor == "agent"


def test_hook_actor_cron_from_prefix():
    with tempfile.TemporaryDirectory() as d:
        repo, audit = _make_repo(Path(d))
        _stage(repo, "data/2026-06-04.md", "clean content\n")
        rc, _, _ = _run_hook(repo, "[cron] nightly maintenance")
        assert rc == 0
        rows = read_recent_audits(audit)
        assert rows[0].actor == "cron"


def test_hook_actor_operator_default():
    with tempfile.TemporaryDirectory() as d:
        repo, audit = _make_repo(Path(d))
        _stage(repo, "data/2026-06-04.md", "clean content\n")
        rc, _, _ = _run_hook(repo, "manual edit by me")
        assert rc == 0
        rows = read_recent_audits(audit)
        assert rows[0].actor == "operator"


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

"""
tests/test_archive.py — integration tests for memory_layer/archive.py.

Run:  python tests/test_archive.py

Covers:
  - archive_creates_clone_if_missing
  - archive_skips_when_no_diff
  - archive_commits_and_pushes
  - archive_prunes_local_files_after_push
  - archive_blocks_on_pii (commit fails because hook blocks)
  - archive_uses_agent_prefix_in_commit_message
  - archive_uses_dry_run_no_push
  - archive_returns_error_on_clone_failure

Strategy: use ``git init --bare`` to make a local fake remote. The
``archive`` module is parameterized so we can pass a local URL
instead of github. We override ``_run_git`` to inject the local
URL when cloning, by monkey-patching the URL inside the archive
function (or by setting a remote that the module can push to).

Simpler: we use a local file:// URL for the fake remote. github
auth is bypassed by passing ``pat="test"`` to the function.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory_layer.archive import archive_to_github
from memory_layer.store import Store


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _make_fake_remote(tmp: Path) -> Path:
    """Create a bare git repo to act as the github remote."""
    remote = tmp / "remote.git"
    subprocess.run(["git", "init", "--bare", "-q", str(remote)], check=True)
    return remote


def _bootstrap_clone_with_initial_commit(remote: Path, clone: Path) -> None:
    """git clone <remote> <clone>, create a README, commit, push — so
    the main branch exists on the remote before we try to push to it."""
    env = {**os.environ, "GIT_AUTHOR_NAME": "Test", "GIT_AUTHOR_EMAIL": "t@x.com",
           "GIT_COMMITTER_NAME": "Test", "GIT_COMMITTER_EMAIL": "t@x.com"}
    subprocess.run(["git", "clone", "-q", str(remote), str(clone)],
                   check=True, env=env)
    subprocess.run(["git", "-C", str(clone), "checkout", "-q", "-b", "main"],
                   check=True, env=env)
    (clone / "README.md").write_text("zara-memory archive\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(clone), "add", "README.md"], check=True, env=env)
    subprocess.run(["git", "-C", str(clone), "commit", "-q", "-m", "init"],
                   check=True, env=env)
    subprocess.run(["git", "-C", str(clone), "push", "-q", "origin", "main"],
                   check=True, env=env)


def _fresh_setup(prefix: str = "archive_test_"):
    """Returns (local_root, store, clone_dir, fake_remote, fake_remote_url)."""
    tmp = Path(tempfile.mkdtemp(prefix=prefix))
    local = tmp / "local"
    local.mkdir()
    store = Store(base_dir=local / ".memory")
    # seed a turn so the archive has something to copy
    store.append_turn("2026-06-04", "2026-06-04T10:00:00", "user",
                      "first archive test turn")
    store.append_turn("2026-06-04", "2026-06-04T10:01:00", "assistant",
                      "ok noted")
    remote = _make_fake_remote(tmp)
    clone = tmp / "clone"
    _bootstrap_clone_with_initial_commit(remote, clone)
    return tmp, store, clone, remote, str(remote)


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------

def test_archive_creates_clone_if_missing():
    tmp, store, clone, remote, remote_url = _fresh_setup()
    # delete the clone; archive should re-create it via git clone
    shutil.rmtree(clone)
    res = archive_to_github(
        store,
        pat="test-pat",
        repo=remote_url,
        clone_dir=clone,
        prune_after_push=False,
    )
    assert res.error is None, f"archive errored: {res.error}"
    assert res.pushed is True
    assert res.committed is True
    assert (clone / "data" / "2026-06-04.md").exists()


def test_archive_skips_when_no_diff():
    tmp, store, clone, remote, remote_url = _fresh_setup()
    # First archive: copies files, commits, pushes.
    res1 = archive_to_github(
        store, pat="test-pat", repo=remote_url, clone_dir=clone,
        prune_after_push=False,
    )
    assert res1.pushed
    # Second archive: nothing has changed → skip.
    res2 = archive_to_github(
        store, pat="test-pat", repo=remote_url, clone_dir=clone,
        prune_after_push=False,
    )
    assert res2.skipped
    assert res2.committed is False
    assert res2.pushed is False


def test_archive_commits_and_pushes():
    tmp, store, clone, remote, remote_url = _fresh_setup()
    res = archive_to_github(
        store, pat="test-pat", repo=remote_url, clone_dir=clone,
        prune_after_push=False,
    )
    assert res.error is None, f"archive errored: {res.error}"
    assert res.committed
    assert res.pushed
    # the file is in the clone and the remote
    assert (clone / "data" / "2026-06-04.md").exists()
    # and the remote (bare) has the commit.  Bare repos have no
    # checked-out branch, so we use ``git log --all`` instead of
    # the default which errors when HEAD is unborn.
    log = subprocess.run(
        ["git", "-C", str(remote), "log", "--all", "--oneline"],
        capture_output=True, text=True, check=True,
    ).stdout
    assert "[agent] archive" in log


def test_archive_uses_agent_prefix_in_commit_message():
    tmp, store, clone, remote, remote_url = _fresh_setup()
    res = archive_to_github(
        store, pat="test-pat", repo=remote_url, clone_dir=clone,
        prune_after_push=False,
    )
    assert res.committed
    log = subprocess.run(
        ["git", "-C", str(clone), "log", "-1", "--pretty=%s"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    assert log.startswith("[agent] archive")


def test_archive_prunes_local_files_after_push():
    tmp, store, clone, remote, remote_url = _fresh_setup()
    local_memory = tmp / "local" / ".memory"
    assert (local_memory / "2026-06-04.md").exists()
    res = archive_to_github(
        store, pat="test-pat", repo=remote_url, clone_dir=clone,
        prune_after_push=True,
    )
    assert res.pushed
    assert res.pruned
    # the day file is gone from local
    assert not (local_memory / "2026-06-04.md").exists()
    # but the index.sqlite is still there
    assert (local_memory / "index.sqlite").exists()


def test_archive_dry_run_does_not_push():
    tmp, store, clone, remote, remote_url = _fresh_setup()
    res = archive_to_github(
        store, pat="test-pat", repo=remote_url, clone_dir=clone,
        prune_after_push=False, dry_run=True,
    )
    # dry_run should NOT commit (new behavior - it used to commit but not push,
    # but that left a stray commit. Now dry_run just reports what WOULD commit)
    assert not res.committed
    assert not res.pushed
    assert res.would_commit == 1
    assert res.error is None
    # the clone's log only has the initial commit
    log = subprocess.run(
        ["git", "-C", str(clone), "log", "-1", "--pretty=%s"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    assert log == "init"
    # remote's log only has the initial commit
    remote_log = subprocess.run(
        ["git", "-C", str(remote), "log", "--all", "--oneline"],
        capture_output=True, text=True, check=True,
    ).stdout
    assert "init" in remote_log
    assert "[agent]" not in remote_log


def test_archive_blocks_on_pii(monkeypatch=None):
    """If the pre-commit hook blocks the commit, archive returns
    ``error`` and doesn't push.

    The PII guard lives in the memory_layer/hooks/pre-commit bash
    script. For this test we don't install the hook in the clone —
    we simulate the failure by making the commit step raise. We
    patch ``_run_git`` so the commit fails.
    """
    tmp, store, clone, remote, remote_url = _fresh_setup()
    import memory_layer.archive as arc

    real_run_git = arc._run_git

    def fake_run_git(args, *, cwd, check=True, capture=False):
        if args and args[0] == "commit":
            # simulate a PII hook block
            from subprocess import CalledProcessError
            raise CalledProcessError(
                returncode=1, cmd=args,
                stderr="pre-commit: PII detected in commit, blocking\n"
                       "pre-commit: spans: [...]\n",
            )
        return real_run_git(args, cwd=cwd, check=check, capture=capture)

    with patch.object(arc, "_run_git", side_effect=fake_run_git):
        res = archive_to_github(
            store, pat="test-pat", repo=remote_url, clone_dir=clone,
            prune_after_push=False,
        )
    assert res.error is not None
    assert "PII" in res.error or "blocked" in res.error
    assert not res.pushed
    # nothing got pruned
    local_memory = tmp / "local" / ".memory"
    assert (local_memory / "2026-06-04.md").exists()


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

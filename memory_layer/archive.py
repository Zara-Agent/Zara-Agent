"""memory_layer/archive.py — push ``.memory/`` to ``owner/zara-memory``.

The archive step runs on a cron schedule (Phase 8). It is the off-
device backup for the memory layer: every night, we push the local
``YYYY-MM-DD.md`` files (and the index.sqlite) to a private GitHub
repo. The clone lives in ``.memory/archive/`` and is its own git
working tree — we never push from the project repo.

Algorithm:

  1. Load PAT and repo name from ``~/.agent_env``.
  2. Ensure the clone exists. If not, ``git clone`` it (using the
     PAT in the URL — this is unavoidable but the URL is logged
     as a redacted form).
  3. Copy every ``.memory/YYYY-MM-DD.md`` and the index.sqlite into
     the clone under ``data/`` (or whatever the archive repo's
     convention is).
  4. ``git add`` and ``git diff --cached --quiet`` — if no diff,
     return early. Nothing to push.
  5. ``git commit -m "[agent] archive <timestamp>"`` — the pre-
     commit hook from Phase 4 runs here. If it blocks (PII), we
     return ``ArchiveResult(error="pii blocked")`` and leave the
     working tree dirty so a human can review.
  6. ``git push origin main`` (or the configured branch).
  7. If ``prune_after_push`` is True, remove the local
     ``.memory/YYYY-MM-DD.md`` files we just committed. The
     ``index.sqlite`` is NEVER pruned (idempotent re-push).

Idempotency: re-running with no new day files is a no-op (no
commit, no push). Re-running with a partial push leaves the
working tree dirty — the next run completes the push.
"""
from __future__ import annotations

import datetime as _dt
import logging
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .auth import _mask, load_pat, load_repo
from .paths import archive_clone_dir, commits_audit_path, memory_dir
from .store import Store


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass
class ArchiveResult:
    committed: bool = False
    pushed: bool = False
    pruned: bool = False
    skipped: bool = False
    duration_ms: int = 0
    error: Optional[str] = None
    commit_sha: Optional[str] = None
    #: dry_run only: the archive would have committed this many paths. The
    #: dry run leaves NO commit behind (see the dry_run branch below).
    would_commit: Optional[int] = None

    def __str__(self) -> str:
        if self.error:
            return f"archive(error={self.error!r})"
        flags = []
        if self.skipped:
            flags.append("skipped")
        if self.would_commit is not None:
            flags.append(f"dry-run would-commit={self.would_commit}")
        if self.committed:
            flags.append("committed")
        if self.pushed:
            flags.append("pushed")
        if self.pruned:
            flags.append("pruned")
        return f"archive({', '.join(flags) or 'no-op'}, {self.duration_ms}ms)"


# ---------------------------------------------------------------------------
# main entry point
# ---------------------------------------------------------------------------

def archive_to_github(
    store: Store,
    *,
    pat: Optional[str] = None,
    repo: Optional[str] = None,
    remote: str = "origin",
    branch: str = "main",
    prune_after_push: bool = True,
    clone_dir: Optional[Path] = None,
    dry_run: bool = False,
) -> ArchiveResult:
    """Archive the local ``.memory/`` to a private GitHub repo.

    Parameters
    ----------
    store
        The local :class:`Store`. Used to enumerate day files.
    pat
        GitHub PAT. Defaults to ``load_pat()``.
    repo
        GitHub repo name (``owner/repo``). Defaults to ``load_repo()``.
    remote, branch
        Git remote/branch to push to.
    prune_after_push
        If True, remove the local day files we just pushed.
    clone_dir
        Override the clone directory (mostly for tests).
    dry_run
        If True, do every step except the actual ``git push``. Useful
        for verifying the diff.

    Returns
    -------
    ArchiveResult
        See dataclass for fields. ``error`` is set iff something
        went wrong — callers should NOT push if ``error`` is set.
    """
    import time
    t0 = time.perf_counter()
    try:
        return _archive_unsafe(
            store,
            pat=pat, repo=repo,
            remote=remote, branch=branch,
            prune_after_push=prune_after_push,
            clone_dir=clone_dir, dry_run=dry_run,
            t0=t0,
        )
    except Exception as e:  # noqa: BLE001
        logger.exception("archive failed")
        return ArchiveResult(
            duration_ms=int((time.perf_counter() - t0) * 1000),
            error=f"{type(e).__name__}: {e}",
        )


def _archive_unsafe(
    store: Store,
    *,
    pat: Optional[str],
    repo: Optional[str],
    remote: str,
    branch: str,
    prune_after_push: bool,
    clone_dir: Optional[Path],
    dry_run: bool,
    t0: float,
) -> ArchiveResult:
    import time

    if pat is None:
        pat = load_pat()
    if repo is None:
        repo = load_repo()
    if clone_dir is None:
        clone_dir = archive_clone_dir()

    res = ArchiveResult()

    # 1. Ensure the clone exists. We always store the clone under
    #    the same dir; if it doesn't exist, create it via git clone.
    #    We build the clone URL to handle:
    #      - production: ``github.com/{owner}/{repo}.git`` (with PAT)
    #      - tests:      a local ``file://`` or absolute path
    clone_dir = Path(clone_dir)
    if not (clone_dir / ".git").is_dir():
        # We need to be able to write the clone dir's parent.
        clone_dir.parent.mkdir(parents=True, exist_ok=True)
        # SECRET-FREE clone URL — the PAT is supplied via GIT_ASKPASS (pat=),
        # NOT embedded in the URL. Embedding it put the token on the command
        # line (/proc) AND leaked it verbatim into git's error output on a
        # failed clone. The stored origin is therefore already PAT-free.
        url = _build_clone_url(repo)
        logger.info(f"cloning {repo} into {clone_dir} (pat={_mask(pat)})")
        _run_git(["clone", url, str(clone_dir)], cwd=clone_dir.parent, pat=pat)

        # 1b. Install the PII pre-commit hook into the clone so every
        #     commit is scanned.  The clone starts with zero hooks.
        _install_precommit_hook(clone_dir)

    # 2. Make sure we're on the right branch.  Use ``-B`` so the
    #    branch is created if the clone is empty / has no commits
    #    yet (first-ever push on a fresh archive repo).
    _run_git(["checkout", "-B", branch], cwd=clone_dir)

    # 3. Pull the latest so we don't conflict with concurrent pushes.
    #    The remote URL was already set to the safe (PAT-free) URL in
    #    step 1c; we pass the PAT via GIT_ASKPASS so it never appears
    #    on the command line.
    try:
        _run_git(["pull", "--rebase", "--autostash", "origin", branch],
                 cwd=clone_dir, check=False, pat=pat)
    except Exception as e:
        # First-ever push on a fresh repo: there's nothing to pull.
        logger.info(f"pull skipped: {e}")

    # 4. Copy the day files + index from the local store to the clone.
    #    The store knows its own base_dir; we use that instead of
    #    memory_dir() so tests can pass an isolated store.
    data_dir = clone_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    copied_days: list[Path] = []
    for day in store.iter_days():
        src = store.base_dir / f"{day}.md"
        if not src.exists():
            continue
        dst = data_dir / f"{day}.md"
        shutil.copy2(src, dst)
        copied_days.append(src)
    # copy the index too
    idx_src = store.base_dir / "index.sqlite"
    if idx_src.exists():
        shutil.copy2(idx_src, data_dir / "index.sqlite")
    # copy bootstrap files
    bootstrap_src = store.base_dir / "bootstrap"
    if bootstrap_src.is_dir():
        bootstrap_dst = data_dir / "bootstrap"
        bootstrap_dst.mkdir(parents=True, exist_ok=True)
        for child in bootstrap_src.iterdir():
            if child.is_file():
                shutil.copy2(child, bootstrap_dst / child.name)

    # 4b. Keep the pre-commit hook's audit log out of the archive. The hook
    #     writes .memory/agent_commits.jsonl INSIDE the clone during the
    #     commit, so a naive `git add -A` would (a) leak the audit trail into
    #     the backup repo and (b) defeat dedup — the file grows every run, so
    #     every archive looked "new" and never skipped. `.git/info/exclude`
    #     is per-clone and never committed.
    exclude_file = clone_dir / ".git" / "info" / "exclude"
    try:
        exclude_file.parent.mkdir(parents=True, exist_ok=True)
        existing = exclude_file.read_text(encoding="utf-8") if exclude_file.exists() else ""
        if ".memory/" not in existing:
            with exclude_file.open("a", encoding="utf-8") as f:
                f.write("\n# Zara: hook audit log — never archive it\n.memory/\n")
    except Exception as e:
        logger.warning(f"could not set archive exclude: {e}")

    # 5. git add + diff. Decide "is there anything new?" IGNORING the
    #    derived index.sqlite: SQLite rewrites its header on every open, so
    #    the index bytes differ run-to-run even when the logical content is
    #    identical. Counting it would defeat dedup and spam the archive with
    #    idle commits. The .md files are the source of truth (the index is
    #    rebuildable and nothing restores from it).
    _run_git(["add", "-A"], cwd=clone_dir)
    diff = _run_git(
        ["diff", "--cached", "--quiet", "--", ".", ":(exclude)data/index.sqlite"],
        cwd=clone_dir, check=False, capture=True)
    if diff.returncode == 0:
        # nothing meaningful to commit
        res.skipped = True
        res.duration_ms = int((time.perf_counter() - t0) * 1000)
        logger.info(f"archive: nothing to commit (no diff)")
        return res

    # 5b. dry run: report what WOULD be committed, run the PII pre-commit
    #     hook so the caller still learns about a block, then unstage and
    #     return. It must not leave a commit behind — it used to skip only
    #     the push (step 7), so a dry run committed for real. That created
    #     a stray commit which then made the subsequent REAL run report
    #     "skipped, nothing to commit" and never push (seen 2026-08-04:
    #     the dry run's commit a71d744 sat unpushed while the real call
    #     claimed success).
    if dry_run:
        staged = _run_git(
            ["diff", "--cached", "--name-only", "--",
             ".", ":(exclude)data/index.sqlite"],
            cwd=clone_dir, capture=True, check=False)
        res.would_commit = len([l for l in staged.stdout.splitlines() if l.strip()])
        hook = clone_dir / ".git" / "hooks" / "pre-commit"
        if hook.exists():
            # Run the very hook a real commit would, so a dry run still
            # surfaces a PII block instead of passing and failing later.
            probe = subprocess.run(
                [str(hook)], cwd=str(clone_dir), capture_output=True, text=True)
            if probe.returncode != 0:
                res.error = ("commit would be blocked (PII guard?): "
                             + (probe.stderr or probe.stdout or "").strip())
        _run_git(["reset"], cwd=clone_dir, check=False, capture=True)
        res.duration_ms = int((time.perf_counter() - t0) * 1000)
        logger.info(f"archive: dry_run, nothing committed ({res.would_commit} paths)")
        return res

    # 6. commit. The pre-commit hook from Phase 4 will run. If it
    #    blocks (PII), the commit will fail and we return.
    ts = _dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    msg = f"[agent] archive {ts}"
    try:
        _run_git(["commit", "-m", msg], cwd=clone_dir, capture=True)
    except subprocess.CalledProcessError as e:
        # capture=True so the hook's reason (PII span / scan error) is in
        # e.stderr — otherwise this was an opaque "(PII guard?): None".
        res.error = f"commit blocked (PII guard?): {(e.stderr or e.stdout or '').strip()}"
        res.duration_ms = int((time.perf_counter() - t0) * 1000)
        return res
    res.committed = True
    res.commit_sha = _run_git(
        ["rev-parse", "--short", "HEAD"], cwd=clone_dir, capture=True,
    ).stdout.strip()

    # 7. push (dry runs already returned at 5b, before committing)
    try:
        _run_git(
            ["push", "origin", f"HEAD:{branch}"],
            cwd=clone_dir,
            pat=pat,
            capture=True,
        )
    except subprocess.CalledProcessError as e:
        res.error = f"push failed: {(e.stderr or e.stdout or '').strip()}"
        res.duration_ms = int((time.perf_counter() - t0) * 1000)
        return res
    res.pushed = True

    # 8. prune local day files
    if prune_after_push and res.pushed and copied_days:
        for src in copied_days:
            try:
                src.unlink()
            except Exception as e:
                logger.warning(f"prune failed for {src}: {e}")
        res.pruned = True

    res.duration_ms = int((time.perf_counter() - t0) * 1000)
    logger.info(str(res))
    return res


# ---------------------------------------------------------------------------
# git helpers
# ---------------------------------------------------------------------------

def _install_precommit_hook(clone_dir: Path) -> None:
    """Copy the PII pre-commit hook into a fresh archive clone.

    The clone starts with no hooks; without this, the PII scan is
    never executed before a push to GitHub.
    """
    try:
        src = Path(__file__).resolve().parent / "hooks" / "pre-commit"
        if not src.exists():
            logger.warning("pre-commit hook source not found at %s", src)
            return
        dst = clone_dir / ".git" / "hooks" / "pre-commit"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        # chmod 755 (only meaningful on Unix; no-op on Windows)
        os.chmod(dst, 0o755)
        logger.info("installed pre-commit hook in archive clone")
    except Exception as e:
        logger.warning("could not install pre-commit hook: %s", e)


def _build_clone_url(repo: str, pat: str = "") -> str:
    """Build the clone/push URL for the given repo + PAT.

    For a github.com repo (``owner/name``), returns
    ``https://x-access-token:<pat>@github.com/owner/name.git``.

    For a local path (anything starting with ``/``, ``./`` or
    containing a path separator that isn't github-shaped), returns
    the path unchanged. Tests use this with a bare repo on disk.
    """
    if _is_local_repo(repo):
        return repo
    # github — NO secret in the URL. The PAT is supplied via GIT_ASKPASS
    # (the pat= arg to _run_git), so it never lands on the command line, in
    # /proc, in .git/config, or in git's error output. `pat` is accepted for
    # backwards-compat but intentionally unused.
    return f"https://x-access-token@github.com/{repo}.git"


def _is_local_repo(repo: str) -> bool:
    """True if ``repo`` is a local path / file URL rather than a github
    ``owner/name``. Local repos (the tests, or archiving to a local bare
    repo) must NOT be rewritten to a github.com URL."""
    return ("/" not in repo) or repo.startswith(("/", "./", "../", "file://"))


def _run_git(
    args: list[str],
    *,
    cwd: Path,
    check: bool = True,
    capture: bool = False,
    pat: Optional[str] = None,
) -> subprocess.CompletedProcess:
    """Run a git command. ``capture=True`` returns stdout/stderr in the
    CompletedProcess. ``check=False`` does not raise on non-zero exit.

    We always pass an identity via env vars so commits work in fresh
    clones where the user hasn't run ``git config`` yet. The
    ``GIT_AUTHOR_*`` and ``GIT_COMMITTER_*`` env vars override
    whatever's in the repo config for the duration of the subprocess.

    When ``pat`` is provided, we set up ``GIT_ASKPASS`` so the PAT is
    passed via environment rather than the command line (which would
    expose it in ``/proc/<pid>/cmdline`` on Linux/Android).
    """
    cmd = ["git"] + args
    env = os.environ.copy()
    # Never let git block on an interactive credential prompt (it would hang
    # the archive); fail fast instead so the error is visible.
    env["GIT_TERMINAL_PROMPT"] = "0"
    env.setdefault("GIT_AUTHOR_NAME", "Zara Memory")
    env.setdefault("GIT_AUTHOR_EMAIL", "zara@localhost")
    env.setdefault("GIT_COMMITTER_NAME", "Zara Memory")
    env.setdefault("GIT_COMMITTER_EMAIL", "zara@localhost")
    # The pre-commit hook runs in the archive CLONE, which lives OUTSIDE the
    # project tree — it can't auto-detect memory_layer/ to import the PII
    # scanner and would fail-open (guard silently off). Point it at the
    # project root so the PII scan actually runs on every archive commit.
    env.setdefault("ZARA_PYTHONPATH",
                   str(Path(__file__).resolve().parent.parent))
    # git's pre-commit hook gets no access to the commit message, so pass it
    # explicitly — the hook reads ZARA_COMMIT_MSG to scan the message for PII
    # and to derive the actor ([agent]/[cron] prefix).
    if args and args[0] == "commit" and "-m" in args:
        try:
            env.setdefault("ZARA_COMMIT_MSG", args[args.index("-m") + 1])
        except (ValueError, IndexError):
            pass

    askpass_path: Optional[Path] = None
    if pat:
        askpass_path = cwd.parent / ".zara_askpass.sh"
        askpass_path.write_text(f'#!/bin/sh\necho "{pat}"\n')
        askpass_path.chmod(0o700)
        env["GIT_ASKPASS"] = str(askpass_path)

    try:
        if capture:
            return subprocess.run(
                cmd, cwd=str(cwd), check=check,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, env=env,
            )
        return subprocess.run(
            cmd, cwd=str(cwd), check=check,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            env=env,
        )
    finally:
        if askpass_path is not None:
            askpass_path.unlink(missing_ok=True)

#!/usr/bin/env python3
"""Run Rhea's coding tasks through the Claude Code CLI instead of the loop.

Claude Code drives its own read/edit/test cycle, which is exactly where the
in-house coder was weakest -- on 2026-08-16 it repeatedly reported "the
command failed because pipes aren't allowed" and stopped. It talks to
anthropic_shim on :11436, so this runs on the NVIDIA key with no Anthropic
billing.

ISOLATION: every task runs in its own `git worktree` on its own branch under
/tmp, never the live tree at /opt/zara. So a coder that goes
wrong cannot damage the running bot, and the work survives as a branch you
can inspect or delete. This is also, incidentally, the sub-agent isolation
gap (roadmap 1.2) for the one agent that actually writes files: it is a
separate process, so a crash cannot take the gateway down with it.

Enable with ZARA_CODER_BACKEND=claude_code. Anything else keeps the existing
AgentLoop path, so reverting is one env var.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import time
import uuid
from pathlib import Path

logger = logging.getLogger(__name__)

REPO = os.environ.get("ZARA_REPO", "/opt/zara")
CLAUDE_BIN = os.environ.get(
    "CLAUDE_CODE_BIN", "/opt/zara-data/.npm-global/bin/claude")
SHIM_URL = os.environ.get("ANTHROPIC_BASE_URL", "http://127.0.0.1:11436")
MODEL = os.environ.get("ANTHROPIC_MODEL", "nvidia/nemotron-3-super-120b-a12b")
TIMEOUT = int(os.environ.get("ZARA_CODER_TIMEOUT", "900"))
WORKTREE_ROOT = os.environ.get("ZARA_CODER_WORKTREES", "/tmp/rhea-worktrees")

# Read/edit/test only. No network, no installs, no deletes -- the coder gets
# what it needs to fix and verify code and nothing that can reach outward.
ALLOWED_TOOLS = os.environ.get("ZARA_CODER_ALLOWED_TOOLS", ",".join([
    "Read", "Edit", "Write", "Glob", "Grep",
    "Bash(python3*)", "Bash(pytest*)", "Bash(ls*)", "Bash(cat*)",
    "Bash(head*)", "Bash(tail*)", "Bash(grep*)", "Bash(find*)",
    "Bash(git diff*)", "Bash(git status*)",
]))


class ClaudeCodeUnavailable(RuntimeError):
    """Raised so the caller can fall back to the in-house loop."""


def available() -> bool:
    return bool(CLAUDE_BIN) and Path(CLAUDE_BIN).exists()


async def _sh(*args, cwd: str | None = None, timeout: int = 120) -> tuple[int, str]:
    p = await asyncio.create_subprocess_exec(
        *args, cwd=cwd,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    try:
        out, _ = await asyncio.wait_for(p.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        p.kill()
        raise
    return p.returncode or 0, (out or b"").decode(errors="replace")


async def _make_worktree(tag: str) -> tuple[str, str]:
    """A worktree on a fresh branch. Returns (path, branch)."""
    Path(WORKTREE_ROOT).mkdir(parents=True, exist_ok=True)
    branch = f"rhea/{tag}"
    path = str(Path(WORKTREE_ROOT) / tag)
    rc, out = await _sh("git", "worktree", "add", "-b", branch, path,
                        cwd=REPO, timeout=300)
    if rc != 0:
        raise ClaudeCodeUnavailable(f"git worktree failed: {out[:300]}")
    return path, branch


async def _drop_worktree(path: str) -> None:
    """Remove the worktree dir; the BRANCH is kept so work is never lost."""
    try:
        await _sh("git", "worktree", "remove", "--force", path,
                  cwd=REPO, timeout=120)
    except Exception:                                          # noqa: BLE001
        shutil.rmtree(path, ignore_errors=True)


async def run_task(task: str) -> dict:
    """Run one coding task. Returns a dict for SubAgentResult.

    Keys: output, status, files (changed paths), branch, rounds.
    """
    if not available():
        raise ClaudeCodeUnavailable(f"claude CLI not found at {CLAUDE_BIN}")

    tag = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    path, branch = await _make_worktree(tag)
    env = {
        **os.environ,
        "ANTHROPIC_BASE_URL": SHIM_URL,
        "ANTHROPIC_AUTH_TOKEN": os.environ.get("ANTHROPIC_AUTH_TOKEN", "dummy"),
        "ANTHROPIC_MODEL": MODEL,
        # The shim's backend is not a model Claude Code knows, so it would
        # otherwise refuse to assume a context window.
        "CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT": "1",
    }
    started = time.perf_counter()
    try:
        p = await asyncio.create_subprocess_exec(
            CLAUDE_BIN, "-p", task,
            "--permission-mode", "acceptEdits",
            "--allowedTools", ALLOWED_TOOLS,
            cwd=path, env=env,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        try:
            raw, _ = await asyncio.wait_for(p.communicate(), timeout=TIMEOUT)
        except asyncio.TimeoutError:
            p.kill()
            await _drop_worktree(path)
            return {"output": f"[error] coder timed out after {TIMEOUT}s",
                    "status": "error", "files": [], "branch": None}

        out = (raw or b"").decode(errors="replace").strip()
        # Claude Code prints an unrecognized-model notice on stderr; harmless.
        out = "\n".join(l for l in out.splitlines()
                        if "unrecognized_model" not in l).strip()

        # What actually changed -- ground truth, not the coder's word for it.
        _, status_out = await _sh("git", "status", "--porcelain",
                                  cwd=path, timeout=60)
        files = [l[3:].strip() for l in status_out.splitlines() if l.strip()]
        _, diff = await _sh("git", "diff", cwd=path, timeout=60)

        if files:
            await _sh("git", "add", "-A", cwd=path, timeout=120)
            await _sh("git", "-c", "user.name=Rhea",
                      "-c", "user.email=rhea@zara.local",
                      "commit", "-q", "-m", f"rhea: {task[:60]}",
                      cwd=path, timeout=120)

        ms = int((time.perf_counter() - started) * 1000)
        logger.info("claude_code: %d file(s) changed on %s in %dms",
                    len(files), branch, ms)
        return {
            "output": out or "(no output)",
            # No file changed and no explicit failure is not a success -- it
            # is the "announced it and stopped" pattern this backend exists
            # to avoid.
            "status": "success" if files else "partial",
            "files": files,
            "branch": branch if files else None,
            "diff": diff[:4000],
        }
    finally:
        await _drop_worktree(path)

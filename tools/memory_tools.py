"""tools/memory_tools.py — let Zara back up her own memory.

Until 2026-07-30 she could not. The nightly `zara-memory-sync.timer` (03:32)
was the only live backup, and the one thing she *could* reach — the MCP
`archive_memory` tool — pointed at `youruser/zara-memory`, a repo nothing had
pushed to since June. Asked "back up your memory", the honest answer was that
she had no way to.

This runs the same script the timer runs, `/usr/local/bin/zara-memory-sync.sh`,
which commits `.memory/` (transcripts, index.sqlite, and — since today —
`bootstrap/`) to Zara-Agent/Zara-Memories@memory-auto-sync over SSH. The
service unit runs as `youruser` and so does this process, so no sudo is involved
and there is exactly one backup path rather than two that disagree.

It reports the script's own status line. It must never report success it did
not verify: the script's exit code decides, not the fact that it ran.
"""
from __future__ import annotations

import asyncio
import logging
import os
import subprocess

logger = logging.getLogger(__name__)

_SYNC_SCRIPT = os.environ.get(
    "ZARA_MEMORY_SYNC_SCRIPT", "/usr/local/bin/zara-memory-sync.sh")
_TIMEOUT_S = 300


def _run_sync() -> tuple[int, str]:
    p = subprocess.run([_SYNC_SCRIPT], capture_output=True, text=True,
                       timeout=_TIMEOUT_S)
    out = ((p.stdout or "") + (p.stderr or "")).strip()
    lines = [ln for ln in out.splitlines() if ln.strip()]
    return p.returncode, (lines[-1] if lines else "")


async def memory_backup_fn(args, *, ctx=None):
    if not os.path.isfile(_SYNC_SCRIPT):
        return f"❌ backup script not found at {_SYNC_SCRIPT}"
    try:
        rc, last = await asyncio.to_thread(_run_sync)
    except subprocess.TimeoutExpired:
        return f"❌ memory backup timed out after {_TIMEOUT_S}s"
    except Exception as e:  # noqa: BLE001
        logger.exception("memory_backup failed")
        return f"❌ memory backup failed: {e}"

    if rc != 0:
        # Non-zero means the commit or the push failed. Say so — a backup that
        # reports success it didn't achieve is worse than no backup, because he
        # stops checking.
        logger.warning("memory_backup: rc=%s %s", rc, last)
        return f"❌ memory backup failed (exit {rc}): {last or 'no output'}"

    logger.info("memory_backup: %s", last)
    # "nothing to commit" is a legitimate success — memory hasn't changed since
    # the last run — but it is not the same as "I just saved your memory", so
    # don't let her imply it was.
    if "nothing to commit" in last.lower() or "no changes" in last.lower():
        return f"✅ memory already backed up — nothing new since the last sync\n{last}"
    return f"✅ memory backed up\n{last}"

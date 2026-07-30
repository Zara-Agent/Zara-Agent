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
from pathlib import Path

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


# ---------------------------------------------------------------------------
# redaction: topics that never become permanent facts
# ---------------------------------------------------------------------------
def _redact_file():
    from memory_layer.paths import memory_dir
    return Path(memory_dir()) / "redact.txt"


async def memory_never_remember_fn(args, *, ctx=None):
    """action: add (default) | remove | list.

    Editing .memory/redact.txt by hand works too; this exists so he can say
    "ye yaad mat rakhna" mid-conversation instead of opening a file.
    """
    action = (args.get("action") or "add").strip().lower()
    topic = (args.get("topic") or "").strip()
    p = _redact_file()

    try:
        raw = p.read_text(encoding="utf-8") if p.exists() else ""
    except Exception as e:  # noqa: BLE001
        return f"❌ redact list padh nahi payi: {e}"
    lines = raw.splitlines()
    active = [l.strip() for l in lines
              if l.strip() and not l.strip().startswith("#")]

    if action == "list":
        if not active:
            return ("abhi kuch bhi block nahi hai — sab kuch permanent memory "
                    "mein ja sakta hai")
        return "🚫 in topics ko main permanent memory mein nahi likhti:\n" + \
               "\n".join(f"• {t}" for t in active)

    if not topic:
        return "❌ kaunsa topic? naam bata"

    if action in ("remove", "delete", "unblock"):
        if topic.lower() not in [t.lower() for t in active]:
            return f"❌ {topic!r} list mein hai hi nahi"
        keep = [l for l in lines
                if l.strip().lower() != topic.lower()]
        try:
            p.write_text("\n".join(keep) + "\n", encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            return f"❌ save nahi hua: {e}"
        return f"✅ {topic} ab phir se yaad rakh sakti hoon"

    if topic.lower() in [t.lower() for t in active]:
        return f"already blocked hai — {topic} kabhi permanent memory mein nahi jata"
    try:
        if raw and not raw.endswith("\n"):
            raw += "\n"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(raw + topic + "\n", encoding="utf-8")
    except Exception as e:  # noqa: BLE001
        return f"❌ save nahi hua: {e}"
    # Say plainly what it does and does not do — he should not think this
    # erases anything.
    return (f"✅ {topic} ab kabhi permanent memory mein nahi jayega.\n"
            f"(purani chat logs mein jo hai wo waise ka waise hai — ye sirf "
            f"rokta hai ki wo 'fact' ban ke bootstrap mein likha jaye)")

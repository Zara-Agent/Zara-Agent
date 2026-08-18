"""core/agent_status.py — which sub-agent is working right now.

The PWA and the bot are SEPARATE PROCESSES (zara-server has its own
Gateway.from_config()), so the server cannot read the bot's in-memory
``Gateway._agent_inflight``. This is the shared surface between them: one
small JSON file the bot writes and the PWA reads.

Deliberately dumb — a dict on disk, atomically replaced. No daemon, no
socket, and no dependency the bot could hang on. Writing status must never
be able to break a delegation, so every entry point swallows its own errors.
"""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)

#: Finished runs kept for the PWA's "recent" list.
_KEEP_RECENT = 12
#: A run older than this with no completion is treated as dead rather than
#: shown as "working" forever — the bot can be restarted mid-delegation
#: (it happened repeatedly on 2026-08-05) and would otherwise leave a ghost
#: agent spinning in the UI with nothing to clear it.
_STALE_AFTER_S = 30 * 60


def _path() -> str:
    from core.config import DATA_DIR
    return os.path.join(DATA_DIR, "agent_status.json")


def _read() -> dict:
    try:
        with open(_path(), encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            data.setdefault("active", {})
            data.setdefault("recent", [])
            return data
    except FileNotFoundError:
        pass
    except Exception as e:
        logger.warning("agent_status: unreadable, starting fresh: %s", e)
    return {"active": {}, "recent": []}


def _write(data: dict) -> None:
    path = _path()
    tmp = path + ".tmp"
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        os.replace(tmp, path)          # atomic; a reader never sees a partial file
    except Exception as e:
        logger.warning("agent_status: write failed: %s", e)
        try:
            os.unlink(tmp)
        except Exception:
            pass


def _key(agent: str, chat_id: Any) -> str:
    return f"{agent}:{chat_id}"


def mark_start(agent: str, task: str = "", chat_id: Any = None,
               pet: str = "") -> None:
    """Record that ``agent`` just started. Best-effort."""
    try:
        data = _read()
        data["active"][_key(agent, chat_id)] = {
            "agent": agent,
            "pet": pet or agent,
            "task": (task or "")[:300],
            "chat_id": chat_id,
            "started_at": time.time(),
            # Who is actually running this. A delegation is one asyncio task
            # in one process, so if this pid is gone the job can never
            # finish — nothing is left to call mark_done. That is what makes
            # reclaim_orphans able to tell "lost" from "still working".
            "pid": os.getpid(),
        }
        _write(data)
    except Exception as e:
        logger.warning("agent_status.mark_start failed: %s", e)


def mark_done(agent: str, chat_id: Any = None, status: str = "success",
              summary: str = "") -> Optional[float]:
    """Record that ``agent`` finished. Returns its duration in seconds."""
    try:
        data = _read()
        entry = data["active"].pop(_key(agent, chat_id), None)
        started = (entry or {}).get("started_at")
        dur = (time.time() - started) if started else None
        data["recent"].insert(0, {
            "agent": agent,
            "pet": (entry or {}).get("pet") or agent,
            "task": (entry or {}).get("task", ""),
            "chat_id": chat_id,
            "status": status,
            "summary": (summary or "")[:300],
            "finished_at": time.time(),
            "duration_s": dur,
        })
        del data["recent"][_KEEP_RECENT:]
        _write(data)
        return dur
    except Exception as e:
        logger.warning("agent_status.mark_done failed: %s", e)
        return None


def snapshot() -> dict:
    """What the PWA renders: who is working now, and what finished lately.

    Entries older than _STALE_AFTER_S are reported as stale rather than
    active — a bot restart mid-delegation leaves an entry nobody will ever
    close, and a spinner that never stops is worse than an honest gap.
    """
    data = _read()
    now = time.time()
    active, stale = [], []
    for entry in data.get("active", {}).values():
        age = now - float(entry.get("started_at") or now)
        row = dict(entry, running_for_s=age)
        (stale if age > _STALE_AFTER_S else active).append(row)
    active.sort(key=lambda r: r.get("started_at") or 0, reverse=True)
    return {
        "active": active,
        "stale": stale,
        "recent": data.get("recent", [])[:_KEEP_RECENT],
        "busy": bool(active),
    }


def _pid_alive(pid: Any) -> bool:
    """Is that process still around? Signal 0 checks existence only."""
    try:
        os.kill(int(pid), 0)
    except (OSError, TypeError, ValueError):
        return False
    return True


def reclaim_orphans() -> list:
    """Active runs whose owning process is gone — work a restart killed.

    Called once at startup. Until now a bot restart mid-delegation silently
    dropped the job: the asyncio task died with the process, nothing ever
    called mark_done, and the person waiting was told precisely nothing.
    ``snapshot()`` already stopped SHOWING those as running, which fixed the
    ghost spinner but not the actual loss.

    Only entries whose pid is dead are reclaimed. zara-server and
    discord_bot write to this same file, so an entry belonging to a live
    peer is left strictly alone — stealing a running job would be a worse
    bug than the one being fixed. Entries written before pids were recorded
    fall back to the staleness window.

    Returns the reclaimed entries (newest first) so the caller can tell
    Owner what was lost; they are moved into ``recent`` as "interrupted" so
    this is idempotent and a second startup reports nothing.
    """
    try:
        data = _read()
        now = time.time()
        orphans = []
        for key, entry in list(data.get("active", {}).items()):
            pid = entry.get("pid")
            if pid is None:
                age = now - float(entry.get("started_at") or now)
                if age <= _STALE_AFTER_S:
                    continue          # pre-pid entry, still plausibly alive
            elif _pid_alive(pid):
                continue              # a live peer process owns this one
            data["active"].pop(key, None)
            started = entry.get("started_at")
            orphans.append(dict(
                entry,
                status="interrupted",
                finished_at=now,
                duration_s=(now - float(started)) if started else None,
                summary="interrupted by a restart — never finished",
            ))
        if orphans:
            orphans.sort(key=lambda r: r.get("started_at") or 0, reverse=True)
            for row in orphans:
                data["recent"].insert(0, row)
            del data["recent"][_KEEP_RECENT:]
            _write(data)
            logger.warning("agent_status: reclaimed %d orphaned run(s): %s",
                           len(orphans),
                           ", ".join(f"{r.get('pet') or r.get('agent')}"
                                     for r in orphans))
        return orphans
    except Exception as e:                                     # noqa: BLE001
        logger.warning("agent_status.reclaim_orphans failed: %s", e)
        return []


def describe_orphans(orphans: list, requeued: list | None = None) -> str:
    """One message telling Owner what a restart cut off, in Zara's voice.

    ``requeued`` is the team_tasks ids that were handed back to the durable
    queue. The distinction is the whole point of the message: "it died" and
    "it died and is already running again" call for very different replies
    from him, and collapsing them would leave him re-asking for work that
    is in flight.

    Empty string when nothing was lost, so the caller can send-or-skip on
    the return value alone.
    """
    if not orphans:
        return ""
    n = len(orphans)
    head = ("ek kaam beech mein ruk gaya" if n == 1
            else f"{n} kaam beech mein ruk gaye")
    lines = [f"⚠️ {head} — main restart hui thi, "
             f"{'wo' if n == 1 else 'we'} kabhi finish nahi "
             f"{'hua' if n == 1 else 'hue'}:"]
    for r in orphans[:5]:
        who = r.get("pet") or r.get("agent") or "agent"
        task = (r.get("task") or "").strip().replace("\n", " ")
        dur = r.get("duration_s")
        ago = f" (~{int(dur // 60)}m in)" if dur and dur >= 60 else ""
        lines.append(f"\n• <b>{who}</b>{ago}: {task[:160] or '(no task text)'}")
    if n > 5:
        lines.append(f"\n…aur {n - 5} aur")
    if requeued:
        lines.append(
            f"\n\n✅ {len(requeued)} dobara queue kar diya — apne aap chalega, "
            f"result yahin aayega.")
        if len(requeued) < n:
            lines.append(" baaki ke liye bol, chalau?")
    else:
        lines.append("\n\nbol, koi dobara chalau?")
    return "".join(lines)


def clear_stale() -> int:
    """Drop active entries past the staleness window. Returns how many."""
    data = _read()
    now = time.time()
    dead = [k for k, v in data.get("active", {}).items()
            if now - float(v.get("started_at") or now) > _STALE_AFTER_S]
    for k in dead:
        data["active"].pop(k, None)
    if dead:
        _write(data)
    return len(dead)

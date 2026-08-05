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

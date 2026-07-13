"""core/tasks.py — Owner's running daily to-do list, dictated to Zara.

NOT time-based (that's cron/reminders.py) — just the list of things he wants
to get done, surfaced in the morning briefing. Stored as JSON next to the
reminders store (~/.agent_data/tasks.json)."""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

_STORE = Path.home() / ".agent_data" / "tasks.json"


def _load() -> list[dict]:
    if not _STORE.exists():
        return []
    try:
        d = json.loads(_STORE.read_text(encoding="utf-8"))
        return d if isinstance(d, list) else []
    except Exception:
        return []


def _save(items: list[dict]) -> None:
    _STORE.parent.mkdir(parents=True, exist_ok=True)
    tmp = _STORE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(items, indent=2), encoding="utf-8")
    tmp.replace(_STORE)


def add_task(text: str) -> dict:
    text = (text or "").strip()
    if not text:
        raise ValueError("task text is empty")
    items = _load()
    item = {"id": uuid.uuid4().hex[:6], "text": text,
            "done": False, "created_at": time.time()}
    items.append(item)
    _save(items)
    return item


def add_tasks(texts) -> list[dict]:
    return [add_task(t) for t in texts if t and str(t).strip()]


def list_tasks(include_done: bool = False) -> list[dict]:
    items = _load()
    return items if include_done else [t for t in items if not t.get("done")]


def complete_task(ref: str) -> bool:
    ref = (ref or "").strip().lower()
    items = _load()
    hit = next((t for t in items if t["id"] == ref or ref in t["text"].lower()), None)
    if not hit:
        return False
    hit["done"] = True
    hit["done_at"] = time.time()
    _save(items)
    return True


def clear_done() -> int:
    items = _load()
    kept = [t for t in items if not t.get("done")]
    n = len(items) - len(kept)
    _save(kept)
    return n


def clear_all() -> int:
    n = len(_load())
    _save([])
    return n


def pending_lines() -> list[str]:
    """Pending task texts, for the morning briefing."""
    return [t["text"] for t in list_tasks(include_done=False)]

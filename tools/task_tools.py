"""tools/task_tools.py — Zara chat tools over core/tasks.py (daily to-do list)."""
from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)


def add_task_fn(args, *, ctx=None):
    from core import tasks
    batch = args.get("tasks")
    if isinstance(batch, list) and batch:
        items = tasks.add_tasks([str(x) for x in batch])
        return f"📝 Added {len(items)} task(s):\n" + "\n".join(f"• {i['text']}" for i in items)
    text = str(args.get("task") or args.get("text") or "").strip()
    if not text:
        return "❌ what task should I add?"
    parts = [p.strip(" -•\t") for p in re.split(r"[\n;]+", text) if p.strip(" -•\t")]
    if len(parts) > 1:
        items = tasks.add_tasks(parts)
        return f"📝 Added {len(items)} tasks:\n" + "\n".join(f"• {i['text']}" for i in items)
    try:
        item = tasks.add_task(text)
    except Exception as e:
        return f"❌ {e}"
    return f"📝 Added to your list: {item['text']}"


def list_tasks_fn(args, *, ctx=None):
    from core import tasks
    items = tasks.list_tasks(include_done=bool(args.get("include_done")))
    if not items:
        return "📝 Your task list is empty."
    lines = [f"{'✅' if t.get('done') else '▫️'} {t['text']}  (#{t['id']})" for t in items]
    return "📝 Your tasks:\n" + "\n".join(lines)


def complete_task_fn(args, *, ctx=None):
    from core import tasks
    ref = str(args.get("task") or args.get("id") or "").strip()
    if not ref:
        return "❌ which task is done? (name or #id)"
    return "✅ Marked done." if tasks.complete_task(ref) else f"❌ no task matching '{ref}'."


def clear_tasks_fn(args, *, ctx=None):
    from core import tasks
    if str(args.get("which") or "done").lower() == "all":
        return f"🧹 Cleared all {tasks.clear_all()} tasks."
    return f"🧹 Cleared {tasks.clear_done()} completed tasks."

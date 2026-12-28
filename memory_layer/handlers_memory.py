"""
handlers_memory.py — TG handlers for the memory layer.

Wires two operator-facing diagnostics commands:

  /memory         — show a small status block:
                    - .memory/ on-disk location
                    - last few turns from the index
                    - any pending PII write (from WriteGate)
                    - last_user_activity timestamp
                    - last_maint_ts / last_nudge_ts

  /memory_recall <query>  — long-tail search via the same renderer
                    used by the auto-recall. Useful when the auto-
                    recall didn't surface a relevant past turn.

These handlers are registered via ``register_memory_handlers`` from
``main_v2.py``.  We accept ``memory_store`` and ``write_gates`` as
parameters so the caller controls whether the layer is active.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Any, Optional

from telethon import TelegramClient, events

from core.config import ALLOWED_CHAT_IDS

logger = logging.getLogger(__name__)


def register_memory_handlers(
    client: TelegramClient,
    memory_store: Any,
    write_gates: Optional[dict[int, Any]] = None,
) -> int:
    """Wire the /memory and /memory_recall commands.

    Returns the number of handlers registered (2).

    Parameters
    ----------
    client
        The Telethon client (live or test).
    memory_store
        A :class:`memory_layer.store.Store` (or None for the no-store
        stub).  If None, the handlers still register but return
        "memory layer not enabled" for any command.
    write_gates
        The per-chat :class:`WriteGate` dict, used to surface pending
        PII turns in the /memory status block.
    """
    write_gates = write_gates or {}

    @client.on(events.NewMessage(pattern=r"/memory$",
                                 func=lambda e: e.is_private and e.sender_id in ALLOWED_CHAT_IDS))
    async def _memory_status(event):
        try:
            text = _render_status(memory_store, write_gates, event.chat_id)
            await event.respond(text)
        except Exception as e:
            logger.exception("memory status handler failed")
            await event.respond(f"[memory | ERROR] {type(e).__name__}: {e}")

    @client.on(events.NewMessage(pattern=r"/memory_recall (.+)",
                                 func=lambda e: e.is_private and e.sender_id in ALLOWED_CHAT_IDS))
    async def _memory_recall(event):
        try:
            query = event.pattern_match.group(1).strip()
            text = _render_recall(memory_store, query)
            await event.respond(text)
        except Exception as e:
            logger.exception("memory recall handler failed")
            await event.respond(f"[memory_recall | ERROR] {type(e).__name__}: {e}")

    return 2


# ---------------------------------------------------------------------------
# Renderers
# ---------------------------------------------------------------------------

def _render_status(
    memory_store: Any,
    write_gates: dict[int, Any],
    chat_id: int,
) -> str:
    """Build the /memory status block.  Pure function so it's
    testable without a Telegram client."""
    if memory_store is None:
        return "[memory]\nmemory layer not enabled (Store not attached)"
    lines = ["[memory]"]
    # 1. on-disk location + file count
    base = memory_store.base_dir
    days = list(memory_store.iter_days())
    lines.append(f"location: {base}")
    lines.append(f"day files: {len(days)} ({days[0] if days else '(none)'} … {days[-1] if days else ''})")
    # 2. last few turns
    entries = list(memory_store.iter_entries())
    if entries:
        recent = entries[:5]
        lines.append("\nrecent turns (newest first):")
        for e in recent:
            time_part = e.ts_iso[-8:] if len(e.ts_iso) >= 8 else e.ts_iso
            lines.append(f"  {e.day} {time_part} {e.role}: {e.preview[:60]}")
    else:
        lines.append("\nrecent turns: (none yet)")
    # 3. pending PII
    gate = write_gates.get(chat_id)
    if gate is not None and getattr(gate, "has_pending", False):
        lines.append(f"\npending PII write: {gate.pending_summary()}")
    else:
        lines.append("\npending PII write: (none)")
    # 4. meta (last_user_activity, last_maint_ts, last_nudge_ts)
    try:
        last_act = _meta_get(memory_store, "last_user_activity")
        last_maint = _meta_get(memory_store, "last_maint_ts")
        last_nudge = _meta_get(memory_store, "last_nudge_ts")
        lines.append("\nmeta:")
        lines.append(f"  last_user_activity: {_fmt_rel(last_act)}")
        lines.append(f"  last_maint_ts: {_fmt_rel(last_maint)}")
        lines.append(f"  last_nudge_ts: {_fmt_rel(last_nudge)}")
    except Exception as e:
        lines.append(f"\nmeta: (read failed: {e})")
    return "\n".join(lines)


def _render_recall(memory_store: Any, query: str) -> str:
    """Build the /memory_recall <query> response."""
    if memory_store is None:
        return "[memory_recall]\nmemory layer not enabled"
    if not query:
        return "[memory_recall]\nusage: /memory_recall <query>"
    # we need an ollama_url; default to the one in env.  We import
    # lazily to keep this module import-cheap.
    from core.config import OLLAMA_URL
    from memory_layer.recall import recall_for_turn
    rr = recall_for_turn(
        memory_store, query,
        ollama_url=OLLAMA_URL,
    )
    if not rr.entries:
        return f"[memory_recall | q={query!r}]\n(no matches)"
    body = rr.prompt_block.rstrip()
    return f"[memory_recall | q={query!r} | {len(rr.entries)} hit(s) | {rr.duration_ms:.0f}ms]\n\n{body}"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _meta_get(memory_store: Any, key: str) -> float:
    """Read a meta key from the same store the gateway uses.  We
    reuse the meta table backing ``ConversationMemory`` — but the
    store doesn't know about that table.  We try the gateway's
    memory attribute if available, else return 0.0.

    The gateway's memory is set in main_v2.py from the
    ConversationMemory singleton.  We access it via the global
    gateway reference below.
    """
    # we don't have a direct reference to the gateway here; the
    # caller (main_v2) attaches a meta_getter via _set_meta_getter.
    fn = _meta_getter
    if fn is None:
        return 0.0
    try:
        v = fn(key)
    except Exception:
        return 0.0
    if not v:
        return 0.0
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _fmt_rel(ts: float) -> str:
    """Format an epoch ts as a human 'Ns ago' / 'Nm ago' / 'Nh ago' string.
    Returns '(never)' for 0/None."""
    if not ts:
        return "(never)"
    age = time.time() - ts
    if age < 0:
        return f"in {-age:.0f}s"
    if age < 60:
        return f"{age:.0f}s ago"
    if age < 3600:
        return f"{age / 60:.0f}m ago"
    if age < 86400 * 2:  # < 2 days: show hours, not days
        return f"{age / 3600:.1f}h ago"
    return f"{age / 86400:.1f}d ago"


# A module-level hook the caller sets to read ConversationMemory
# meta keys.  Defaults to None (returns 0.0 from _meta_get).
_meta_getter: Optional[callable] = None


def _set_meta_getter(fn: callable) -> None:
    """Set the function used to read meta keys.  Pass a callable
    ``(key: str) -> str`` that reads from ``ConversationMemory.meta``.
    Called once at startup by main_v2.py."""
    global _meta_getter
    _meta_getter = fn

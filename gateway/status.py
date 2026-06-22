"""
status.py — human-friendly status strings for the live spinner.

The gateway pushes status strings into a per-turn ``asyncio.Queue``
via ``CallContext.status_queue``.  The UI loop (``_with_thinking``
in main_v2.py) drains that queue and edits the spinner message to
show what the agent is doing *right now*.

Two helpers exposed:

- ``status_for_call(name, args)``  →  short "gerund" string for the
  moment a tool is invoked.  e.g. ``"reading CLAUDE.md..."``

- ``status_for_result(name, result)``  →  short "done" string for the
  moment a tool returns.  e.g. ``"read 4kb"`` / ``"sent"``

Keep the strings short (under 50 chars after the verb).  Telegram
spinner messages are edited in-place and the rendering window is
narrow on mobile.

The tool→verb map is intentionally small.  Anything not in the map
falls back to ``"using {name}..."`` and ``"done"``.  This means new
skills get a sensible default without needing to be added here.
"""
from __future__ import annotations

from typing import Any


# tool_name → (verb, args_key)
#   verb:    present participle for the spinner
#   args_key: which key in the args dict to surface in the spinner text;
#             None means don't show args (e.g. send_typing, ping)
TOOL_VERBS: dict[str, tuple[str, str | None]] = {
    # messaging
    "send_message":       ("sending",   "text"),
    "send_file":          ("sending",   "file"),
    "send_photo":         ("sending",   "photo"),
    "send_sticker":       ("sending",   "sticker"),
    "send_reaction":      ("reacting",  "emoji"),
    "send_location":      ("sending",   "location"),
    "send_poll":          ("sending",   "question"),
    "send_album":         ("sending",   "album"),
    "send_contact":       ("sending",   "contact"),
    "edit_message":       ("editing",   None),
    "delete_messages":    ("deleting",  None),
    "forward_messages":   ("forwarding", None),
    # reads
    "read_file":          ("reading",   "path"),
    "list_directory":     ("listing",   "path"),
    "grep":               ("grepping",  "pattern"),
    # web
    "web_fetch":          ("fetching",  "url"),
    "web_search":         ("searching", "query"),
    "find_files":         ("finding",   "pattern"),
    # memory
    "recall_facts":       ("recalling", "facts"),
    "recall_markdown":    ("recalling", "query"),
    "save_fact":          ("saving",    "key"),
    "read_memory_file":   ("reading",   "file_name"),
    "update_memory_file": ("updating",  "file_name"),
    # file ops (the bot's own workspace)
    "edit_file":          ("editing",   "path"),
    "write_file":         ("writing",   "path"),
    # meta
    "search_tools":       ("searching", "query"),
    "describe_skill":     ("looking up", "name"),
    "reload_skill":       ("reloading", "name"),
    "session_stats":      ("checking",  "session"),
    "mutation_history":   ("reading",   "history"),
    # evolution
    "create_skill":       ("creating",  "name"),
    "remove_skill":       ("removing",  "name"),
    "list_evolved_skills": ("listing",  "skills"),
    "rollback_skill":     ("rolling back", "name"),
    "eval_skill":         ("testing",   "name"),
    # delegation
    "run_agent":          ("delegating to", "agent_name"),
    # introspection helpers — show nothing useful
    "get_me":             ("checking",  None),
    "get_user_info":      ("looking up", "user_id"),
    "resolve_entity":     ("resolving", "target"),
    "get_messages":       ("fetching",  "chat_id"),
    "get_dialogs":        ("listing",  "dialogs"),
    "search_messages":    ("searching", "query"),
    "mark_as_read":       ("marking read", None),
    "download_media":     ("downloading", None),
    "create_and_send_file": ("creating", "path"),
}


# Max chars for an inlined arg value.  Beyond this, we truncate with
# an ellipsis so the spinner line stays on one screen on mobile.
_MAX_ARG = 40


def _trunc(s: str) -> str:
    if len(s) <= _MAX_ARG:
        return s
    return s[: _MAX_ARG - 1] + "…"


def status_for_call(name: str, args: dict[str, Any] | None) -> str:
    """Return a short "agent is doing X" string for the moment a tool
    is invoked.  Always ends with '...' so the user knows work is in
    progress."""
    args = args or {}
    if name in TOOL_VERBS:
        verb, key = TOOL_VERBS[name]
        if key and key in args and args[key] is not None:
            return f"{verb} {_trunc(str(args[key]))}..."
        return f"{verb}..."
    return f"using {name}..."


def status_for_result(name: str, result: Any) -> str:
    """Return a short "tool returned X" string for the moment a tool
    finishes.  No trailing dots — these are completions, not progress."""
    # Errors first — the UI should reflect failure loudly.
    if isinstance(result, str) and result.startswith("[error]"):
        # Strip the "[error] " prefix and just show the head.
        msg = result[len("[error] "):].strip()
        return f"failed: {_trunc(msg)}"

    # Named tools we know how to summarize
    if name in {"send_message", "send_file", "send_photo", "send_sticker",
                "send_location", "send_poll", "send_album", "send_contact",
                "forward_messages", "delete_messages", "mark_as_read",
                "create_and_send_file"}:
        return "sent"
    if name == "send_reaction":
        return "reacted"
    if name == "edit_message":
        return "edited"
    if name == "read_file":
        # result is a string (text content)
        if isinstance(result, str):
            n = len(result)
            if n < 1024:
                return f"read {n}b"
            return f"read {n / 1024:.1f}kb"
        return "read"
    if name == "list_directory":
        if isinstance(result, (list, tuple)):
            return f"listed {len(result)}"
        return "listed"
    if name == "grep":
        if isinstance(result, (list, tuple)):
            return f"{len(result)} hits"
        return "grepped"
    if name == "web_fetch":
        if isinstance(result, str) and result.startswith("["):
            # error-ish prefix from web_utils
            return _trunc(result[:60])
        if isinstance(result, str):
            return f"fetched ({len(result)}b)"
        return "fetched"
    if name == "web_search" or name == "search_messages":
        if isinstance(result, (list, tuple)):
            return f"{len(result)} results"
        return "searched"
    if name == "find_files":
        if isinstance(result, (list, tuple)):
            return f"{len(result)} files"
        return "searched"
    if name == "recall_facts" or name == "recall_markdown":
        return "recalled"
    if name == "save_fact":
        return "remembered"
    if name == "update_memory_file":
        return "updated memory"
    if name == "read_memory_file":
        return "read memory"
    if name in {"edit_file", "write_file"}:
        return "saved"
    if name == "search_tools":
        if isinstance(result, (list, tuple)):
            return f"{len(result)} matches"
        return "searched"
    if name == "run_agent":
        return "delegated"
    if name == "reload_skill":
        return "reloaded"
    if name in {"create_skill", "remove_skill", "rollback_skill",
                "list_evolved_skills", "eval_skill"}:
        return "done"
    # Default
    return "done"

"""
session — per-chat working memory.

A Session is the live state of one conversation: the rolling message
buffer, the tool-call history for the current turn, the system-prompt
context (about-me digest, recent cron events, loaded skills), and
session-level facts the agent has surfaced this turn.

This is distinct from `memory.py` (the long-term SQLite store) and from
`protocol.messages` (the wire format).  The Session is the orchestrator's
view: what we need to rebuild a turn.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Message buffer
# ---------------------------------------------------------------------------

@dataclass
class BufferedTurn:
    """One turn: a user message, the agent's response, and any tool calls
    + results that happened along the way."""
    user_text: str
    user_ts: float
    assistant_text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_results: list[dict[str, Any]] = field(default_factory=list)
    assistant_ts: float = 0.0


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------

class Session:
    """Per-chat working memory.  One per chat_id."""

    def __init__(self, chat_id: int, *, max_turns: int = 20):
        self.chat_id = chat_id
        self.max_turns = max_turns
        self._turns: deque[BufferedTurn] = deque(maxlen=max_turns)
        # Free-form context the agent can read this turn
        self.system_extras: dict[str, str] = {}
        # Facts the agent surfaced this turn (will be persisted at end of turn)
        self.turn_facts: list[dict[str, Any]] = []
        # Last error encountered, for the reprompt path
        self.last_error: Optional[str] = None
        # Monotonic counter for tool_call_ids
        self._next_call_id = 1

    # ---- turn management ----

    def new_turn_id(self) -> str:
        cid = f"call_{self._next_call_id}"
        self._next_call_id += 1
        return cid

    def begin_turn(self, user_text: str) -> BufferedTurn:
        turn = BufferedTurn(user_text=user_text, user_ts=time.time())
        self._turns.append(turn)
        return turn

    def recent_turns(self, limit: int | None = None) -> list[BufferedTurn]:
        if limit is None:
            return list(self._turns)
        return list(self._turns)[-limit:]

    def last_turn(self) -> Optional[BufferedTurn]:
        return self._turns[-1] if self._turns else None

    # ---- context builders ----

    def system_extras_text(self) -> str:
        if not self.system_extras:
            return ""
        lines = ["# Session context"]
        for k, v in self.system_extras.items():
            lines.append(f"## {k}\n{v}")
        return "\n\n".join(lines)

    def set_extra(self, key: str, value: str):
        self.system_extras[key] = value

    def clear_extras(self):
        self.system_extras.clear()

    # ---- facts surfaced this turn ----

    def add_fact(self, key: str, value: str, source: str = "turn"):
        self.turn_facts.append({"key": key, "value": value, "source": source})

    def drain_facts(self) -> list[dict[str, Any]]:
        out, self.turn_facts = self.turn_facts, []
        return out

    # ---- introspection ----

    def stats(self) -> dict[str, Any]:
        return {
            "chat_id": self.chat_id,
            "turns_in_buffer": len(self._turns),
            "extras": list(self.system_extras.keys()),
            "facts_this_turn": len(self.turn_facts),
        }

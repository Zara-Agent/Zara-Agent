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

import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Optional

from core.group_chat import girl_chat_on


# ---------------------------------------------------------------------------
# Message buffer
# ---------------------------------------------------------------------------

# Owner asked (2026-09-07) to be called boss / master / sir, never pet names,
# and not to lose any history. Her old replies still said "baby" and she kept
# copying them after every restart, because rehydrate replays up to 60 of
# them. The stored history is left untouched; only the copy put back into a
# fresh session's buffer is cleaned.
_PET_NAMES = re.compile(r"\b(baby|babe|babu|bb|jaan|jaanu|sweetheart|sweetie|darling|honey|cutie)\b",
                        re.I)


def _drop_pet_names(text: str) -> str:
    return _PET_NAMES.sub("boss", text or "")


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
    girl_chat: bool = False  # said to another girl or the group: leaves the buffer on a switch
    synthetic: bool = False  # a prompt the bot made up (check-in), not Owner speaking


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
        # Persistent persona overlay for this chat (e.g. "sparring").
        # Survives across turns (Session lives per chat_id). None = default.
        self.persona_mode: Optional[str] = None
        # Conversation mode for this chat. "chat" is the default: Zara is
        # talking, not working, so she gets a much smaller tool block and the
        # delegation guards stay out of the way. "task" is the full working
        # set — every always-on tool plus the guards that force real
        # delegation and stop her claiming work she didn't do.
        #
        # Two ways in: the user pins it with the ``set_mode`` skill
        # ("task mode" / "chat mode"), or a single work-shaped turn flips it
        # for that turn only (see gateway._classify_turn_mode). Pinning wins.
        #
        # Why: the always-on tool block is ~27k of the ~29k system prompt and
        # costs +0.70s on EVERY llm call (measured 2026-08-05). Casual turns
        # were paying for 53 tools to say hello.
        self.mode: str = "chat"
        # When set, the model is only shown these tools (standing jobs, quiet
        # autonomy). CallContext.extras["tool_allowlist"] enforces the same set.
        self.tool_allowlist: Optional[frozenset] = None
        self.model_override: Optional[str] = None
        # The mode actually in force for the CURRENT turn, set by the gateway
        # before the loop runs. None = fall back to self.mode.
        self.active_mode: Optional[str] = None
        # How many more turns should stay in task mode after a work turn.
        # A work conversation continues in follow-ups that carry no work
        # words of their own — "ok so what would you change?" was dropping
        # straight back to chat mid-investigation, losing the full toolset
        # exactly when it was still needed. Set by _classify_turn_mode,
        # decremented each turn, and cleared by a clearly casual message.
        self.task_sticky: int = 0
        # Who is talking in this chat: None = Zara (the default), a girl's name,
        # or "all" for the group chat. While a girl or the group is talking,
        # Zara's memory is neither shown to them nor written to; each girl
        # keeps her own notes instead (core/group_chat.py).
        self.active_persona: Optional[str] = None
        # Sticky per-chat toggle: when True, Zara's replies to TEXT messages
        # are also sent as a voice note (voice notes already get voice
        # replies regardless). Flipped by the ``set_voice_mode`` skill
        # ("talk to me" / "voice mode on"). Read by main_v2's send path.
        self.voice_mode: bool = False
        # Sticky per-chat STT language for incoming voice notes:
        #   "auto" (try both, pick by confidence — unreliable across langs),
        #   "hi"   (force Hindi model), "en" (force English model).
        # Set via the set_stt_language skill ("hindi mode" / "english mode").
        # Two small single-language Vosk models can't reliably auto-detect,
        # so the explicit modes are the dependable path.
        self.stt_lang: str = "auto"
        # When Owner last asked for a new chat (/reset). Saved with the sticky
        # modes so nothing older is reloaded by any process.
        self.reset_at: float = 0.0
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
        turn = BufferedTurn(user_text=user_text, user_ts=time.time(),
                            girl_chat=girl_chat_on(self))
        self._turns.append(turn)
        return turn

    def drop_girl_turns(self) -> int:
        """Forget girl/group turns when the persona changes. Left in the buffer
        they would feed Zara's replies, and those replies do get saved."""
        kept = [t for t in self._turns if not t.girl_chat]
        dropped = len(self._turns) - len(kept)
        self._turns.clear()
        self._turns.extend(kept)
        return dropped

    def recent_turns(self, limit: int | None = None) -> list[BufferedTurn]:
        if limit is None:
            return list(self._turns)
        return list(self._turns)[-limit:]

    def rehydrate(self, pairs: list[tuple[str, str]]) -> int:
        """Pre-fill the conversation buffer from stored ``(role, content)``
        pairs (newest last) after a restart, so the live thread continues
        instead of resetting to a cold default voice.

        Folds the flat role-tagged stream into BufferedTurns: a ``user``
        entry opens a turn; the following ``assistant`` entry completes
        it. Consecutive same-role entries (e.g. two user messages in a
        row, or a stray assistant ping) each get their own turn so
        nothing is dropped. The deque's ``maxlen`` trims to the buffer
        cap automatically. Idempotent only in the sense that it appends —
        call once, on cold session creation. Returns turns added.
        """
        cur: Optional[BufferedTurn] = None
        added = 0
        for item in pairs:
            # Accepts (role, content) for back-compat and (role, content, ts).
            # Without a real ts every rehydrated turn looked like it had just
            # been said, so the model replayed days-old context as current.
            if len(item) >= 3:
                role, content, ts = item[0], item[1], float(item[2] or 0.0)
            else:
                role, content, ts = item[0], item[1], 0.0
            if not content:
                continue
            if role == "user":
                cur = BufferedTurn(user_text=content, user_ts=ts)
                self._turns.append(cur)
                added += 1
            else:  # assistant (or anything non-user)
                if cur is None or cur.assistant_text:
                    cur = BufferedTurn(user_text="", user_ts=ts)
                    self._turns.append(cur)
                    added += 1
                cur.assistant_text = _drop_pet_names(content)
                cur.assistant_ts = ts
        return added

    def note_assistant(self, text: str) -> None:
        """Append an assistant-side note turn with no matching user
        message — for out-of-band events the orchestrator must see in
        its history window but that did not arrive as a normal user
        turn (e.g. a sub-agent completing in the background). Without
        this, a warm session only ever holds the earlier "Started
        <agent>... running" turn and the model correctly infers the
        agent is STILL running, reporting a finished task as
        in-progress. The deque maxlen trims automatically."""
        if not text:
            return
        self._turns.append(BufferedTurn(
            user_text="", user_ts=0.0, assistant_text=text,
            assistant_ts=time.time()))

    def start_over(self) -> None:
        """Drop the working conversation. Sticky modes and settings stay."""
        self._turns.clear()
        self.task_sticky = 0

    def mark_synthetic(self, prompt: str) -> None:
        """The newest turn with this text was a made-up prompt, not something
        Owner said. It stays in the buffer but never counts as him being
        active. Matched by text: a real message handled while the prompt's
        turn was running is appended after it and must not be flagged."""
        for t in reversed(self._turns):
            if t.user_text == prompt and not t.synthetic:
                t.synthetic = True
                return

    def append_turns(self, turns: list[BufferedTurn]) -> None:
        self._turns.extend(turns)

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

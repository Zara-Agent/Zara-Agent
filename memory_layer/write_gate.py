"""memory_layer/write_gate.py — PII-aware write approval flow.

The write gate intercepts the user→assistant stream. For every turn
where the *user text* contains PII that would block a write, the gate
offers the user a chance to approve the redacted version. The agent
keeps replying; the write is deferred until the user answers.

Flow per turn:

  1. ``offer(user_text, assistant_text)`` is called AFTER the LLM
     generates a reply. It scans the user text. If clean, the turn
     is written immediately via ``store.append_turn`` (both user
     and assistant lines). If dirty, the turn is held back and a
     single question is returned asking for ``/y`` (yes) or ``/n``
     (no).
  2. On the NEXT user turn, ``resolve(user_text)`` is called BEFORE
     the LLM. If the user said ``y``/``yes``, the pending turn is
     redacted and written. If ``n``/``no``, it's discarded. If
     anything else (e.g. a new question), the pending turn is
     still held (we don't auto-discard — the operator might come
     back to it).

The pending turn is stored on the :class:`WriteGate` instance. One
instance per session/chat.

The store is the only place we call ``append_turn`` on. The
:class:`memory_layer.pii.scan` is the source of truth for "is this
dirty?" — the gate does not invent its own policy.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Optional

from .pii import redact, scan
from .store import IndexEntry, Store


# approval / denial words (whole word, case-insensitive)
_APPROVE = re.compile(r"^\s*(?:y|yes|yep|yeah|sure|ok|okay)\s*[.!]?\s*$", re.IGNORECASE)
_DENY = re.compile(r"^\s*(?:n|no|nope|nah|never|cancel)\s*[.!]?\s*$", re.IGNORECASE)


@dataclass
class _PendingTurn:
    """A turn held back from writing because the user text had PII."""
    day: str
    ts_iso: str
    user_text: str
    assistant_text: str
    pii_spans: list[dict] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)


class WriteGate:
    """Per-session PII approval flow.

    Parameters
    ----------
    store
        A :class:`memory_layer.store.Store` instance. Must be open.
    session_id
        A stable identifier for the conversation (e.g. the chat_id).
        Used to key the in-memory pending state. The store itself
        doesn't need this.
    approval_word, denial_word
        Override the regex-based matchers. Currently unused (the
        public API is the regex above), but kept for future
        extensions.
    """

    def __init__(
        self,
        store: Store,
        session_id: int | str,
        *,
        approval_word: str = "yes",
        denial_word: str = "no",
        mode: Optional[str] = None,
    ):
        self.store = store
        self.session_id = session_id
        self.approval_word = approval_word
        self.denial_word = denial_word
        self._pending: Optional[_PendingTurn] = None
        # PII handling mode (env ZARA_PII_MODE overrides; default 'redact'):
        #   'redact' — silently write a redacted version, no prompt (default)
        #   'drop'   — silently drop the dirty turn, no prompt
        #   'ask'    — hold it and prompt the user yes/no (the old behavior)
        import os as _os
        self.mode = (mode or _os.environ.get("ZARA_PII_MODE", "redact")).lower()

    # ---- properties ----

    @property
    def has_pending(self) -> bool:
        return self._pending is not None

    def pending_summary(self) -> str:
        """A short human-readable description of the held-back turn.
        Used by the /memory diagnostics handler (Phase 10)."""
        p = self._pending
        if p is None:
            return ""
        ts = p.ts_iso[-8:] if len(p.ts_iso) >= 8 else p.ts_iso
        return (
            f"{p.day} {ts} user (PII, awaiting approval, "
            f"{len(p.pii_spans)} span(s))"
        )

    # ---- write path ----

    def _write_assistant(self, day: str, text: str) -> None:
        """Write the assistant half of a turn — unless there is nothing to
        write.

        A blank ``assistant_text`` is not a reply. It is what a client that
        hung up, an empty completion or a swallowed upstream error leaves
        behind, and storing it produces the ``## HH:MM:SS — assistant`` +
        ``>`` blocks that read as though she had answered (10 such rows, 4 of
        them on 2026-09-21). The user half is still written — he did say
        something, and that is the half with any content in it.

        ``core/android_agent.py`` has guarded this on the v1 path for a while;
        this gate, the v2 path, never did.
        """
        if not (text or "").strip():
            return
        # Same PII filter as the user half: a reply often repeats it.
        text = redact(text, scan(text))
        self.store.append_turn(day, _now_iso(), "assistant", text)

    def offer(self, user_text: str, assistant_text: str) -> tuple[bool, str]:
        """Called AFTER the LLM produces a reply. Tries to write the
        turn. Returns ``(was_blocked, message_to_user)``.

        If the user text is clean, the turn is written immediately and
        ``was_blocked=False``, ``message_to_user=""``.

        If the user text has PII, the turn is held back and
        ``was_blocked=True`` with a message asking for ``/y`` or ``/n``
        on the next turn. Any previous pending turn is *discarded*
        (the user moved on) — we don't queue pending turns.
        """
        scan_result = scan(user_text)
        ts_iso = _now_iso()
        day = ts_iso[:10]
        if scan_result.clean:
            # write immediately
            self.store.append_turn(day, ts_iso, "user", user_text)
            self._write_assistant(day, assistant_text)
            # any previous pending turn is now stale (the user moved
            # on with a clean turn) — discard it
            if self._pending is not None:
                self._pending = None
            return False, ""

        # Dirty turn.  Behavior depends on mode (default 'redact').
        if self.mode == "redact":
            # Silently write a redacted version — no prompt.  The raw PII
            # never reaches long-term memory; the conversation context is
            # still captured.
            redacted_user = redact(user_text, scan_result)
            self.store.append_turn(day, ts_iso, "user", redacted_user)
            self._write_assistant(day, assistant_text)
            self._pending = None
            return False, ""
        if self.mode == "drop":
            # Silently drop the whole turn — no prompt, nothing written.
            self._pending = None
            return False, ""

        # mode == 'ask' (legacy): hold the turn and prompt yes/no.
        self._pending = _PendingTurn(
            day=day,
            ts_iso=ts_iso,
            user_text=user_text,
            assistant_text=assistant_text,
            pii_spans=[
                {"kind": s.kind.value, "start": s.start, "end": s.end, "value": s.value}
                for s in scan_result.spans
            ],
        )
        msg = (
            "⚠️ that message has PII (email/phone/name). "
            "i'm holding it back from the long-term memory. "
            "reply **yes** to write a redacted version, **no** to drop it."
        )
        return True, msg

    # ---- read path ----

    def resolve(self, user_text: str) -> bool:
        """Called at the start of the NEXT turn, BEFORE the LLM. If
        the user approves or denies the pending turn, apply and
        return True. Otherwise return False (caller proceeds normally
        with the new turn).

        We never discard a pending turn automatically — the operator
        might come back to it. We only act on a clear yes/no.
        """
        if self._pending is None:
            return False
        if _APPROVE.match(user_text):
            # redact the user text, write both lines
            p = self._pending
            scan_result = scan(p.user_text)
            redacted_user = redact(p.user_text, scan_result) if not scan_result.clean else p.user_text
            self.store.append_turn(p.day, p.ts_iso, "user", redacted_user)
            self._write_assistant(p.day, p.assistant_text)
            self._pending = None
            return True
        if _DENY.match(user_text):
            self._pending = None
            return True
        # not a yes/no — leave the pending turn in place
        return False


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    """Return UTC timestamp in the same format we use for turn writes:
    ``YYYY-MM-DDTHH:MM:SS`` (no tz, no microseconds).  We use time.gmtime
    to stay consistent with audit.now_iso() minus the trailing 'Z'."""
    import datetime as _dt
    # 2026-07-29: local, NOT utcnow(). core/android_agent.py stamps turns
    # with local time; mixing the two made v2-written turns sort 5.5h in
    # the past, so recent_turn_pairs() buried them behind older ones.
    return _dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")

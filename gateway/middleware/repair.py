"""Repair a transcript before the model sees it.

Two problems, both from the same cause: a turn can end mid-flight (crash,
restart, timeout, the user sending another message) and whatever was
half-finished gets persisted and rehydrated into the NEXT turn.

1. Dangling tool calls -- an assistant message containing a <tool_call>
   block with no tool result after it. The model reads that as "I called
   this and never found out what happened", and small models routinely
   resolve the ambiguity by inventing the result. That is one of the
   documented sources of Zara claiming success on work that never ran.

2. Leaked tool-call blocks in stored assistant text. `run_turn` strips
   these before sending to the user, but the raw text with the block
   intact is what gets stored, so it comes back on rehydration and
   invites the model to imitate the format mid-prose.

Both are repaired by annotation, never deletion: the turn is rewritten to
say plainly that the call did not complete. Deleting history would hide the
gap; naming it lets the model reason about it.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Optional

from . import Middleware, TurnContext

logger = logging.getLogger(__name__)

_TOOL_CALL_RE = re.compile(r"<tool_call>.*?</tool_call>", re.S | re.I)
_UNCLOSED_RE = re.compile(r"<tool_call>(?!.*?</tool_call>).*\Z", re.S | re.I)

NOTE = ("\n[note: a tool call in this earlier turn never returned a result — "
        "it was interrupted. Do not assume it succeeded; if it still matters, "
        "call the tool again.]")


class RepairMiddleware(Middleware):
    """Annotate interrupted tool calls in rehydrated history."""

    name = "repair"

    def before_turn(self, tc: TurnContext) -> None:
        msgs = tc.messages
        repaired = 0
        for i, m in enumerate(msgs):
            text = getattr(m, "content", None)
            if not isinstance(text, str) or "<tool_call>" not in text.lower():
                continue
            # Only assistant turns carry tool calls.
            if type(m).__name__ not in ("AssistantMessage",):
                continue
            # Did a tool result follow this message before the next
            # assistant/user turn? If so the call completed and is fine.
            answered = False
            for later in msgs[i + 1:]:
                kind = type(later).__name__
                if kind == "ToolMessage":
                    answered = True
                    break
                if kind in ("AssistantMessage", "UserMessage"):
                    break
            if answered:
                continue
            cleaned = _TOOL_CALL_RE.sub("", text)
            cleaned = _UNCLOSED_RE.sub("", cleaned).strip()
            try:
                m.content = (cleaned + NOTE) if cleaned else NOTE.strip()
                repaired += 1
            except Exception as e:  # frozen dataclass etc. -- skip, don't die
                logger.warning("repair: could not rewrite message: %s", e)
        if repaired:
            logger.info("repair: annotated %d interrupted tool call(s) "
                        "in rehydrated history (chat=%s)",
                        repaired, tc.chat_id)
            tc.meta["repaired"] = repaired


__all__ = ["RepairMiddleware"]

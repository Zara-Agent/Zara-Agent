"""Keep a turn inside its context window, on our terms rather than Ollama's.

Ollama does not error when a prompt exceeds `num_ctx` -- it silently drops
tokens from the FRONT. Zara's prompt is [system][history][user], so what
gets dropped first is her system prompt and her earliest memory of the
conversation, with nothing logged. Users see it as amnesia; the log shows a
normal turn.

This middleware measures the prompt before every model call and, if it is
over budget, drops the OLDEST history turns first -- never the system
message, never the current user message, never the most recent exchanges --
and leaves an explicit marker where the drop happened. Same outcome Ollama
would have forced, except: we choose what goes, the recent context survives,
and it is written down.

Budget is in characters, not tokens, deliberately. There is no tokenizer for
these models on the Pi, and a chars/4 approximation with a safety margin is
both cheap and good enough for a guard rail. `chars_per_token` is settable
for models whose ratio is very different.

An LLM-based summary of the dropped span is the obvious next step, but it
costs a model call inside every long turn and needs its own latency budget;
this lands the safe deterministic half first.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from . import Middleware, TurnContext

logger = logging.getLogger(__name__)

MARKER = ("[earlier messages in this conversation were dropped to fit the "
          "context window — {n} turn(s), about {chars:,} characters. If you "
          "need something from before this point, say so rather than "
          "guessing.]")


def _text_of(m: Any) -> str:
    c = getattr(m, "content", "")
    return c if isinstance(c, str) else str(c)


class TrimMiddleware(Middleware):
    name = "trim"

    def __init__(self, chars_per_token: float = 3.5, reserve_tokens: int = 1024,
                 min_keep_recent: int = 4):
        self.cpt = chars_per_token
        self.reserve = reserve_tokens
        self.min_keep_recent = min_keep_recent

    def _budget_chars(self, tc: TurnContext) -> int:
        usable = max(int(tc.num_ctx) - self.reserve, 512)
        return int(usable * self.cpt)

    def before_model(self, tc: TurnContext) -> None:
        msgs = tc.messages
        if len(msgs) < 3:
            return
        budget = self._budget_chars(tc)
        total = sum(len(_text_of(m)) for m in msgs)
        if total <= budget:
            return

        # Never touch index 0 (system) or the tail we promised to keep.
        # Walk forward from index 1 dropping whole messages until we fit.
        head_keep = 1
        tail_keep = max(self.min_keep_recent, 1)
        if len(msgs) <= head_keep + tail_keep:
            return  # nothing safe to drop; let it through rather than
            # mangling a short conversation

        droppable = msgs[head_keep:len(msgs) - tail_keep]
        dropped, freed = 0, 0
        for m in droppable:
            if total - freed <= budget:
                break
            freed += len(_text_of(m))
            dropped += 1
        if not dropped:
            return

        marker_cls = type(msgs[head_keep])
        try:
            marker = marker_cls(content=MARKER.format(n=dropped, chars=freed))
        except Exception:
            marker = None

        kept = msgs[:head_keep] + ([marker] if marker is not None else []) \
            + msgs[head_keep + dropped:]
        msgs[:] = kept

        logger.warning(
            "trim: dropped %d old message(s) (~%d chars) to fit num_ctx=%s "
            "(chat=%s). Ollama would have dropped these silently, and the "
            "system prompt with them.",
            dropped, freed, tc.num_ctx, tc.chat_id)
        tc.meta["trimmed"] = tc.meta.get("trimmed", 0) + dropped


__all__ = ["TrimMiddleware"]

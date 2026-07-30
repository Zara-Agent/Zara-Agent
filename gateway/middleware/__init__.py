"""Middleware layer for the gateway agent loop.

Why this exists
---------------
`AgentLoop.run_turn` had grown to ~330 lines carrying every cross-cutting
concern inline: failure-honesty enforcement, tool-error logging, path
resolution, health recording, status pushes. Each new concern landed in a
different file -- honesty in agent_loop, the fabrication guard in
ml_intern_agent, redaction in memory_layer/consolidation -- so there was no
one place to look when a turn misbehaved, and bugs hid in the gaps (the
2026-07-30 group double-reply and the glm tool-name parse bug both did).

This gives those concerns one home and one ordering.

The contract
------------
Four hooks, deliberately few:

    before_turn(tc)                       once, before the round loop
    before_model(tc)                      each round, before the LLM call
    after_tool(tc, call, content, ok)     each tool result, may rewrite it
    after_turn(tc, final_text) -> str     once, may rewrite the reply

`before_*` hooks run in registration order; `after_*` hooks run in reverse,
so a middleware wraps the ones registered after it (standard onion order).
A middleware that raises is logged and skipped -- one broken middleware must
not take down a conversation. That is a deliberate choice: this layer is
infrastructure, and infrastructure that can brick the assistant is worse
than infrastructure that degrades.

Deliberately NOT here (yet): an around-style `wrap_model_call`. It is more
powerful -- it can short-circuit or retry -- but it complicates every
middleware's signature, and nothing needed today requires it. Revisit with
the full redesign.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)


@dataclass
class TurnContext:
    """Everything a middleware may read or mutate for one turn.

    `messages` is the live list the loop is building -- mutating it in
    `before_turn` or `before_model` changes what the model sees. `meta` is
    free scratch space so middlewares can pass notes to each other without
    widening this dataclass.
    """

    session: Any
    messages: list
    model: str = ""
    num_ctx: int = 8192
    rounds: int = 0
    errors: list[str] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    @property
    def chat_id(self) -> Any:
        return getattr(self.session, "chat_id", None)


class Middleware:
    """Base class. Override only the hooks you need; the defaults are no-ops.

    Hooks may be sync or async -- the runner awaits anything awaitable, so
    a middleware that needs no I/O can stay a plain function.
    """

    name: str = "middleware"

    def before_turn(self, tc: TurnContext) -> None:
        """Called once before the round loop. Mutate `tc.messages` freely."""

    def before_model(self, tc: TurnContext) -> None:
        """Called each round immediately before the LLM request is built."""

    def after_tool(self, tc: TurnContext, call: Any, content: Any,
                   ok: bool) -> Optional[tuple[Any, bool]]:
        """Called for each tool result before it is serialized for the model.

        Return `(content, ok)` to replace them, or None to leave as-is.
        """
        return None

    def after_turn(self, tc: TurnContext, final_text: str) -> Optional[str]:
        """Called once with the final reply. Return a string to replace it."""
        return None


async def _maybe_await(value: Any) -> Any:
    if hasattr(value, "__await__"):
        return await value
    return value


class MiddlewareChain:
    """Runs a list of middlewares in onion order, isolating failures."""

    def __init__(self, middlewares: Optional[list[Middleware]] = None):
        self.middlewares: list[Middleware] = list(middlewares or [])

    def add(self, mw: Middleware) -> "MiddlewareChain":
        self.middlewares.append(mw)
        return self

    def __len__(self) -> int:
        return len(self.middlewares)

    def _log_failure(self, mw: Middleware, hook: str, exc: Exception) -> None:
        # Never re-raise. A middleware bug degrades one concern; letting it
        # propagate would drop the user's whole message.
        logger.warning("middleware %r failed in %s: %s: %s",
                       getattr(mw, "name", mw), hook,
                       type(exc).__name__, exc)

    async def before_turn(self, tc: TurnContext) -> None:
        for mw in self.middlewares:
            try:
                await _maybe_await(mw.before_turn(tc))
            except Exception as e:
                self._log_failure(mw, "before_turn", e)

    async def before_model(self, tc: TurnContext) -> None:
        for mw in self.middlewares:
            try:
                await _maybe_await(mw.before_model(tc))
            except Exception as e:
                self._log_failure(mw, "before_model", e)

    async def after_tool(self, tc: TurnContext, call: Any, content: Any,
                         ok: bool) -> tuple[Any, bool]:
        for mw in reversed(self.middlewares):
            try:
                out = await _maybe_await(mw.after_tool(tc, call, content, ok))
            except Exception as e:
                self._log_failure(mw, "after_tool", e)
                continue
            if out is not None:
                content, ok = out
        return content, ok

    async def after_turn(self, tc: TurnContext, final_text: str) -> str:
        for mw in reversed(self.middlewares):
            try:
                out = await _maybe_await(mw.after_turn(tc, final_text))
            except Exception as e:
                self._log_failure(mw, "after_turn", e)
                continue
            if isinstance(out, str):
                final_text = out
        return final_text


__all__ = ["TurnContext", "Middleware", "MiddlewareChain"]

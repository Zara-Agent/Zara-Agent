"""
skill — the atomic unit of agent capability.

A Skill wraps a Python callable with:
  - a stable name (the tool name the model sees)
  - a description (one-line purpose)
  - a JSON-Schema for its arguments
  - optional category tag, version, source file (for hot-reload)
  - optional always-on flag (in the system prompt every turn)
            vs long-tail (only via search_tools)

The skill's `call(args, ctx)` runs the function with a Context object
that exposes the Gateway to the tool.  This is how a tool like
`send_message` reaches the Telegram client without a global — and how
a future tool like `recall_memory` can reach the Session without one.
"""

from __future__ import annotations

import asyncio
import inspect
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional


# ---------------------------------------------------------------------------
# Call context
# ---------------------------------------------------------------------------

@dataclass
class CallContext:
    """Passed to every Skill.call().

    Provides access to the Gateway, the active Session, the LLM client,
    and the active chat_id.  Tools that don't need these just ignore the
    ctx argument.
    """
    gateway: Any = None       # gateway.Gateway (avoid import cycle)
    session: Any = None       # gateway.session.Session
    chat_id: Optional[int] = None
    # The id of the incoming message this turn is responding to. Lets
    # tools that act ON that message (e.g. send_reaction) target it
    # instead of the model guessing an id. None when not message-driven
    # (autonomy ticks, PWA, tests).
    message_id: Optional[int] = None
    extras: dict[str, Any] = field(default_factory=dict)
    # status_queue: the agent_loop pushes "I'm doing X" / "X done" strings
    # here during a turn.  The UI (main_v2._with_thinking) drains it and
    # edits the spinner.  Optional — if None, the agent_loop skips pushes
    # (test runs, callers that don't show a spinner).
    status_queue: Optional[asyncio.Queue] = None


# ---------------------------------------------------------------------------
# Skill
# ---------------------------------------------------------------------------

@dataclass
class Skill:
    """A registered tool.

    `fn` may be sync or async.  It receives the validated args dict plus
    an optional CallContext.  Return value can be anything JSON-serializable
    (will be coerced by protocol.serialize).
    """
    name: str
    description: str
    parameters: dict[str, Any]   # JSON Schema fragment
    fn: Callable[..., Any]
    required: list[str] = field(default_factory=list)
    category: str = "general"
    source: Optional[str] = None   # file path, for hot-reload
    always_on: bool = True         # in system prompt every turn?
    version: int = 1
    tags: list[str] = field(default_factory=list)
    # Genealogy: if this skill was evolved from another, `parent` is
    # the parent's name.  `children` are filled in by the registry on
    # add() so callers can walk the lineage either direction.
    parent: Optional[str] = None
    children: list[str] = field(default_factory=list)
    evolved_at: Optional[float] = None  # ts of the mutation that created it

    def __post_init__(self):
        if not self.name or not self.name.replace("_", "").isalnum():
            raise ValueError(f"invalid skill name: {self.name!r}")
        if not self.parameters.get("type"):
            # default to object schema
            self.parameters.setdefault("type", "object")
        if "properties" not in self.parameters:
            self.parameters["properties"] = {}

    # ---- dispatch ----

    async def call(self, args: dict[str, Any], ctx: Optional[CallContext] = None) -> Any:
        """Invoke fn(args, ctx=ctx).  Sync and async both work."""
        try:
            result = self.fn(args, ctx=ctx) if _takes_ctx(self.fn) else self.fn(args)
        except TypeError:
            # maybe the function is (args) only
            result = self.fn(args)
        if inspect.iscoroutine(result):
            result = await result
        return result

    # ---- introspection ----

    def spec(self) -> dict[str, Any]:
        """The full tool spec for the system prompt."""
        # If the user put 'required' inside the parameters dict, use that;
        # otherwise fall back to the dataclass field.
        params = self.parameters or {}
        required = params.get("required", self.required)
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": params.get("properties", {}),
                "required": required,
            },
        }

    def short_desc(self) -> str:
        return f"{self.name} — {self.description}"


def _takes_ctx(fn: Callable) -> bool:
    """Does fn accept a `ctx` keyword?  Detected by signature inspection."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for p in sig.parameters.values():
        if p.name == "ctx" or p.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False

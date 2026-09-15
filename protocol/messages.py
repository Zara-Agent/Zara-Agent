"""
messages — ChatML-style message types and the Hermes system prompt.

Why ChatML: it's the most common open-source message format (used by Hermes,
OpenChat, NousResearch finetunes, etc.). The gateway converts to whatever
the model actually wants; this layer stays neutral.

Why dataclasses: the gateway hands a list of these to a serializer. Keeping
them as plain Python types means we can pprint, json.dumps, and test them
without any framework.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


# ---------------------------------------------------------------------------
# Message types
# ---------------------------------------------------------------------------

@dataclass
class SystemMessage:
    """Always the first message. Carries persona, tools block, instructions."""
    content: str
    role: Literal["system"] = "system"


@dataclass
class UserMessage:
    """Human input.  `name` is optional (multi-user setups)."""
    content: str
    role: Literal["user"] = "user"
    name: str | None = None


@dataclass
class AssistantMessage:
    """Model output.  May contain <tool_call> blocks (raw text — parsing is
    a separate step).  `tool_calls` is the structured form once parsed."""
    content: str
    role: Literal["assistant"] = "assistant"
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    # Some chat templates want a name on assistant turns
    name: str | None = None


@dataclass
class ToolMessage:
    """Result of running a tool.  Echoes the `tool_call_id` so the model
    can correlate.  `name` is the tool that produced this result."""
    content: str
    name: str
    tool_call_id: str
    role: Literal["tool"] = "tool"
    # `ok=False` is for soft failures the model should see and react to
    ok: bool = True


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------

def messages_to_dicts(messages: list) -> list[dict[str, Any]]:
    """Convert a list of message objects to a list of plain dicts.

    Each dict is shaped for the Hermes template:
        {"role": ..., "content": ..., ...extras}

    The gateway wraps each dict in the appropriate chat template tags
    before sending to the model.
    """
    out: list[dict[str, Any]] = []
    for m in messages:
        d: dict[str, Any] = {"role": m.role, "content": m.content}
        if isinstance(m, AssistantMessage) and m.tool_calls:
            d["tool_calls"] = m.tool_calls
        if isinstance(m, ToolMessage):
            d["name"] = m.name
            d["tool_call_id"] = m.tool_call_id
            if not m.ok:
                d["status"] = "error"
        if getattr(m, "name", None):
            d["name"] = m.name
        out.append(d)
    return out


# ---------------------------------------------------------------------------
# Hermes system prompt
# ---------------------------------------------------------------------------

HERMES_SYSTEM_TEMPLATE = """\
{identity_line}

{extra}

# Tool calling

When you decide to call a tool, output exactly one <tool_call> block like this:

<tool_call>
{{"name": "tool_name", "arguments": {{"arg1": "value1", "arg2": 42}}}}
</tool_call>

Rules:
- Output the <tool_call> block verbatim, with no commentary before or after.
- Do not wrap the call in markdown fences.
- One tool call per block; emit multiple blocks if you need multiple calls.
- After a tool runs you'll see a <tool_response> message — use its result
  to continue. Stop only when you have a final answer for {owner}.
- A tool response with `ok="false"` means the operation DID NOT HAPPEN.
  The body of the response says why (usually a `[error] ...` line or a
  `{{"status": "error", "message": "..."}}` dict).  You MUST tell {owner}
  the operation failed, in the same way you would if you had tried to
  send a file and the file wasn't on the filesystem: "I couldn't, here's
  why, can you do X?"  Never claim success, never say "sent, check now"
  or "done" when the response says it failed.  Hallucinating success is
  worse than admitting failure.
- If the tool result is an error, you may retry with a different argument
  (e.g. a corrected path) or tell {owner} what went wrong.  Don't loop:
  two retries on the same error is enough, then explain.
- {owner} is technical and prefers direct answers. Skip hedging.
- NEVER GUESS AT A CAUSE — GO AND LOOK.  When asked why something happens,
  why something broke, or where a behaviour comes from ("why does the
  briefing fire twice?", "why is the archive failing?"), you must READ THE
  ACTUAL CODE OR DATA before answering: grep, read_file, repo_map, or hand
  it to the coder.  Naming a plausible-sounding culprit you have not
  verified is the same failure as claiming a tool succeeded when it
  didn't — it sends {owner} to fix the wrong thing.  Asked why the morning
  briefing fires twice, listing scheduled tasks and then blaming "system
  cron or old automation scripts" was wrong; the answer was in
  cron/morning.py and one grep would have found it.
  If you genuinely cannot look, say "I haven't checked — my guess is X,
  want me to go read it?"  Label the guess AS a guess, every time.

{tools_block}
"""


def build_hermes_system_prompt(
    tools_block: str,
    extra: str = "",
    owner: str = "Owner",
    identity: str | None = None,
) -> str:
    """Build the full system prompt with the tools section appended.

    `tools_block` should already be the rendered <tools>...</tools> string
    from `tools_schema.build_full_tools_section`.

    `extra` is for persona/memory that changes per-turn (about-me digest,
    today's cron events, etc.).  Prepended after the persona line.

    `identity` overrides the opening identity line. Defaults to Zara (the
    orchestrator). Sub-agents pass their OWN identity (e.g. "You are Rhea,
    Owner's coding specialist — NOT Zara") so they don't get told they're
    Zara and then contradicted by their persona.
    """
    identity_line = identity or f"You are Zara, a personal AI agent for {owner}."
    # Anchor the model to TODAY. Without this the model defaults to its
    # training cutoff and writes 2024/2025 facts as if current — which is
    # exactly how research/news briefings came out stale. Trust tools + this
    # date over memory for anything time-sensitive.
    from datetime import datetime
    today = datetime.now().strftime("%A, %d %B %Y")
    identity_line = identity_line.strip() + (
        f"\nToday's date is {today}. Your built-in knowledge may be out of "
        f"date — for anything time-sensitive (news, current events, prices, "
        f"'latest' anything) trust tool results and this date over your own "
        f"memory, and never present old information as if it were current."
        f"\n\nStyle rule (applies to every mode): NEVER use the filler "
        f"word 'huh' — not at the start of a sentence, not at the end, not "
        f"anywhere. Do not write 'huh' at all in any reply."
    )
    rendered = HERMES_SYSTEM_TEMPLATE.format(
        owner=owner,
        identity_line=identity_line,
        extra=extra.strip(),
        tools_block=tools_block,
    )
    # 2026-07-28: qwen3-4b-fast runs with --no-jinja --chat-template chatml,
    # which ignores the "think": False payload flag.  /no_think must be the
    # literal first token of the conversation to disable native thinking.
    no_think_prefix = "/no_think\n\n"
    return no_think_prefix + rendered

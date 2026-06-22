"""
agent_loop — the main turn loop.

The loop is the heart of the gateway.  One call to `run_turn(text)` does:

  1. Begin a turn in the session
  2. Build the system prompt (tools + persona + session context)
  3. Build the messages list (session history + new user turn)
  4. Send to LLM
  5. Parse the response for tool_calls
  6. If no tool calls -> return the assistant text.  Done.
  7. Validate each tool call (protocol.validator)
  8. If validation fails -> inject a reprompt message, goto 4
  9. Execute all valid tool calls in parallel
 10. Append tool results to messages
 11. Update the session with what happened
 12. Goto 4 (LLM continues with results)

The loop has a hard cap on tool-call rounds (default 8) to prevent
infinite loops when a tool keeps failing.

The LLM is abstracted via a `LLMClient` interface — production uses
Ollama, tests use a mock that returns canned responses.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

from protocol import (
    SystemMessage, UserMessage, AssistantMessage, ToolMessage,
    messages_to_dicts, build_hermes_system_prompt,
    tools_to_block,
    parse, ToolCall,
    serialize_tool_result,
    validate_call, ValidationResult,
    error_reprompt_message,
)
from .registry import SkillRegistry
from .session import Session
from .skill import CallContext
from .status import status_for_call, status_for_result


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# LLM client interface
# ---------------------------------------------------------------------------

@dataclass
class LLMRequest:
    model: str
    messages: list[dict[str, Any]]
    options: dict[str, Any] = field(default_factory=dict)
    stream: bool = False


@dataclass
class LLMResponse:
    content: str
    tool_calls_raw: list[dict[str, Any]] = field(default_factory=list)
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    duration_ms: int = 0


# Callable shape: async (request) -> LLMResponse
LLMCallable = Callable[[LLMRequest], Awaitable[LLMResponse]]


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@dataclass
class TurnResult:
    """What run_turn returns: the final assistant text, what tools were
    called, how many LLM rounds, and any errors."""
    assistant_text: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    rounds: int = 1
    duration_ms: int = 0
    errors: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------

class AgentLoop:
    def __init__(
        self,
        registry: SkillRegistry,
        llm: LLMCallable,
        *,
        model: str = "zara-local",
        temperature: float = 0.7,
        num_ctx: int = 8192,
        max_tool_rounds: int = 8,
        owner: str = "Owner",
        persona: str | Callable[[int], str] = "",
        bootstrap_store: Any = None,
    ):
        self.registry = registry
        self.llm = llm
        self.model = model
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.max_tool_rounds = max_tool_rounds
        self.owner = owner
        self.persona = persona
        self.bootstrap_store = bootstrap_store

    # ---- public ----

    async def run_turn(
        self,
        session: Session,
        user_text: str,
        *,
        ctx: Optional[CallContext] = None,
    ) -> TurnResult:
        """Run one conversational turn.  Returns the final assistant text
        and metadata about what happened."""
        started = time.time()
        turn = session.begin_turn(user_text)

        # Status queue: the UI (_with_thinking) reads from this and
        # edits the spinner to show what the agent is doing.  Skipped
        # silently if the caller's ctx didn't supply one.
        status_q: Optional[asyncio.Queue] = (
            ctx.status_queue if ctx is not None else None
        )

        # Build initial messages
        messages: list = []
        messages.append(self._build_system_message(session))
        # Prior turns (user + assistant) as chat history
        for prev in session.recent_turns()[:-1]:  # exclude the one we just started
            if prev.user_text:
                messages.append(UserMessage(content=prev.user_text))
            if prev.assistant_text:
                messages.append(AssistantMessage(content=prev.assistant_text))
        messages.append(UserMessage(content=user_text))

        rounds = 0
        all_tool_calls: list[dict[str, Any]] = []
        errors: list[str] = []
        final_text = ""

        while rounds < self.max_tool_rounds:
            rounds += 1
            # Call the LLM
            req = LLMRequest(
                model=self.model,
                messages=messages_to_dicts(messages),
                options={
                    "temperature": self.temperature,
                    "num_ctx": self.num_ctx,
                },
            )
            try:
                resp = await self.llm(req)
            except Exception as e:
                err = f"llm call failed: {type(e).__name__}: {e}"
                logger.exception("llm call failed")
                errors.append(err)
                final_text = f"i'm having trouble thinking right now. ({e})"
                break

            assistant_text = (resp.content or "").strip()
            # If the LLM client returned structured tool_calls (Ollama's
            # native format), serialize them into Hermes `<tool_call>` text
            # so the parser sees a single uniform format.
            if resp.tool_calls_raw and not assistant_text:
                assistant_text = _render_tool_calls_as_text(resp.tool_calls_raw)
            elif resp.tool_calls_raw and assistant_text:
                assistant_text = assistant_text + "\n" + _render_tool_calls_as_text(resp.tool_calls_raw)
            turn.assistant_text = assistant_text
            turn.assistant_ts = time.time()

            # Parse for tool calls
            pr = parse(assistant_text)
            if not pr.calls:
                # No tool calls — this is the final answer
                final_text = assistant_text
                # Log the final answer verbatim when the previous round
                # had at least one failed tool call.  This is the
                # smoking-gun line for "a chat message":
                # if the assistant claims success despite ok=False, the
                # log records exactly what it said.
                if any(
                    isinstance(m, ToolMessage) and not m.ok
                    for m in messages
                ):
                    logger.warning(
                        f"FINAL ASSISTANT TEXT after tool failure (chat={session.chat_id}): "
                        f"{final_text[:500]!r}"
                    )
                break

            # Record the assistant turn with tool_calls (raw text)
            messages.append(AssistantMessage(content=assistant_text))

            # Validate every call
            valid: list[ToolCall] = []
            for call in pr.calls:
                if not call.ok:
                    errors.append(f"bad tool call: {call.error}")
                    continue
                spec = self.registry.get(call.name)
                if spec is None:
                    errors.append(f"unknown tool: {call.name}")
                    continue
                validation = validate_call(spec.parameters, call.arguments)
                if not validation.ok:
                    # Build a reprompt and append as a "user" message
                    reprompt = error_reprompt_message(validation)
                    messages.append(UserMessage(content=reprompt))
                    all_tool_calls.append({
                        "name": call.name, "args": call.arguments,
                        "status": "invalid",
                        "errors": [str(e) for e in validation.errors],
                    })
                    continue
                # Mutate call args to coerced
                call.arguments = validation.coerced_args
                valid.append(call)
                all_tool_calls.append({
                    "name": call.name, "args": validation.coerced_args,
                    "status": "ok",
                })

            if not valid:
                # All calls were invalid — send back the reprompt and loop
                continue

            # Push a "running X..." status per valid call so the UI
            # can show what the agent is doing.  Multiple calls in the
            # same round push in order; the UI collapses to the latest.
            if status_q is not None:
                for call in valid:
                    try:
                        status_q.put_nowait(
                            status_for_call(call.name, call.arguments)
                        )
                    except Exception:
                        pass  # queue full / closed — UI will fall back

            # Execute the valid calls in parallel
            results = await asyncio.gather(
                *[self._execute(call, ctx or CallContext(session=session)) for call in valid],
                return_exceptions=True,
            )

            # Append tool responses
            for call, result in zip(valid, results):
                if isinstance(result, Exception):
                    content = f"[error] {type(result).__name__}: {result}"
                    ok = False
                else:
                    content = result
                    # Detect "tool returned an error" shaped results
                    # (telegram_tools._err returns a dict with
                    # {"status": "error", "message": ...}).  Without
                    # this check, the LLM would see the error as a
                    # successful tool response and lie to the user
                    # about what happened.
                    ok = not _looks_like_error(result)
                # Update the tool_call record for this call with the
                # actual outcome so the gateway layer (and tests) can
                # see which tools in the turn failed.
                if not ok:
                    err_text = (
                        content if isinstance(content, str)
                        else repr(content)[:200]
                    )
                    for tc in all_tool_calls:
                        if (
                            tc.get("name") == call.name
                            and tc.get("status") == "ok"
                        ):
                            tc["status"] = "error"
                            tc["error"] = err_text
                            break
                # Debug: log the actual tool result content so we can
                # diagnose "zara says it sent but the file didn't
                # arrive" reports.  Truncated to keep log size sane.
                if not ok or logger.isEnabledFor(logging.DEBUG):
                    snippet = (
                        content if isinstance(content, str)
                        else repr(content)[:300]
                    )
                    logger.warning(
                        f"tool {call.name!r} result ok={ok} (chat={session.chat_id}): {snippet}"
                    )
                # Push a "X done" status so the UI can update the spinner
                # with the result summary.
                if status_q is not None:
                    try:
                        status_q.put_nowait(
                            status_for_result(call.name, content)
                        )
                    except Exception:
                        pass
                tool_call_id = session.new_turn_id()
                serialized = serialize_tool_result(
                    call.name, content, tool_call_id=tool_call_id, ok=ok,
                )
                # Verbose log: the actual <tool_response> body the LLM
                # will see.  When zara says "sent" despite the tool
                # failing, this is the smoking gun: either the prefix
                # is too quiet, or the LLM is hallucinating past it.
                logger.warning(
                    f"tool_response to LLM (chat={session.chat_id}): {serialized[:500]}"
                )
                tool_msg = ToolMessage(
                    content=serialized,
                    name=call.name,
                    tool_call_id=tool_call_id,
                    ok=ok,
                )
                messages.append(tool_msg)

            # Loop: let the LLM continue with the results
            continue

        if rounds >= self.max_tool_rounds and not final_text:
            final_text = turn.assistant_text or "[hit max tool rounds]"
            errors.append("hit max_tool_rounds")
            if any(
                isinstance(m, ToolMessage) and not m.ok
                for m in messages
            ):
                logger.warning(
                    f"FINAL ASSISTANT TEXT after max-rounds with tool failure (chat={session.chat_id}): "
                    f"{final_text[:500]!r}"
                )

        return TurnResult(
            assistant_text=final_text,
            tool_calls=all_tool_calls,
            rounds=rounds,
            duration_ms=int((time.time() - started) * 1000),
            errors=errors,
        )

    # ---- internals ----

    def _build_system_message(self, session: Session) -> SystemMessage:
        tools_block = tools_to_block(self.registry.specs_for_always_on())
        # Resolve persona: callable(chat_id) -> str (v1's build_system_prompt)
        # or a plain string. Falls back to empty string if neither.
        if callable(self.persona):
            try:
                persona_text = self.persona(session.chat_id) or ""
            except Exception as e:
                logger.exception(f"persona callable failed for chat {session.chat_id}: {e}")
                persona_text = ""
        else:
            persona_text = self.persona or ""
        bootstrap_text = ""
        if self.bootstrap_store is not None:
            try:
                bootstrap_text = self.bootstrap_store.build_snapshot()
            except Exception as e:
                logger.warning("bootstrap snapshot failed: %s", e)
        extras = "\n\n".join(filter(None, [
            persona_text.strip(),
            bootstrap_text,
            session.system_extras_text(),
            self._registry_summary_extras(),
        ]))
        return SystemMessage(content=build_hermes_system_prompt(
            tools_block=tools_block,
            extra=extras,
            owner=self.owner,
        ))

    def _registry_summary_extras(self) -> str:
        """Include a one-line-per-skill index of the long-tail tools so
        the model knows search_tools() is worth using."""
        long_tail = self.registry.long_tail()
        if not long_tail:
            return ""
        lines = ["# Tools available on demand (call search_tools to use)"]
        for s in sorted(long_tail, key=lambda x: x.name):
            lines.append(f"- {s.name}: {s.description}")
        return "\n".join(lines)

    async def _execute(self, call: ToolCall, ctx: CallContext) -> Any:
        skill = self.registry.get(call.name)
        if skill is None:
            return f"[error] unknown tool: {call.name}"
        try:
            return await skill.call(call.arguments, ctx)
        except Exception as e:
            logger.exception(f"tool {call.name!r} raised")
            return f"[error] {type(e).__name__}: {e}"


# ---------------------------------------------------------------------------
# Convenience builders
# ---------------------------------------------------------------------------

def _looks_like_error(result: Any) -> bool:
    """Heuristic: did the tool return an error?

    Several tool implementations return ``{"status": "error", ...}``
    instead of raising.  Without this check, the agent loop would
    treat those as successful results, the LLM would see a "successful"
    tool response, and the user would be told the tool worked when
    it actually didn't.  This is the root cause of zara saying
    "sent, check now" when the file was never sent.

    Recognized shapes:
      - dict with ``status == "error"``
      - dict with ``error`` key
      - string starting with ``[error]``
    """
    if isinstance(result, str):
        return result.lstrip().startswith("[error]")
    if isinstance(result, dict):
        if result.get("status") == "error":
            return True
        if "error" in result:
            return True
    return False


def _render_tool_calls_as_text(tool_calls_raw: list[dict[str, Any]]) -> str:
    """Convert a list of tool calls (Ollama's native format) into Hermes
    <tool_call>{...}</tool_call> text.  Handles both shapes:
      - {"function": {"name": "...", "arguments": {...}}}  (Ollama chat)
      - {"name": "...", "arguments": {...}}                 (flat)
    """
    out: list[str] = []
    for tc in tool_calls_raw:
        if "function" in tc and isinstance(tc["function"], dict):
            name = tc["function"].get("name", "")
            args = tc["function"].get("arguments", {})
        else:
            name = tc.get("name", "")
            args = tc.get("arguments", {})
        # arguments may be a JSON string (Ollama sometimes does that)
        if isinstance(args, str):
            try:
                import json as _json
                args = _json.loads(args)
            except Exception:
                args = {}
        out.append(f"<tool_call>\n{json.dumps({'name': name, 'arguments': args})}\n</tool_call>")
    return "\n".join(out)


def make_mock_llm(responses: list[LLMResponse]) -> LLMCallable:
    """For tests: a mock LLM that returns canned responses in order."""
    queue = list(responses)
    idx = {"i": 0}

    async def call(req: LLMRequest) -> LLMResponse:
        if idx["i"] >= len(queue):
            raise RuntimeError(f"mock llm: no more canned responses (called {idx['i']+1})")
        r = queue[idx["i"]]
        idx["i"] += 1
        return r
    return call

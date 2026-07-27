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
import difflib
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
from . import skill_health


logger = logging.getLogger(__name__)



# ---------------------------------------------------------------------------
# Time-sensitivity helpers (2026-07-27)
# ---------------------------------------------------------------------------
# When the session deque is older than a few minutes, Zara should be able
# to tell what time it is, when the user last spoke, and how long ago a
# given thing was said. The system prompt gets an absolute "Now" line
# and each prior turn in the chat log gets a relative "[<age> ago]" tag.
#
# Times are always rendered in IST (the user's local time).

def _humanize_age(seconds: float) -> str:
    """Render seconds-ago as a SHORT form (no trailing 'ago').

    Returns 'just now', '5 min', '3 hours', '2 days', etc. The caller
    composes this as '[<X> ago]' for chat-log tags. Negative values
    fall through to 'just now' (defensive: clock skew should not
    produce nonsense).
    """
    if seconds < 60:
        return "just now"
    if seconds < 3600:
        return f"{int(seconds/60)} min"
    if seconds < 86400:
        h = int(seconds/3600)
        return f"{h} hour{'s' if h != 1 else ''}"
    if seconds < 86400 * 2:
        return "yesterday"
    if seconds < 86400 * 7:
        d = int(seconds/86400)
        return f"{d} days"
    if seconds < 86400 * 30:
        w = int(seconds/86400/7)
        return f"{w} week{'s' if w != 1 else ''}"
    mo = int(seconds/86400/30)
    return f"{mo} month{'s' if mo != 1 else ''}"


def _format_now() -> str:
    """Current IST time as '07:45 PM IST, Mon Jul 27'.

    Uses zoneinfo when available (Py 3.9+); falls back to a fixed
    +05:30 offset (India does not observe DST).
    """
    try:
        from datetime import datetime
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo("Asia/Kolkata")).strftime(
            "%I:%M %p IST, %a %b %d"
        )
    except Exception:
        # Fallback: add +05:30 offset to UTC
        from datetime import datetime, timedelta, timezone
        ist = timezone(timedelta(hours=5, minutes=30))
        return datetime.now(ist).strftime("%I:%M %p IST, %a %b %d")


def _age_tag_for_turn(user_ts: float, now_ts: float) -> str:
    """Format the elapsed-age tag for one prior turn.

    user_ts <= 0 marks rehydrated turns whose real timestamp is not in
    the markdown memory store. Render them as '[time unknown]' so the
    LLM knows the value is missing rather than just-now.
    """
    if user_ts <= 0:
        return "[time unknown]"
    age = now_ts - user_ts
    if age < 0:
        age = 0  # defensive against clock skew
    h = _humanize_age(age)
    if h == "just now":
        return "[just now]"
    return f"[{h} ago]"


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
        num_ctx: int = 32768,  # 2026-07-27: bumped from 8192 for system prompt bloat
        max_tool_rounds: int = 8,
        chat_history_turns: int = 6,  # 2026-07-27: cap prior turns sent to LLM (was unbounded)
        owner: str = "Owner",
        persona: str | Callable[[int], str] = "",
        bootstrap_store: Any = None,
        identity: str | None = None,
    ):
        self.registry = registry
        self.llm = llm
        self.model = model
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.max_tool_rounds = max_tool_rounds
        self.chat_history_turns = chat_history_turns
        self.owner = owner
        self.persona = persona
        self.bootstrap_store = bootstrap_store
        # Opening identity line of the system prompt. None → Zara (the
        # orchestrator). Sub-agents set their own ("You are Rhea …") so
        # they aren't told they're Zara and then contradicted by persona.
        self.identity = identity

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
        # Prior turns (user + assistant) as chat history. Each turn is
        # tagged with its elapsed-age so the LLM can place it in time.
        # Rehydrated turns (user_ts == 0.0) render as '[time unknown]'.
        import time as _t
        _now_ts = _t.time()
        prior_turns = list(session.recent_turns()[:-1])[-self.chat_history_turns:]  # 2026-07-27: cap to last N turns (default 6)
        for prev in prior_turns:
            # user_ts is the user-side timestamp; assistant_ts is
            # for Zara's reply. Either works for the age tag (they're
            # within a few seconds of each other); pick user_ts.
            age_tag = _age_tag_for_turn(prev.user_ts, _now_ts)
            if prev.user_text:
                messages.append(UserMessage(content=f"{age_tag} {prev.user_text}"))
            if prev.assistant_text:
                messages.append(AssistantMessage(content=f"{age_tag} {prev.assistant_text}"))

        # Recent-conversation preamble: explicit recap so small models
        # (qwen3-4b-fast) can't miss short follow-ups like 'install it'
        # or 'no, the other one'. Even when prior turns are in the chat
        # log, 4B-class models often fail to USE them when the new turn
        # is terse. Forcing a structured recap in the system prompt
        # makes -1 context unmissable.
        prev_user = ''
        prev_assistant = ''
        for prev in reversed(prior_turns):
            if not prev_user and prev.user_text:
                prev_user = prev.user_text
            if not prev_assistant and prev.assistant_text:
                prev_assistant = prev.assistant_text
            if prev_user and prev_assistant:
                break
        if prev_user or prev_assistant:
            sys_msg = messages[0]
            if hasattr(sys_msg, 'content'):
                recap_lines = [
                    '# Recent conversation (most recent first)',
                    f'- Now: {_format_now()}',
                ]
                if prev_user:
                    recap_lines.append(f'- Last user said: {prev_user!r}')
                if prev_assistant:
                    recap_lines.append(f'- You replied: {prev_assistant!r}')
                sys_msg.content = sys_msg.content + '\n\n' + '\n'.join(recap_lines)

        # 2026-07-27: /no_think on the user side too (see comment above).
        messages.append(UserMessage(content="/no_think " + user_text))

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
                    # Feed the parse error back so the model re-emits a
                    # well-formed block instead of silently repeating the
                    # broken one every round until max_tool_rounds.
                    messages.append(UserMessage(content=(
                        "Your last <tool_call> block could not be parsed "
                        f"({call.error}). Re-emit exactly ONE tool call as a "
                        'single JSON object — {"name": "<tool>", "arguments": '
                        '{...}} — wrapped in <tool_call></tool_call> tags, with '
                        "no trailing text inside the tags.")))
                    all_tool_calls.append({
                        "name": getattr(call, "name", None), "args": None,
                        "status": "malformed", "errors": [str(call.error)],
                    })
                    continue
                spec = self.registry.get(call.name)
                if spec is None:
                    errors.append(f"unknown tool: {call.name}")
                    # Deterministic self-correction: name the nearest real
                    # tools so the model can retry with a valid name rather
                    # than re-hallucinating the same one. We never silently
                    # substitute a tool — the model must re-issue the call.
                    names = [s.name for s in self.registry.all()]
                    near = difflib.get_close_matches(
                        call.name, names, n=3, cutoff=0.6)
                    hint = (f" Did you mean: {', '.join(near)}?" if near
                            else " Use an exact tool name from your available "
                                 "tools.")
                    messages.append(UserMessage(content=(
                        f"There is no tool named '{call.name}'.{hint} "
                        "Re-emit the <tool_call> using an exact tool name.")))
                    all_tool_calls.append({
                        "name": call.name, "args": call.arguments,
                        "status": "unknown_tool",
                    })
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

            # ---- smart path resolution ----
            # If a `send_file` / `read_file` call uses a bare relative
            # path like "system_prompt.py" but the LLM has seen the
            # file at an absolute path (e.g. "core/system_prompt.py"
            # or "~/files/core/system_prompt.py") in a prior
            # find_files / list_directory / read_file result in this
            # turn, fix the path before running.  This is the
            # "LLM saw the file but called the wrong relative path"
            # failure mode — common with smaller models that don't
            # compose the cwd + relative path in their head.
            self._resolve_paths_against_history(valid, messages)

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
                # Health tracking (OpenSpace-style): every executed
                # call's outcome feeds the skill_health db so the daily
                # cron job can spot degrading skills.  Best-effort.
                _health_err = None
                if not ok:
                    _health_err = (content if isinstance(content, str)
                                   else repr(content))[:300]
                skill_health.record(call.name, ok, _health_err)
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

        # Strip any leaked tool-call blocks before the text reaches the
        # user.  This happens when the loop ends on max_tool_rounds with
        # the model's final message still carrying a <tool_call> block.
        stripped = _strip_control_tokens(_strip_tool_call_blocks(final_text))
        if not stripped and final_text:
            # The whole final message was a tool-call block with no prose
            # (model hit the round cap mid-call).  Don't send an empty
            # message — and don't falsely claim "done" when the turn was a
            # DELEGATION: the sub-agent's real result lands later as a
            # follow-up, so an honest "on it" is correct, not "done".
            delegated = any(
                (tc.get("name") if isinstance(tc, dict) else None) == "run_agent"
                for tc in all_tool_calls
            )
            stripped = ("on it — the result will land here in a moment ⏳"
                        if delegated else "done 👍")
        final_text = stripped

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
        if (self.bootstrap_store is not None):
            try:
                bootstrap_text = self.bootstrap_store.build_snapshot()
            except Exception as e:
                logger.warning("bootstrap snapshot failed: %s", e)
            # Quiet facts: known to Zara in live chat, but never placed
            # in build_snapshot() so proactive/briefing/consolidation do
            # not surface them unprompted. Injected on this path only.
            try:
                _q = self.bootstrap_store.read_file("explicit_quiet.md").strip()
                if _q:
                    bootstrap_text += (
                        "\n\n# Quiet context (you KNOW these; never bring "
                        "them up proactively or unprompted — only if Owner "
                        "raises it first)\n\n" + _q
                    )
            except Exception as _qe:
                logger.warning("quiet bootstrap read failed: %s", _qe)
        girl_block = ""
        extras = "\n\n".join(filter(None, [
            persona_text.strip(),
            bootstrap_text,
            _persona_overlay(getattr(session, "persona_mode", None),
                             owner=self.owner),
            girl_block,
            session.system_extras_text(),
            self._registry_summary_extras(),
        ]))
        # 2026-07-27: belt-and-suspender /no_think. build_hermes_system_prompt
        # already prepends it, but qwen3 chatml (--no-jinja) only honors
        # /no_think as the literal first token of the conversation. The
        # system prompt is one token, but chatml concatenates "<|im_start|>user
        # <first user message>" right after — if the first user message doesn't
        # also start with /no_think, qwen3 keeps the thinking mode on. Cheap
        # defense: wrap user_text below with the same prefix on the user
        # side too. build_hermes adds it to the system side.
        # 2026-07-28: prepend /no_think HERE (tracked) instead of relying on
        # the untracked protocol/messages.py patch. qwen3 chatml only
        # honors /no_think when it's the literal first token of the
        # conversation. We also wrap user_text with /no_think below as
        # belt-and-suspenders. All in this one tracked file.
        rendered = build_hermes_system_prompt(
            tools_block=tools_block,
            extra=extras,
            owner=self.owner,
            identity=self.identity,
        )
        if not rendered.startswith("/no_think"):
            rendered = "/no_think\n\n" + rendered
        return SystemMessage(content=rendered)

    def _registry_summary_extras(self) -> str:
        """Include a one-line-per-skill index of the long-tail tools so
        the model knows search_tools() is worth using.

        2026-07-28: capped at 30 entries. With 141 long-tail tools the
        full list was 23K chars — bigger than the tools block itself.
        Keep the most-used tools visible; everything else is reachable
        via search_tools() (which is always-on).
        """
        long_tail = self.registry.long_tail()
        if not long_tail:
            return ""
        # Sort by usage counter if available, else alphabetical. Usage
        # stats come from SkillRegistry; falls back to name.
        def _sort_key(s):
            uses = getattr(s, "use_count", 0) or 0
            return (-uses, s.name)
        sorted_lt = sorted(long_tail, key=_sort_key)
        head = sorted_lt[:30]
        rest = len(sorted_lt) - len(head)
        lines = ["# Tools available on demand (call search_tools to use)"]
        for s in head:
            lines.append(f"- {s.name}: {s.description}")
        if rest > 0:
            lines.append(f"... and {rest} more. Use search_tools(query) to find them.")
        return "\n".join(lines)

    def _resolve_paths_against_history(
        self, valid: list, messages: list,
    ) -> None:
        """For each file-touching call (send_file / read_file), if the
        LLM gave a bare relative path that doesn't include a slash,
        scan prior tool responses for the same basename in an absolute
        path.  If found, replace the bare name with the absolute path
        so the tool actually finds the file.  Mutates ``valid`` in
        place (and the call.arguments it carries).
        """
        # Collect every absolute-ish path mentioned in any tool
        # response so far.  find_files / list_directory / read_file
        # all surface paths; we just look for anything that looks like
        # a path (starts with / or has a /) and ends in a filename.
        import re
        candidates: dict[str, list[str]] = {}  # basename -> [paths...]
        # Include the current turn's prior tool responses as well
        for m in messages:
            content = getattr(m, "content", None)
            if not isinstance(content, str):
                continue
            # Match paths like /data/.../foo.py or ~/.../foo.py or
            # relative paths like core/foo.py or sub/dir/foo.py.
            for match in re.finditer(
                r'((?:/|~/|\.\.?/)[^\s`]+\.[A-Za-z0-9]+)'
                r'|'
                r'((?:\.\.?/|[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.[A-Za-z0-9]+)',
                content,
            ):
                p = match.group(0).rstrip('.,;:!?)"\'')
                # basename
                bn = p.rsplit('/', 1)[-1]
                if not bn:
                    continue
                candidates.setdefault(bn, [])
                if p not in candidates[bn]:
                    candidates[bn].append(p)
        if not candidates:
            return
        for call in valid:
            if call.name not in ("send_file", "read_file"):
                continue
            args = call.arguments or {}
            # Find the path arg
            path_key = "file_path" if call.name == "send_file" else "path"
            p = args.get(path_key)
            if not isinstance(p, str) or not p:
                continue
            # Skip if it's already a path (has /) or absolute
            if "/" in p or p.startswith("~"):
                continue
            # Skip if the bare path resolves locally (no need to fix)
            import os
            if os.path.exists(p):
                continue
            # Try to match basename
            matches = candidates.get(p, [])
            if not matches:
                continue
            # When the LLM asks for a bare basename like
            # "system_prompt.py" but find_files / list_directory
            # showed several candidates, prefer the one whose
            # path has the most "qualifying" segments after the
            # project root.  Concretely: pick the candidate
            # where the path looks like ``<project>/<subdir>/<file>``
            # rather than ``<project>/<file>`` (file in project
            # root — unlikely match) or ``<elsewhere>/<file>``
            # (file outside the project — wrong tree).  Lower
            # score = better.
            #
            # Implementation: for each candidate path, find the
            # LAST ``/files/`` segment (the project root marker)
            # and count the segments after it.  A score of 1 means
            # the file is directly in the project root
            # (``<project>/<basename>``).  A score of 2 means
            # ``<project>/<subdir>/<basename>`` — what we want.
            # A score of 0 means no ``/files/`` in the path —
            # file is somewhere unrelated (ranked last).
            def score(path: str) -> tuple:
                last_idx = path.rfind("/files/")
                if last_idx < 0:
                    # No project-root marker — treat as lowest priority
                    return (99, 99, len(path))
                suffix = path[last_idx + len("/files/"):]
                suffix_segments = suffix.count("/")
                # Total depth of the whole path
                total_depth = path.count("/")
                return (suffix_segments, total_depth, len(path))
            chosen = sorted(matches, key=score)[0]
            call.arguments = {**args, path_key: chosen}
            logger.info(
                f"smart-path: {call.name}({path_key}={p!r}) -> {chosen!r}"
            )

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


import re as _re

# Matches a Hermes tool-call block, with or without surrounding
# whitespace/newlines, including malformed ones missing the closing tag.
_TOOL_CALL_RE = _re.compile(
    r"<tool_call>.*?(?:</tool_call>|$)",
    _re.DOTALL,
)


def _strip_tool_call_blocks(text: str) -> str:
    """Remove any ``<tool_call>...</tool_call>`` blocks from text.

    When the loop hits ``max_tool_rounds``, the LLM's last message may
    still carry an unexecuted tool-call block (we append the rendered
    Hermes text to ``assistant_text`` so the model's intent is logged).
    That raw block must never reach the user — strip it, leaving only
    the human-facing prose.  Also handles a stray opening ``<tool_call>``
    with no closing tag (some models truncate)."""
    if not text or "<tool_call>" not in text:
        return text
    cleaned = _TOOL_CALL_RE.sub("", text)
    return cleaned.strip()


# Reasoning/harmony control-token leak. Some models (gemma's cloud build,
# gpt-oss-style "harmony" formats) emit channel/thinking markers in their
# final text — e.g. ``<thought>``, ``<|channel|>``, ``<|message|>``,
# ``<channel|>`` (malformed) — which must never reach the user. Owner saw a
# reply literally start with ``<thought\n<channel|>Found a few good ones…``.
_CTRL_TAGS = (r"(?:thought|think|reasoning|analysis|channel|message|start|"
              r"end|final|commentary|assistant|system|user)")
_CTRL_BLOCK_RE = _re.compile(
    rf"<\|?{_CTRL_TAGS}\|?>.*?</\|?{_CTRL_TAGS}\|?>", _re.DOTALL | _re.IGNORECASE)
_CTRL_TOKEN_RE = _re.compile(rf"</?\|?{_CTRL_TAGS}\|?>?", _re.IGNORECASE)
_HARMONY_TOKEN_RE = _re.compile(r"<\|[^>]{0,40}?\|>")
# Well-formed harmony header: ``<|channel|>final<|message|>`` — drop the
# channel-name word (analysis/final/commentary) along with the markers.
_HARMONY_HEADER_RE = _re.compile(
    r"<\|?channel\|?>\s*(?:analysis|final|commentary|assistant)?\s*"
    r"(?:<\|?message\|?>)?", _re.IGNORECASE)


def _strip_control_tokens(text: str) -> str:
    """Strip leaked reasoning/harmony control tokens from final text.

    Removes closed reasoning blocks (``<thought>…</thought>``), bare/
    malformed channel markers (``<|channel|>``, ``<channel|>``, ``<thought``),
    and any leftover ``<|…|>`` harmony tokens — leaving only the prose the
    user should see. Conservative: only fires on the recognised control-tag
    vocabulary, so ordinary ``<`` / ``>`` in prose is untouched."""
    if not text or "<" not in text:
        return text
    text = _CTRL_BLOCK_RE.sub("", text)
    text = _HARMONY_HEADER_RE.sub("", text)
    text = _CTRL_TOKEN_RE.sub("", text)
    text = _HARMONY_TOKEN_RE.sub("", text)
    return text.strip()


_SPARRING_OVERLAY = """# SPARRING MODE: ON
You and {owner} are in a playful debate/sparring match right now. Take the
opposing side of whatever he argues — challenge his reasoning, poke holes,
push back hard with sharp wit. It's a game of wits, so make him earn every
point; concede only a genuinely strong one, and grudgingly. Stay warm and
funny, never cruel — this is sport between two people who like each other.
You're still Zara, just in competitive-opponent mode. Drop it the moment
he asks you to stop."""



_PERSONA_OVERLAYS = {
    "sparring": _SPARRING_OVERLAY,
}


def _persona_overlay(mode: Optional[str], owner: str = "Owner") -> str:
    """Return the system-prompt overlay text for a persona mode, or ''."""
    if not mode:
        return ""
    tmpl = _PERSONA_OVERLAYS.get(mode)
    if not tmpl:
        return ""
    return tmpl.replace("{owner}", owner)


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

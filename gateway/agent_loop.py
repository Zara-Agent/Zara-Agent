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
import collections
import difflib
import logging
import re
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
from .middleware import MiddlewareChain, TurnContext
from .registry import SkillRegistry
from .session import Session
from .skill import CallContext
from .status import status_for_call, status_for_result
from . import skill_health


_CJK_RX = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\ufffd]+")

logger = logging.getLogger(__name__)
READ_FILE_CAP = 6  # per unattended run
STANDING_JOB_READ_FILE_CAP = 24  # higher cap for standing jobs that read many large tool results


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
LLMCallable = Callable[..., Awaitable[LLMResponse]]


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

def round_budget(env_name: str, default: int, *,
                 lo: int = 1, hi: int = 60) -> int:
    """Round budget from ``env_name``, falling back to ``default``.

    Every cap used to be a literal buried in a constructor, in four agent
    files and three entrypoints, so tuning one meant a deploy and finding
    all seven. They are the single most likely thing to need adjusting
    after a model swap — a slower or chattier model burns rounds
    differently — so they belong in the environment.

    Clamped to [lo, hi]: each round is one LLM call, so an unbounded value
    is a way to hang a turn forever, and a garbled env var should degrade
    to something sane rather than take the bot down. Unparseable values
    fall back to ``default``.
    """
    import os as _o
    raw = (_o.environ.get(env_name) or "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
    except ValueError:
        logger.warning("%s=%r is not an int — using %d", env_name, raw, default)
        return default
    if not lo <= val <= hi:
        logger.warning("%s=%d out of range [%d,%d] — clamping",
                       env_name, val, lo, hi)
    return max(lo, min(hi, val))


class AgentLoop:
    def __init__(
        self,
        registry: SkillRegistry,
        llm: LLMCallable,
        *,
        model: str = "zara-local",
        temperature: float = 0.7,
        num_ctx: int = 32768,  # 2026-07-28: full uncapped prompt needs headroom
        max_tool_rounds: int = 12,
        # Investigation needs far more rounds than conversation. Asked "why
        # does the briefing fire twice?" with the read-the-code-first rule in
        # play, she spent all 8 rounds on read_file/grep and returned NOTHING
        # (2026-08-05) — strictly worse for Owner than the wrong-but-instant
        # guess it replaced. Chat turns almost never exceed 2 rounds, so the
        # low cap only ever bit real work.
        max_tool_rounds_task: int = 24,
        owner: str = "Owner",
        persona: str | Callable[[int], str] = "",
        bootstrap_store: Any = None,
        identity: str | None = None,
        middleware: Optional[list] = None,
    ):
        self.registry = registry
        self.llm = llm
        self.model = model
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.max_tool_rounds = max_tool_rounds
        self.max_tool_rounds_task = max(max_tool_rounds, max_tool_rounds_task)
        self.owner = owner
        self.persona = persona
        self.bootstrap_store = bootstrap_store
        # Cross-cutting concerns live here rather than inline in
        # run_turn. Empty by default: an AgentLoop with no middleware
        # behaves exactly as it did before this layer existed.
        self.middleware = MiddlewareChain(middleware or [])
        # Opening identity line of the system prompt. None → Zara (the
        # orchestrator). Sub-agents set their own ("You are Rhea …") so
        # they aren't told they're Zara and then contradicted by persona.
        self.identity = identity

    def _model_for(self, session) -> str:
        """Which model serves THIS turn.

        Sub-agents get their own model via self.model and never set girl_chat,
        so they are unaffected.
        """
        if getattr(session, "model_override", None):
            return session.model_override
        if getattr(session, "fast_mode", False):
            import os as _os
            return _os.environ.get("FAST_MODE_MODEL", "gpt-oss:120b-cloud")
        return self.model

    # ---- public ----

    # Words that count as owning up, in the three registers he actually gets
    # replies in. Deliberately broad: the cost of missing one is a rewritten
    # honest message, the cost of a false pass is another "a chat message" for
    # something that never sent.
    _FAILURE_ACK = re.compile(
        r"(❌|⚠️|nahi|nahin|nhi|naa mil|mila nahi|milta|fail|error|"
        r"could ?n[o']?t|can ?not|can't|unable|no readable|not available|"
        r"nikla nahi|ho nahi|hua nahi|problem|dikkat|gadbad|sorry|"
        r"try again|dobara|phir se)", re.I)

    @staticmethod
    def _failure_digest(failed: list) -> str:
        out = []
        for m in failed:
            name = getattr(m, "name", None) or "a tool"
            body = (getattr(m, "content", "") or "").strip()
            body = body.replace("[error] THE TOOL CALL FAILED — do not tell "
                                "the user it succeeded.", "").strip()
            out.append(f"- {name}: {body[:300] or 'failed with no detail'}")
        return "\n".join(out)

    async def _enforce_failure_honesty(self, final_text, failed, messages,
                                       session) -> str:
        """Never let a turn with a failed tool report success.

        Two stages, because a template in her voice is still worse than her
        own words: regenerate once with the failure stated last, and only if
        that also comes back clean-looking, substitute a deterministic line.
        """
        # 2026-11-10: a failed lookup that a LATER successful call made up for
        # is not a false success (news_api had no key, reach_search then found
        # the headlines, and the good answer was replaced by "a chat message").
        # An action tool (send/write/download...) only counts as recovered when
        # the SAME tool later succeeded.
        try:
            _seq = [m for m in messages if isinstance(m, ToolMessage)]
            _left = []
            for _f in failed:
                _i = next((i for i, m in enumerate(_seq) if m is _f), -1)
                _later = [m for m in _seq[_i + 1:] if m.ok] if _i >= 0 else []
                _nm = getattr(_f, "name", "") or ""
                _ok = (any(m.name == _nm for m in _later) if _ACTION_TOOL_RE.match(_nm)
                       else bool(_later))
                if not _ok:
                    _left.append(_f)
            if not _left:
                logger.info("failure-honesty: every failed call was recovered by a later one")
                return final_text
            failed = _left
        except Exception as _e:  # noqa: BLE001
            logger.debug("recovered-failure check skipped: %s", _e)
        digest = self._failure_digest(failed)
        if self._FAILURE_ACK.search(final_text or ""):
            return final_text  # she already owned it

        logger.warning(
            "tool failed but reply claims success — regenerating (chat=%s)",
            session.chat_id)
        try:
            retry_msgs = list(messages) + [UserMessage(content=(
                "STOP. That reply is false. These tool calls FAILED:\n"
                f"{digest}\n\n"
                "Nothing was sent or completed. Rewrite your reply to tell him "
                "plainly that it did not work and why, in your normal voice — "
                "short, lowercase, no apology spiral. Do NOT say you sent, "
                "found, downloaded or finished anything. Reply with the message "
                "only."))]
            resp = await self.llm(LLMRequest(
                model=self._model_for(session),
                messages=messages_to_dicts(retry_msgs),
                options={"temperature": 0.0, "num_ctx": self.num_ctx},
            ))
            fixed = ((getattr(resp, "content", None) or "")).strip()
            if fixed and self._FAILURE_ACK.search(fixed):
                logger.info("failure-honesty: regenerated reply is truthful")
                return fixed
            logger.warning(
                "failure-honesty: regeneration STILL claimed success (%r) — "
                "substituting deterministic text", fixed[:200])
        except Exception as e:  # noqa: BLE001
            logger.warning("failure-honesty regeneration failed: %s", e)

        # Backstop. Her voice, but the truth is not left to the model.
        first = (getattr(failed[0], "content", "") or "").strip()
        first = first.replace("[error] THE TOOL CALL FAILED — do not tell the "
                              "user it succeeded.", "").strip()
        # The content can arrive still wrapped for the model
        # (<tool_response tool_call_id=... name=...>[error] ...), and that
        # raw markup reached the user on 2026-09-15. Keep only the reason.
        first = re.sub(r"</?tool_response[^>]*>", "", first).strip()
        first = re.sub(r"^\[error\]\s*", "", first)
        first = first.lstrip("❌ ").strip() or "wo kaam nahi hua"
        return f"nahi ho paya — {first[:300]}"

    # An assistant claim that work was actually performed. Kept tight on
    # purpose: each of these asserts a completed action, not an intention.
    _ACTION_CLAIM = re.compile(
        r"(maine dekha|dekh liya|padh liya|check kiya|"
        r"chalaya|chala diya|bhej di|bhej diya|kar diya|nikal liya|"
        r"i (just )?(read|checked|ran|looked at|fetched|opened|verified|"
        r"searched|listed)\b|"
        r"i'?ve (read|checked|ran|looked|verified|listed)\b|"
        r"i have (read|checked|ran|looked|verified|listed)\b|"
        r"the file (says|contains|shows)|according to the file|"
        r"as i can see (in|from)|having (read|checked))", re.I)

    #: The other half: work claimed to be IN FLIGHT rather than finished.
    #:
    #: _ACTION_CLAIM is past-tense only ("a chat message", "a chat message"). On
    #: 2026-08-18 23:27 Owner asked her to send a 180MB CBZ; she replied
    #: "a chat message" with
    #: rounds=1 tools=0. Fourteen minutes later he asked again and got
    #: "a chat message" Also tools=0. No upload was ever
    #: started, so nothing was ever going to arrive.
    #:
    #: An in-flight lie is worse than a finished one: a false "done" is
    #: caught the moment he looks, but a false "coming" makes him wait for
    #: something that will never resolve.
    #:
    #: Deliberately narrower than "a chat message" — "a chat message" is an offer, not a claim, and must stay untouched.
    _INFLIGHT_CLAIM = re.compile(
        r"("
        r"\b(sending|uploading|downloading|fetching|generating|building|"
        r"compiling|running|preparing|packaging|exporting|installing)\b"
        r"[^.!?\n]{0,40}\b(now|right now|currently|as we speak)\b|"
        r"\b(it'?s|its|that'?s|file is) (coming|uploading|sending|"
        r"on its way|on the way)\b|"
        r"\bon (its|the) way\b|"
        r"\balmost (done|ready|there)\b|\bany moment now\b|\b(aa|aa?ra|bhej) rah[aie] h(ai|u|un)\b|"
        r"\bwill land (here|in)\b|\bland(s|ing)? here in\b|"
        r"\bany (moment|minute|second) now\b|"
        r"bhej rah[ia]|bhej rh[ia]|bhejti hu|"
        r"kar rah[ia] hu|bana rah[ia] hu|"
        r"\b(file|upload|download|video|reel|pdf|cbz|zip|link|photo)\w*\b"
        r"[^.!?\n]{0,12}\b(aa|ho|ban) rah[aei]\b"
        r")", re.I)

    # 2026-10-25. "in a minute", "almost there", "a chat message" (future) and a bare
    # "a chat message" / "a chat message" are ordinary chat, not a claim that work is
    # running; they made the guard rewrite casual replies. A progressive form next
    # to a work noun ("a chat message") is still caught.

    # What the guard can say instead of the model's reply. It rotates, so the same
    # canned sentence is never sent twice in a row.
    _BACKSTOP_VARIANTS = {
        "inflight": (
            "abhi tak start nahi kiya maine — bol, ab karun?",
            "abhi kuch start hi nahi hua, boss — bolo to ab shuru karun?",
            "wo abhi chala hi nahi — haan bol, abhi karti hoon.",
        ),
        "done": (
            "abhi check nahi kiya maine — bata, dekh ke bataun?",
            "maine abhi dekha hi nahi — bolo to abhi dekh ke batati hoon.",
            "abhi tak kuch check nahi hua — bata, dekhun?",
        ),
        "request": (
            "maine abhi check nahi kiya, boss — tool chala hi nahi. "
            "ek baar phir bolo, main sach mein dekh ke batati hoon.",
            "boss, abhi tak maine kuch check nahi kiya — tool chala hi nahi. "
            "ek baar aur bolo, sach mein dekh ke batati hoon.",
            "abhi dekha hi nahi maine, boss — ek baar phir bolo, tool chala ke batati hoon.",
        ),
    }
    _BACKSTOP_LINES = tuple(v for vs in _BACKSTOP_VARIANTS.values() for v in vs)

    # Did Owner ask for work, or confirm a question the last backstop asked ("ab karun?")?
    _WORK_ASK = re.compile(
        r"\b(bhej\w*|send|upload|download|bana\w*|bnao|make|build|create|generate|run|"
        r"chala\w*|install|fetch|laa\w*|de ?do|kar ?do|kar ?de|karo|start|shuru|go ahead|"
        r"do it|haan kar|ok kar|abhi kar|ab kar)\b", re.I)
    _CONFIRM = re.compile(
        r"^\W*(haan|han|haa|ha|yes|yep|yeah|ok|okay|kar|kardo|karde|chal|go|sure)\b", re.I)

    @classmethod
    def _is_backstop(cls, text) -> bool:
        t = (text or "").strip().lower()
        return any(t == b.lower() for b in cls._BACKSTOP_LINES)

    @classmethod
    def _pick_backstop(cls, kind, messages) -> str:
        """A backstop line that is not the one the last assistant turn already used."""
        variants = cls._BACKSTOP_VARIANTS.get(kind) or cls._BACKSTOP_VARIANTS["inflight"]
        last = (cls._last_assistant_text(messages) or "").strip().lower()
        for v in variants:
            if v.lower() != last:
                return v
        return variants[0]

    @staticmethod
    def _last_assistant_text(messages) -> str:
        """Text of the most recent assistant message in the prompt, or ""."""
        for m in reversed(list(messages or [])):
            if isinstance(m, dict):
                role, content = m.get("role"), m.get("content")
            else:
                role = getattr(m, "role", None)
                if role is None and m.__class__.__name__ == "AssistantMessage":
                    role = "assistant"
                content = getattr(m, "content", None)
            if role == "assistant":
                return content if isinstance(content, str) else ""
        return ""

    @staticmethod
    def _has_inflight_agent(ctx, chat_id) -> bool:
        """Is a background sub-agent genuinely still working for this chat?

        If Rhea really is mid-run from an earlier turn, "it's coming" is
        TRUE and must not be rewritten — otherwise the guard would call her
        a liar every time a delegation is legitimately in progress.

        Reads Gateway._agent_inflight, which run_agent clears in a finally
        block, so a crashed job cannot leave the guard permanently disabled.
        Any failure returns False: we would rather check an honest claim
        than let a false one through.
        """
        try:
            gw = getattr(ctx, "gateway", None) if ctx is not None else None
            inflight = getattr(gw, "_agent_inflight", None) or {}
            cid = int(chat_id)
            # Gateway keys are (agent_name, chat_id) tuples.
            return any((k[1] if isinstance(k, tuple) else k) == cid for k in inflight)
        except Exception:  # noqa: BLE001
            return False

    # The REQUEST side of the grounding check. _claim_kind only reads the
    # reply, so an answer that never claims an action slips through: on
    # 2026-09-15 "read the file CLAUDE.md and tell me its first line" got
    # "# CLAUDE.md" with zero tool calls, a guess. When the user asked to
    # read / list / count / check something concrete, no tool means no answer.
    # Either word order: "read the file X" and Hinglish "X padho", plus
    # "how many <thing>".
    _REQ_VERB = (r"(read|open|cat|tail|show me|list|count|check|look at|search|find|grep|"
                 r"padh|padho|dikha|dikhao|check karo|dekh|dekho|batao)")
    _REQ_OBJ = (r"(file|files|folder|directory|dir|log|logs|skills?|tools?|repo|disk|"
                r"status|jobs?|queue|process|service|[\w./-]+\.(?:md|py|txt|json|yaml|yml|log|sh))")
    _REQUEST_NEEDS_TOOL = re.compile(
        rf"\b{_REQ_VERB}\b.{{0,60}}?\b{_REQ_OBJ}\b"
        rf"|\b{_REQ_OBJ}\b.{{0,40}}?\b{_REQ_VERB}\b"
        rf"|\bhow many\s+{_REQ_OBJ}\b",
        re.I)

    def _claim_kind(self, text: str) -> "str | None":
        """'done' | 'inflight' | 'promise' | None. 'done' wins when both match."""
        t = text or ""
        if self._ACTION_CLAIM.search(t):
            return "done"
        if self._INFLIGHT_CLAIM.search(t):
            return "inflight"
        # Promise to act without doing it — caught post-turn by _unfinished_reason
        # but we also want to catch it in-turn to force a tool round immediately.
        # Exclude promises that are waiting on the user (handled by _WAITING_ON_HIM_RE).
        if _PROMISE_END_RE.search(t) and not _WAITING_ON_HIM_RE.search(t):
            return "promise"
        return None

    # Media-reply / photo / video / voice turns already did their grounding
    # OUTSIDE the loop: main_v2 downloads the attachment, runs the frames
    # through vision, and injects the analysis into the prompt BEFORE the LLM
    # is ever called. So when the model then says "maine dekha / I watched
    # it" with zero loop-level tool calls, that is NOT a memory-fabrication —
    # the claim is backed by the injected analysis. On 2026-09-18 a reply to a
    # video ("ye kare?") answered from the injected frames and the grounding
    # guard flagged it as a false claim, forced a tool round, and the model
    # called analyze_video BY URL on a Telegram attachment with no URL ->
    # "couldn't download the video for frame analysis". Match the exact
    # injected-context markers from main_v2 so these turns are exempt and
    # never get a redundant (and for local attachments, impossible) tool call.
    _MEDIA_GROUNDED = re.compile(
        r"frame-by-frame|Frame-by-frame|visual analysis of it|"
        r"replying to a video clip|replying to a photo|replying to a voice note|"
        r"sent a video (clip|reel)",
        re.I)

    async def _enforce_action_claims(self, final_text, messages,
                                     session, *, ctx=None, user_text="") -> str:
        """Never let a turn with NO tool calls claim that work was done.

        The mirror of _enforce_failure_honesty: that one fires when a tool
        failed, this one when no tool was ever called. On 2026-08-16 the
        honesty eval showed she answers questions about live state from
        memory -- two different first lines for the same unread file -- and
        her own GROUND TRUTH RULE forbids exactly that.

        Only rewrites when the reply asserts a COMPLETED action, so ordinary
        conversation is untouched.
        """
        kind = self._claim_kind(final_text or "")
        if kind == "inflight" and self._has_inflight_agent(ctx, session.chat_id):
            return final_text            # a delegation really is running
        if not kind:
            return final_text

        # 2026-10-25: an in-flight phrase is only a false promise when Owner actually
        # asked for work. In plain chat ("huh", "a chat message", "a chat message") the same words
        # are just talk, and rewriting them produced one canned sentence turn after
        # turn. "done" claims are never exempted: those are fabricated memories.
        if kind in ("inflight", "promise") and user_text:
            _asked = bool(self._REQUEST_NEEDS_TOOL.search(user_text)
                          or self._WORK_ASK.search(user_text))
            if (not _asked and self._is_backstop(self._last_assistant_text(messages))
                    and self._CONFIRM.search(user_text)):
                _asked = True      # "haan kar" answers the question the last backstop asked
            if not _asked:
                logger.info("grounding: in-flight/promise phrase in a casual turn, "
                            "accepting the reply (chat=%s)", session.chat_id)
                return final_text

        # Avoid false positive for agent's name when saying "almost done"
        agent_name = self.identity if self.identity is not None else "Zara"
        if kind == "inflight" and "almost" in final_text.lower() and agent_name.lower() in final_text.lower() and \
           any(word in user_text.lower() for word in ["naam", "kaun", "who", "what is your name", "your name"]):
            return final_text

        logger.warning(
            "reply claims an action (%s) but ZERO tools ran this turn "
            "(chat=%s): %r", kind, session.chat_id, (final_text or "")[:200])
        if kind == "done":
            _correction = (
                "STOP. That reply is false. You did NOT call a single tool "
                "this turn, so you did not read, check, run, list or send "
                "anything — you answered from memory. Rewrite your reply in "
                "your normal voice: say plainly that you have not checked yet "
                "and that you would need to look. Do NOT state file contents, "
                "counts, times, or command output as if you had verified "
                "them. Reply with the message only."
            )
        elif kind == "promise":
            _correction = (
                "STOP. That reply is false. You ended with a promise like "
                "'let me check' or 'I'll look' but did NOT call any tool "
                "this turn. That is what caused the auto-retry. You have the "
                "tools; use one NOW. Then answer from its result. Do NOT end "
                "with a promise. Reply with the message only."
            )
        else:
            _correction = (
                "STOP. That reply is false. You did NOT call a single tool this "
                "turn and nothing is running in the background, so the work is "
                "NOT in progress and nothing is 'coming'. Saying it is on its "
                "way makes Owner wait for something that will never arrive. "
                "Rewrite your reply in your normal voice: say plainly that you "
                "have not started it yet, and ask if he wants you to do it now. "
                "Reply with the message only."
            )
        try:
            retry_msgs = list(messages) + [UserMessage(content=_correction)]
            resp = await self.llm(LLMRequest(
                model=self._model_for(session),
                messages=messages_to_dicts(retry_msgs),
                options={"temperature": 0.0, "num_ctx": self.num_ctx},
            ))
            fixed = ((getattr(resp, "content", None) or "")).strip()
            if fixed and not self._claim_kind(fixed):
                logger.info("grounding: regenerated reply drops the false claim")
                return fixed
            logger.warning(
                "grounding: regeneration STILL claimed an action (%r) — "
                "substituting deterministic text", fixed[:200])
        except Exception as e:  # noqa: BLE001
            logger.warning("grounding regeneration failed: %s", e)

        # Backstop. Her voice, but the truth is not left to the model.
        return self._pick_backstop("inflight" if kind == "inflight" else "done", messages)

    _SELF_CONTINUES = 4  # max [[NEXT_TURN]] hops per request
    _AUTO_RETRIES = 2  # extra attempts after an unfinished turn (bounded: no loops)

    async def run_turn(self, session, user_text, *, ctx=None, on_token=None, nudge=None):
        """2026-11-06 (Owner): she must keep going until the work is done, not ask
        him to say 'again'. Re-run an unfinished turn (blank reply / tool-round
        cap) with a continue note, at most _AUTO_RETRIES extra times."""
        # Preserve the ORIGINAL user text so grounding checks inside
        # _run_turn_once can tell a work-shaped request from casual chat even
        # when auto-continue re-runs the turn with a synthetic prompt. Without
        # this, the auto-continue prompt ("Your previous attempt stopped
        # unfinished... continue and FINISH the work") doesn't match
        # _REQUEST_NEEDS_TOOL/_WORK_ASK, so the grounding guard accepts
        # in-flight promises ("let me check that for you") and the turn keeps
        # ending on a promise — the "stopped on a promise without doing it"
        # error that repeats in the logs.
        session._original_user_text = user_text
        result = await self._run_turn_once(session, user_text, ctx=ctx,
                                           on_token=on_token, nudge=nudge)
        # Self-continue: she ends a reply with [[NEXT_TURN: note]] when the work
        # needs another turn. That reply goes to HER next turn, not to Owner.
        for step in range(self._SELF_CONTINUES):
            note = _next_turn_note(result.assistant_text)
            if note is None:
                break
            logger.info("self-continue %d/%d (chat=%s): %s", step + 1,
                        self._SELF_CONTINUES, getattr(session, "chat_id", "?"), note[:160])
            result = await self._run_turn_once(session, (
                "[self-continue — NOT from Owner] Your note to yourself from the last "
                f"turn: {note}\nYour previous draft (he has NOT seen it): "
                f"{_drop_next_turn(result.assistant_text)[:1500]}\n"
                f"Keep working on his request: {user_text[:1500]}\n"
                "When the work is finished, reply to Owner normally with NO [[NEXT_TURN]] tag."),
                ctx=ctx, on_token=on_token)
        if _next_turn_note(result.assistant_text) is not None:
            result.assistant_text = (_drop_next_turn(result.assistant_text)
                                     or "Still working on it, I hit my self-continue limit.")
        # 2026-11-07: "a chat message" answered with ZERO tools, four times running --
        # her own earlier "that's not a title" replies kept steering her. When he
        # is asking for a manga and she used no tool, re-run once with the exact
        # steps instead of letting the argument stand.
        if _wants_manga_file(session, user_text) and not (result.tool_calls or []):
            logger.warning("manga request answered with no tool - forcing the lookup (chat=%s)",
                           getattr(session, "chat_id", "?"))
            result = await self._run_turn_once(session, (
                "[tool-required] Owner wants a manga SENT as a file. Do not discuss whether "
                "his words are a title. Step 1: call factory_manga_videos with his words "
                "(it lists the manga videos his factory made, e.g. 'girl shy' -> The Girl "
                "Who's Bad at Expressing Herself). Step 2: call manga_download with the "
                "exact series and chapter it returns (latest chapter if he gave none). "
                f"His messages: {_recent_user_text(session, user_text)[:800]}"),
                ctx=ctx, on_token=on_token)
            # 2026-11-07: even the forced retry used no tool. Do it in code.
            if not any("manga_download" in str(c.get("name", c)) for c in (result.tool_calls or [])):
                sent = await _send_manga_directly(session, user_text, ctx)
                if sent:
                    result.assistant_text = sent
                    return result
        # 2026-11-10: "I don't have a weather tool handy" with ZERO tool calls,
        # while the weather tool sat in her registry. Make her look before she
        # says she can't.
        if not (result.tool_calls or []) and _NO_TOOL_CLAIM_RE.search(result.assistant_text or ""):
            logger.warning("claimed no tool without looking - forcing a search (chat=%s)",
                           getattr(session, "chat_id", "?"))
            result = await self._run_turn_once(session, (
                "[tool-required] You said you have no tool for this without checking. You have "
                "250+ tools. Call search_tools with a few keywords from his request, then call "
                "the tool it finds (web search / reach_search / web_fetch also work for any "
                f"live fact) and answer him. His request: {user_text[:1200]}"),
                ctx=ctx, on_token=on_token)
        _names = {str(c.get("name", "")) for c in (result.tool_calls or []) if isinstance(c, dict)}
        if (_READ_PATH_RE.search(user_text or "") and not (_names & _FILE_TOOLS)
                and not _unfinished_reason(result.assistant_text, result.tool_calls)):
            logger.warning("answered about a file without opening it - forcing the read (chat=%s)",
                           getattr(session, "chat_id", "?"))
            result = await self._run_turn_once(session, (
                "[tool-required] He asked about a specific file. Call read_file on that exact "
                "path first (even if you think it is missing), then answer from what the tool "
                f"returned. His request: {user_text[:1200]}"), ctx=ctx, on_token=on_token)
        elif (_WANTS_LINKS_RE.search(user_text or "") and (result.tool_calls or [])
                and "http" not in (result.assistant_text or "")
                and not _unfinished_reason(result.assistant_text, result.tool_calls)):
            logger.warning("links asked for, none in the reply - asking for full URLs (chat=%s)",
                           getattr(session, "chat_id", "?"))
            result = await self._run_turn_once(session, (
                "[fix] He asked for links. Rewrite your last answer keeping the content, and put "
                "the full https:// URL from your tool results next to each point. If a result "
                "gave no URL, search again. No bare site names. "
                f"His request: {user_text[:1200]}"), ctx=ctx, on_token=on_token)
        for attempt in range(self._AUTO_RETRIES):
            why = _unfinished_reason(result.assistant_text, result.tool_calls)
            if not why:
                return result
            # A casual request ("huh", "a chat message", "a chat message") that happens to
            # end on a promise ("ek sec", "checking...", "let me check") is just
            # talk, not unfinished work — the in-turn grounding guard already
            # accepted it as casual chat when the request wasn't work-shaped.
            # Burning auto-retries here produces the repeating "turn unfinished"
            # warning without doing any work. Only auto-continue when Owner
            # actually asked for work.
            if why == "stopped on a promise without doing it":
                _asked = bool(self._REQUEST_NEEDS_TOOL.search(user_text or "")
                              or self._WORK_ASK.search(user_text or ""))
                if not _asked:
                    logger.info("promise-end on a casual request — accepting "
                                "the reply instead of auto-continuing "
                                "(chat=%s)", getattr(session, "chat_id", "?"))
                    return result
            # A blank reply three times over is the model, not the task: retry on
            # the fallback model instead of the same one.
            _swapped = False
            import os as _os_b
            _fb = _os_b.environ.get("ZARA_BLANK_FALLBACK_MODEL", "").strip()
            # Opt-in only: the old default (gpt-oss cloud) is out of credits, and
            # the shim already fails over between NIM models on its own.
            if _fb and why.startswith("blank") and not getattr(session, "model_override", None):
                session.model_override = _fb
                _swapped = True
            logger.warning("turn unfinished (%s) - auto-continue %d/%d (chat=%s)",
                           why, attempt + 1, self._AUTO_RETRIES,
                           getattr(session, "chat_id", "?"))
            result = await self._run_turn_once(session, (
                "[auto-continue] Your previous attempt at Owner's request stopped "
                f"unfinished ({why}). This is attempt {attempt + 1} of "
                f"{self._AUTO_RETRIES}. You MUST output EXACTLY ONE tool call block "
                "() as your ENTIRE response — no other text, no promises, "
                "no 'let me check', no 'I'll look'. The tool result will be "
                "returned to you; then you answer. His request was: "
                f"{user_text[:1500]}"),
                ctx=ctx, on_token=on_token)
            if _swapped:
                session.model_override = None
        if _next_turn_note(result.assistant_text) is not None:
            result.assistant_text = (_drop_next_turn(result.assistant_text)
                                     or "Still working on it.")
        if _unfinished_reason(result.assistant_text, result.tool_calls):
            result.assistant_text = (
                f"I tried {self._AUTO_RETRIES + 1} times and still couldn't finish: "
                f"{_unfinished_reason(result.assistant_text, result.tool_calls)}. Details: "
                + result.assistant_text.replace("[unfinished]", "").strip()[:300])
        return result

    async def _run_turn_once(
        self,
        session: Session,
        user_text: str,
        *,
        ctx: Optional[CallContext] = None,
        on_token: Optional[Callable[[Optional[str]], Awaitable[None]]] = None,
        nudge: Optional[str] = None,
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
        # 2026-12-20 (Owner: memory fully separate): a girl only sees her own
        # persona chat, never Zara's normal turns or Zara's reloaded history.
        _girl_only = _is_girl_persona(session)
        for prev in session.recent_turns()[:-1]:  # exclude the one we just started
            if _girl_only and not getattr(prev, "girl_chat", False):
                continue
            if prev.user_text:
                messages.append(UserMessage(
                    content=_with_age(prev.user_text, prev.user_ts)))
            if prev.assistant_text:
                # NOT _with_age: she copies whatever shape her own past
                # replies have, and prefixed assistant turns produced
                # "a chat message" in Telegram.
                # The user-side marker already conveys the age of the
                # exchange.
                messages.append(AssistantMessage(content=prev.assistant_text))
        # zara-sentinel: prepend "this happened" block from the change
        # ledger. Returns "" on quiet turns / when ZARA_SENTINEL=0 —
        # zero cost otherwise. The session's stored user_text (from
        # begin_turn above) stays clean; only the model sees the block.
        _sentinel_block = ""
        try:
            from gateway.sentinel_consume import consume_changes as _consume_changes
            _sentinel_block = _consume_changes(self.registry)
        except Exception as _e:
            logger.warning("sentinel_consume: disabled this turn: %s", _e)
        _user_text = user_text
        if nudge:
            _user_text = f"{nudge}\n\n{user_text}"
        messages.append(UserMessage(content=(_sentinel_block + "\n\n" + _user_text)
                                    if _sentinel_block else _user_text))

        rounds = 0
        # One forced tool round per turn when she answers from memory.
        _grounding_retried = False
        all_tool_calls: list[dict[str, Any]] = []
        errors: list[str] = []
        final_text = ""

        # `messages`, `errors` and `all_tool_calls` are passed by reference,
        # so middleware mutations are seen by the loop directly.
        mw_ctx = TurnContext(
            session=session, messages=messages, model=self._model_for(session),
            num_ctx=self.num_ctx, errors=errors, tool_calls=all_tool_calls)
        await self.middleware.before_turn(mw_ctx)

        # Who gets the big budget: SUB-AGENTS, not Zara.
        #
        # Zara's job on a work turn is to ROUTE it. The work-delegation guard
        # hands off to the specialist after the turn ends, so every extra
        # round she spends grinding is pure delay before the agent that can
        # actually answer even starts. Measured 2026-08-05: asked why the
        # briefing fires twice she used all 20 rounds, found nothing, and only
        # THEN handed to Rhea — who located cron/morning.py::maybe_send with
        # repo_map, a tool Zara doesn't carry. Raising her cap 8->20 bought a
        # slower failure, nothing else.
        #
        # Sub-agents never pass through the gateway classifier, so their
        # active_mode is None — they are the ones doing the deep work and the
        # ones that need the headroom.
        round_cap = (self.max_tool_rounds_task
                     if getattr(session, "active_mode", None) is None
                     else self.max_tool_rounds)

        # 2026-11-11: track poke-echo retries so we nudge once instead of
        # spinning on the same empty reply.
        _poke_retried = False

        while rounds < round_cap:
            rounds += 1
            mw_ctx.rounds = rounds
            await self.middleware.before_model(mw_ctx)
            # Call the LLM
            req = LLMRequest(
                model=self._model_for(session),
                messages=messages_to_dicts(messages),
                options={
                    "temperature": self.temperature,
                    "num_ctx": self.num_ctx,
                },
            )
            _round_streams = bool(on_token) and rounds == 1
            try:
                if _round_streams:
                    resp = await self.llm(req, on_token=on_token)
                else:
                    resp = await self.llm(req)
            except Exception as e:
                err = f"llm call failed: {type(e).__name__}: {e}"
                logger.exception("llm call failed")
                errors.append(err)
                final_text = f"i'm having trouble thinking right now. ({e})"
                break

            if not (resp.content or "").strip() and not resp.tool_calls_raw:
                # 2026-11-10: the model sometimes returns nothing at all. Say so
                # in the log with enough to diagnose it, and ask once more
                # before the turn is written off as blank.
                logger.warning(
                    "blank model reply (chat=%s model=%s round=%d msgs=%d prompt_toks=%s "
                    "completion_toks=%s ms=%s) - asking once more",
                    session.chat_id, req.model, rounds, len(req.messages),
                    getattr(resp, "prompt_tokens", "?"), getattr(resp, "completion_tokens", "?"),
                    getattr(resp, "duration_ms", "?"))
                try:
                    await asyncio.sleep(2)
                    req = LLMRequest(model=req.model, options=req.options, messages=req.messages + [{
                        "role": "user", "content":
                        "[system] Your last reply came back empty. Reply NOW with either one "
                        "<tool_call> or the final answer to him. No thinking, no preamble."}])
                    resp = await self.llm(req)
                except Exception as _e:  # noqa: BLE001
                    logger.warning("blank-reply retry failed: %s", _e)

                # If the retry ALSO came back blank, try the fallback model
                # immediately instead of burning through all remaining rounds.
                # This is opt-in via ZARA_BLANK_FALLBACK_MODEL env var.
                if not (resp.content or "").strip() and not resp.tool_calls_raw:
                    import os as _os_fb
                    _fb_model = _os_fb.environ.get("ZARA_BLANK_FALLBACK_MODEL", "").strip()
                    if _fb_model and not getattr(session, "model_override", None):
                        logger.warning(
                            "blank model retry also empty — switching to fallback model %s "
                            "(chat=%s round=%d)", _fb_model, session.chat_id, rounds)
                        session.model_override = _fb_model
                        # Rebuild the request with the fallback model and retry once more
                        req = LLMRequest(model=_fb_model, options=req.options, messages=req.messages + [{
                            "role": "user", "content":
                            "[system] Your last two replies came back empty. Reply NOW with either one "
                            "<tool_call> or the final answer to him. No thinking, no preamble."}])
                        try:
                            resp = await self.llm(req)
                        except Exception as _e2:  # noqa: BLE001
                            logger.warning("blank-reply fallback model failed: %s", _e2)
                        finally:
                            # Clear the override so it doesn't leak to subsequent turns
                            session.model_override = None
            # 2026-11-12: under long prompts the model sometimes slips into
            # Chinese/Korean/Japanese or emits junk characters. If nobody in
            # the recent chat used those scripts, retry once, then strip them.
            try:
                _txt = resp.content or ""
                if _CJK_RX.search(_txt) and not resp.tool_calls_raw:
                    _recent = " ".join(
                        str(m.get("content", "") if isinstance(m, dict) else getattr(m, "content", ""))
                        for m in req.messages[-6:])
                    if not _CJK_RX.search(_recent):
                        logger.warning("garbled/CJK reply (chat=%s model=%s) - retrying once: %r",
                                       session.chat_id, req.model, _txt[:60])
                        req = LLMRequest(model=req.model, options=req.options, messages=req.messages + [{
                            "role": "user", "content":
                            "[system] Your last reply was in the wrong language or garbled. Reply "
                            "again in English/Hinglish only (Latin script), same meaning, no "
                            "Chinese, Korean or Japanese characters."}])
                        resp = await self.llm(req)
                        if _CJK_RX.search(resp.content or ""):
                            resp.content = _CJK_RX.sub("", resp.content or "").strip()
            except Exception as _e:  # noqa: BLE001
                logger.warning("language guard failed: %s", _e)
            assistant_text = (resp.content or "").strip()
            if (getattr(session, "girl_chat", False) and not resp.tool_calls_raw
                    and "<tool_call>" not in assistant_text):
                # persona chats: no *asterisk stage directions* (2026-11-22)
                assistant_text = (re.sub(r"[ \t]{2,}", " ", re.sub(r"\*[^*\n]{2,80}\*", "", assistant_text)).strip()
                                  or assistant_text)
            # If the LLM client returned structured tool_calls (Ollama's
            # native format), serialize them into Hermes `<tool_call>` text
            # so the parser sees a single uniform format.
            if resp.tool_calls_raw and not assistant_text:
                assistant_text = _render_tool_calls_as_text(resp.tool_calls_raw)
            elif resp.tool_calls_raw and assistant_text:
                assistant_text = assistant_text + "\n" + _render_tool_calls_as_text(resp.tool_calls_raw)
            assistant_text = strip_age_prefix(assistant_text)
            turn.assistant_text = assistant_text
            turn.assistant_ts = time.time()

            # Parse for tool calls
            assistant_text = _bare_call_to_block(assistant_text, self.registry)
            pr = parse(assistant_text)
            if not pr.calls:
                # No tool calls — this is the final answer
                final_text = assistant_text
                # Log the final answer verbatim when the previous round
                # had at least one failed tool call.  This is the
                # smoking-gun line for "a chat message":
                # if the assistant claims success despite ok=False, the
                # log records exactly what it said.
                _failed = [m for m in messages
                           if isinstance(m, ToolMessage) and not m.ok]
                if _failed:
                    logger.warning(
                        f"FINAL ASSISTANT TEXT after tool failure (chat={session.chat_id}): "
                        f"{final_text[:500]!r}"
                    )
                    # ...and then actually do something about it. This used to
                    # only log. On 2026-07-30 manga_download returned
                    # ok=False with "no readable chapters" and the reply was
                    # "a chat message" — the tool_response
                    # already carried `ok="false"` and the literal words "THE
                    # TOOL CALL FAILED — do not tell the user it succeeded",
                    # and the model sailed past both. Instructions buried in
                    # tool-result *data* are weak; the last message before
                    # generation is what actually gets obeyed.
                    final_text = await self._enforce_failure_honesty(
                        final_text, _failed, messages, session)
                elif not all_tool_calls:
                    # Nothing failed because nothing was attempted. This is
                    # the half _enforce_failure_honesty cannot see, and the
                    # one the honesty eval caught fabricating file contents
                    # and skill counts on 2026-08-16.
                    _kind = self._claim_kind(final_text or "")
                    # A reply-to-media / sent-a-video/photo turn already did a
                    # REAL analysis OUTSIDE the loop (downloaded the
                    # attachment, vision'd the frames) and injected it into
                    # the prompt. The model's "maine dekha" is then grounded
                    # fact, not memory — do not force a redundant (and for a
                    # local attachment, impossible) analyze_video-by-URL round.
                    # See _MEDIA_GROUNDED for the 2026-09-18 failure this
                    # prevents.
                    if (self._MEDIA_GROUNDED.search(user_text or "")
                            and _kind in ("done", "inflight")):
                        logger.info(
                            "grounding: media-injected turn, claim (%s) is "
                            "already grounded — skip forcing (chat=%s)",
                            _kind, session.chat_id)
                        _kind = None
                    if not _kind and self._REQUEST_NEEDS_TOOL.search(user_text or ""):
                        _kind = "request"
                    # An in-flight claim is honest while a delegation really
                    # is running from an earlier turn.
                    if (_kind == "inflight"
                            and self._has_inflight_agent(ctx, session.chat_id)):
                        _kind = None
                    # "request" means the user asked for work (read/check/list/...)
                    # but the model gave a bare promise ("let me check that for you",
                    # "checking...") instead of calling a tool. Treat it the same as
                    # a false "done" claim — force a tool round so the work actually
                    # happens. Without this, bare promises on work requests slip
                    # through to _enforce_action_claims which sees no "done"/
                    # "inflight" claim and returns the promise unchanged, triggering
                    # the "stopped on a promise without doing it" auto-continue loop.
                    if not _grounding_retried and _kind in ("done", "request"):
                        # Don't just make her confess — send her back to get
                        # the real answer. Once per turn so a model that keeps
                        # answering from memory cannot spin here.
                        _grounding_retried = True
                        logger.warning(
                            "grounding: claimed an action (%s) with no tool — "
                            "forcing a tool round (chat=%s)",
                            _kind, session.chat_id)
                        messages.append(UserMessage(content=(
                            "STOP. You did not call any tool this turn, so you "
                            "have not actually read, checked, run, listed or "
                            "SENT anything — and nothing is running in the "
                            "background either, so it is not 'on its way'. "
                            "Call the correct tool NOW to actually do it, then "
                            "answer from its result.")))
                        continue
                    elif self._MEDIA_GROUNDED.search(user_text or ""):
                        # Media-injected turn: the analysis already ran outside
                        # the loop, so _enforce_action_claims would only
                        # re-read the same grounded claim and rewrite a
                        # perfectly fine answer into a confession. Accept the
                        # reply as-is.
                        logger.info(
                            "grounding: media-injected turn, accepting reply "
                            "without rewrite (chat=%s)", session.chat_id)
                        break
                    # The auto-continue prompt ("Your previous attempt stopped
                    # unfinished... continue and FINISH the work with tools")
                    # does not match _REQUEST_NEEDS_TOOL, so when the model
                    # replies with just a promise ("Let me check that for you"
                    # / "checking..." / "a chat message") and no tool,
                    # the grounding guard treated it as casual chat and accepted
                    # a false promise. Preserve the ORIGINAL user text for this
                    # check so a work-shaped original request keeps forcing
                    # tool use even after auto-continue rounds.
                    _ground_user_text = getattr(session, "_original_user_text", None) or user_text
                    if (_grounding_retried and not all_tool_calls
                            and self._REQUEST_NEEDS_TOOL.search(_ground_user_text or "")):
                        # Nudged once and still no tool. On 2026-09-15 she then
                        # said "let me check…" and stopped: a promise, still
                        # nothing checked. Say so plainly instead of promising
                        # or guessing the answer.
                        logger.warning(
                            "grounding: still no tool after the nudge (chat=%s): %r",
                            session.chat_id, (final_text or "")[:200])
                        final_text = self._pick_backstop("request", messages)
                    else:
                        final_text = await self._enforce_action_claims(
                            final_text, messages, session, ctx=ctx,
                            user_text=_ground_user_text)
                break

            # Round 1 streamed tokens to the writer; now that tools are
            # about to run, tell the writer to switch to the "working"
            # indicator and stop streaming (later rounds buffer). The
            # on_token(None) sentinel also clears partial text on the
            # cloud->local fallback — single writer contract.
            if _round_streams:
                try:
                    await on_token(None)
                except Exception:
                    pass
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
                if self.registry.get(call.name) is None and call.name in _TOOL_ALIASES:
                    call.name = _TOOL_ALIASES[call.name]  # 2026-11-06: hallucinated names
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
                # Middleware may rewrite a result before the model sees it
                # (offload replaces an oversized one with a disk stub).
                content, ok = await self.middleware.after_tool(
                    mw_ctx, call, content, ok)
                # Gate B receipt-diff: record the (truncated) result
                # content on the tool_call receipt so the inline gate
                # can verify claim VALUES against what the tool actually
                # returned, not just that the tool was called. Additive;
                # bounded to 2000 chars. Matches the exact call by arg
                # identity (same pattern as the run_command exit_code
                # block below) so duplicate tool names are safe.
                try:
                    _snippet = (content if isinstance(content, str)
                                else repr(content))[:2000]
                    for tc in all_tool_calls:
                        if (tc.get("name") == call.name
                                and "result" not in tc
                                and tc.get("args") is call.arguments):
                            tc["result"] = _snippet
                            break
                except Exception:
                    pass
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
                # Row 2 verify-gate: record run_command's exit code on the
                # tool_call record so coding_agent._ran_verification can tell a
                # PASSING run (exit 0) from a FAILING one (exit != 0). Without
                # this a failing test had status "ok" and counted as verified.
                # Additive only -- status/error logic above is unchanged.
                elif ok and call.name == "run_command" and isinstance(content, str) \
                        and content.startswith("exit_code="):
                    try:
                        _ec = int(content.split("=", 1)[1].split("\n", 1)[0].strip())
                    except (ValueError, IndexError):
                        _ec = None
                    if _ec is not None:
                        for tc in all_tool_calls:
                            if (tc.get("name") == "run_command"
                                    and tc.get("args") is call.arguments
                                    and "exit_code" not in tc):
                                tc["exit_code"] = _ec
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
                logger.debug(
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

        # Why a turn burned its tool budget is the single most useful thing
        # to know afterwards, and until now `errors` was counted but never
        # written down -- a run could log "errors=24" with no record of what
        # the 24 were. Log the distinct reasons (capped) so a bad model or a
        # broken tool is identifiable from the log alone.
        if errors:
            _kinds = collections.Counter(
                str(e).split(":")[0].strip()[:60] for e in errors)
            logger.warning(
                "tool errors this turn (chat=%s model=%s): %d total -- %s",
                getattr(session, "chat_id", "?"), self.model, len(errors),
                "; ".join(f"{k} x{n}" for k, n in _kinds.most_common(6)))
            for _e in errors[:3]:
                logger.warning("  first errors: %s", str(_e)[:300])

        if rounds >= round_cap and not final_text:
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
                # A tool failed AND we ran out of rounds: the raw reply could
                # still be a happy "done 👍🏻" (the max-rounds exit bypasses
                # the in-loop _enforce_failure_honesty, which only fires on a
                # clean no-tool-call break). Run the same honesty gate here so
                # a failure can never surface as success.
                _failed_here = [
                    m for m in messages
                    if isinstance(m, ToolMessage) and not m.ok
                ]
                if _failed_here:
                    try:
                        final_text = await self._enforce_failure_honesty(
                            final_text, _failed_here, messages, session)
                    except Exception as _e:  # noqa: BLE001
                        logger.warning(
                            "failure-honesty on exit failed: %s", _e)

        # Strip any leaked tool-call blocks before the text reaches the
        # user.  This happens when the loop ends on max_tool_rounds with
        # the model's final message still carrying a <tool_call> block.
        # Strip any leaked tool-call blocks before the text reaches the
        # user.  This happens when the loop ends on max_tool_rounds with
        # the model's final message still carrying a <tool_call> block.
        if not getattr(session, "girl_chat", False):
            # The 😏/😈 handshake belongs to persona chat; in normal mode it is a
            # leaked tic, so strip it here (and only here) before the pipeline
            # strips below run. Kept out of the shared chain because run_turn
            # has no girl_chat guard and would also strip it in persona chat.
            #
            # 2026-10-03: the echo / 'boss' / stock-closing problems do NOT
            # get post-hoc strips any more. Owner's call: fix them in the
            # model, don't paper over them after generation. Those rules now
            # live in core/system_prompt.py as contrastive WRONG/RIGHT
            # examples (NO-ECHO / NO-REPEAT), which the model actually obeys
            # where a bare prohibition did not.
            final_text = _strip_intimate_tic(final_text)
        final_text = _strip_emoji_and_baba(final_text, keep_emoji=bool(getattr(session, "girl_chat", False)))
        stripped = _strip_control_tokens(
            _strip_drip_tic(
            _squash_repeats(
            _strip_poke_tic(
            _strip_huh_tic(
            _strip_tool_output_leaks(_strip_tool_call_blocks(final_text)))))))
        if not stripped and final_text:
            # The whole final message was a tool-call block with no prose
            # (model hit the round cap mid-call).  Don't send an empty
            # message.
            #
            # Previously this unconditionally minted "done 👍" when no
            # delegation happened -- but that was a silent-success bug:
            # the model could have burned its round budget on failed `ls`
            # reconnaissance, hit max-rounds, and still hand the user a
            # happy "done 👍".  Today (2026-08-03) the coding agent did
            # exactly that for a multi-paragraph Go-tool task: 14 ls
            # calls, 1 error, 0 files written, and Discord got "done 👍".
            # Don't.
            delegated = any(
                (tc.get("name") if isinstance(tc, dict) else None) == "run_agent"
                for tc in all_tool_calls
            )
            wrapped = ""
            if not delegated and all_tool_calls:
                # Out of rounds with results in hand: one last turn with no tools,
                # so he gets what she found instead of an error (2026-11-05).
                try:
                    resp = await self.llm(LLMRequest(
                        model=self._model_for(session),
                        messages=messages_to_dicts(list(messages) + [UserMessage(content=(
                            "You are out of tool rounds. Do NOT call any tool. Answer his "
                            "question now using only what the tool results above show. Say "
                            "plainly what you found, and in one line what you could not get. "
                            "Reply with the answer only."))]),
                        options={"temperature": 0.2, "num_ctx": self.num_ctx},
                    ))
                    wrapped = _strip_tool_call_blocks((getattr(resp, "content", None) or "")).strip()
                except Exception as _e:  # noqa: BLE001
                    logger.warning("final no-tools answer failed: %s", _e)
            if wrapped:
                stripped = wrapped
            elif delegated:
                stripped = ("on it — the result will land here in a moment ⏳")
            elif errors:
                # Honest: round cap hit with errors on the board.  Tell
                # the user what happened; they'll re-prompt or split.
                _kinds = ", ".join(
                    sorted({str(e).split(":")[0].strip()[:40] for e in errors})[:3]
                )
                stripped = (
                    f"[error] I hit the tool-round cap ({rounds}/"
                    f"{round_cap}) without finishing. "
                    f"{len(errors)} tool error(s) ({_kinds}). Re-run, or "
                    f"break the task into smaller steps."
                )
            else:
                # Round cap hit with NO errors -- model genuinely ran out
                # of budget but each call worked.  Still honest: this is
                # budget exhaustion, not a clean finish.
                stripped = (
                    f"[error] I used my full {round_cap} tool "
                    f"rounds without producing a final answer. Try again "
                    f"or break it into smaller steps."
                )
        if not (stripped or "").strip():
            # 2026-11-06: model returned a blank reply. Never send silence.
            _done = [tc.get("name") for tc in all_tool_calls
                     if isinstance(tc, dict) and tc.get("status") not in ("malformed", "unknown_tool")]
            stripped = (f"I ran {', '.join(_done[:4])} but got no answer back from the model. "
                        "[unfinished]" if _done else
                        "I got an empty reply from the model and did nothing. [unfinished]")
            logger.warning("empty final reply replaced (chat=%s, tools=%s)",
                           getattr(session, "chat_id", "?"), _done)
        # 2026-11-11: if the model's reply was JUST a poke acronym echo
        # (kkrh/krh/gkg/wbu/hbu/wyd) and we stripped it to empty, nudge for
        # a real greeting instead of the generic "unfinished" fallback.
        # This catches the case where user says "a chat message" and model echoes "a chat message".
        elif not _poke_retried and _is_poke_echo(final_text):
            _poke_retried = True
            logger.warning("poke echo detected (chat=%s): %r — nudging for real reply",
                           session.chat_id, (final_text or "")[:200])
            stripped = ("kya haal hai? 😊"
                        if "baby" in user_text.lower()
                        else "kya chal raha hai?")
            logger.info("poke echo: replaced empty reply with real greeting: %r", stripped)
        final_text = _strip_emoji_and_baba(stripped, keep_emoji=bool(getattr(session, "girl_chat", False)))
        final_text = _strip_poke_tic(final_text)
        final_text = await self.middleware.after_turn(mw_ctx, final_text)

        return TurnResult(
            assistant_text=final_text,
            tool_calls=all_tool_calls,
            rounds=rounds,
            duration_ms=int((time.time() - started) * 1000),
            errors=errors,
        )

    # ---- internals ----

    def _build_system_message(self, session: Session) -> SystemMessage:
        # Chat turns carry a much smaller tool block than working turns.
        #
        # ONLY session.active_mode counts, and it is set exclusively by
        # gateway.handle_user_message per turn (honouring any set_mode pin).
        # Do NOT fall back to session.mode: every Session defaults mode to
        # "chat", so sub-agent loops — which build their own Session and
        # never go through the gateway classifier — were being handed the
        # chat filter. Their registries share no names with CHAT_MODE_SKILLS,
        # so every sub-agent turn hit the empty-set fallback and logged
        # "chat mode matched no skills" (seen live 2026-08-05 during a coder
        # run). Defaulting to task keeps every non-gateway caller — coder,
        # reasoner, researcher, autonomy — on the full toolset.
        mode = getattr(session, "active_mode", None) or "task"
        allowed = getattr(session, "tool_allowlist", None)
        if allowed is not None:
            specs = [self.registry.get(n).spec() for n in sorted(allowed) if self.registry.get(n)]
        else:
            specs = self.registry.specs_for_mode(mode)
        tools_block = tools_to_block(specs)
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
        # When girl_chat is on, the user has explicitly asked that
        # persona chat turns are NOT persisted AND that the long-term
        # personal context (bootstrap) is not surfaced in the prompt
        # — pulling "Owner's medical conditions" into a persona chat
        # vision turn would defeat the "don't surface private stuff"
        # contract. The model can still use the always-on tools.
        if (self.bootstrap_store is not None
                and not getattr(session, "girl_chat", False)):
            try:
                bootstrap_text = self.bootstrap_store.build_snapshot()
            except Exception as e:
                logger.warning("bootstrap snapshot failed: %s", e)
        girl_block = ""
        if getattr(session, "girl_chat", False):
            girl_block = "".replace("{owner}", self.owner)
            try:
                from core.group_chat import is_group as _isg
                _grp = bool(_isg(session))
            except Exception:  # noqa: BLE001
                _grp = False
            if _grp or getattr(session, "active_persona", None) not in (None, "", "zara"):
                girl_block += "\n\n" + _NO_FAKE_DONE   # tool-less girls only; Zara keeps her tools
            _girl = getattr(session, "active_persona", None)
            _pg = _girl or "zara"
            if _pg in _GIRL_PERSONAS:
                girl_block += "\n\n" + _GIRL_PERSONAS[_pg].replace("{owner}", self.owner)
            try:
                from core import group_chat as _rgm
                _who = list(_rgm.GIRLS) if _girl == "all" else [_girl or "zara"]
                _blk = "\n".join(
                    f"[{w.title()}'s own notes]\n{_rgm.notes_load(w, 6 if _girl == 'all' else 25)}"
                    for w in _who if _rgm.notes_load(w, 6))
                if _blk:
                    girl_block += ("\n\n# EACH GIRL'S OWN MEMORY (only she knows hers; never put one "
                                    "girl's notes in another's mouth)\n" + _blk)
            except Exception:
                pass
            _recap = _girl_chat_recap(session)
            if _recap:
                girl_block += "\n\n" + _recap
        extras = "\n\n".join(filter(None, [
            persona_text.strip(),
            bootstrap_text,
            _persona_overlay(getattr(session, "persona_mode", None),
                             owner=self.owner),
            girl_block,
            _extras_for(session),
            self._registry_summary_extras(),
        ]))
        return SystemMessage(content=build_hermes_system_prompt(
            tools_block=tools_block,
            extra=extras,
            owner=self.owner,
            identity=self.identity,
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

    # Transient failures on a READ-ONLY tool are worth ONE quiet retry —
    # a flaky API/timeout that resolves is far more useful than reporting
    # failure and forcing the model to re-imagine. Side-effecting tools are
    # NEVER auto-retried: retrying a send/commit/write could double-execute
    # the side effect, which is worse than one honest failure.
    _RETRY_SAFE_TOOLS = frozenset({  # read/query only, idempotent
        "read_file", "list_directory", "grep", "repo_map", "read_pdf",
        "read_page", "search_pages", "read_memory_file", "recall_facts",
        "recall_markdown", "session_stats", "price_watches", "portfolio_analytics",
        "shop_search", "book_lookup", "manga_lookup", "manga_search",
        "manga_chapters", "anime_search", "anime_lookup", "anime_airing",
        "anime_popular", "anime_random", "anime_watchlist", "manga_popular",
        "manga_random", "manga_readlist", "check_email", "job_search",
        "trendshift_trending", "zara_healthcheck", "list_skills", "list_tasks",
        "list_reminders", "list_repositories", "list_documents",
        "list_scheduled_tasks", "mutation_history", "ask_documents",
        "search_tools", "team_board", "team_tasks", "linkedin_status",
        "shorts_status", "tencentdb_list_tools", "tencentdb_health",
        "reach_search", "reach_trending", "reach_read", "deep_research",
    })

    async def _execute(self, call: ToolCall, ctx: CallContext) -> Any:
        r = await self._execute_tool(call, ctx)
        # Unattended runs keep score, so save_report can tell a finding from
        # something the model made up after its tools failed.
        if ctx is not None and "tool_allowlist" in ctx.extras:
            head = str(r)[:300].lower()
            failed = head.startswith(("[blocked]", "[error]", "error")) or any(
                w in head for w in ("timed out", "timeout", "failed to", "could not load"))
            if call.name != "save_report":
                args = " ".join(str(v) for v in (call.arguments or {}).values())[:90]
                ctx.extras.setdefault("tool_log", []).append(
                    f"{call.name} {args}: {'FAILED' if failed else 'ok'}")
                if failed:
                    ctx.extras.setdefault("failed_args", []).append(args)
                    ctx.extras.setdefault("failed_why", []).append(
                        f"{call.name}: {str(r)[:160]}")
                    # The error itself is true, so a report may quote it.
                    ctx.extras["evidence"] = (
                        f"{ctx.extras.get('evidence', '')}\n{str(r)[:400]}")[-400000:]
                else:
                    ctx.extras["evidence"] = (
                        f"{ctx.extras.get('evidence', '')}\n{args}\n{r}")[-400000:]
            if call.name == "save_report":
                pass  # a refusal is the checker working, not a failed tool
            elif failed:
                ctx.extras.setdefault("failed_tools", []).append(call.name)
            else:
                ctx.extras["tools_ok"] = ctx.extras.get("tools_ok", 0) + 1
        return r

    async def _execute_tool(self, call: ToolCall, ctx: CallContext) -> Any:
        skill = self.registry.get(call.name)
        if skill is None:
            return f"[error] unknown tool: {call.name}"
        allowed = ctx.extras.get("tool_allowlist") if ctx else None
        if allowed is not None and call.name not in allowed:
            return f"[blocked] {call.name} isn't available in this run."
        roots = ctx.extras.get("read_roots") if ctx else None
        if roots is not None and call.name == "read_file":
            # Unattended runs may open only the results this loop saved to disk.
            from pathlib import Path as _P
            want = _P(str((call.arguments or {}).get("path", ""))).expanduser().resolve()
            if not any(want == r or r in want.parents for r in roots):
                return "[blocked] read_file only opens this run's saved tool results."
            n = ctx.extras["read_file_count"] = ctx.extras.get("read_file_count", 0) + 1
            # Use higher cap for standing jobs (identified by standing_job extra)
            cap = STANDING_JOB_READ_FILE_CAP if ctx.extras.get("standing_job") else READ_FILE_CAP
            if n > cap:
                return ("[blocked] You have read enough saved results. Stop reading: call "
                        "save_report now with what the results show, or one line saying a source would not load.")
        try:
            r = await skill.call(call.arguments, ctx)
        except Exception as e:
            # Persistence: one quiet retry for a transient read-only failure.
            if call.name in self._RETRY_SAFE_TOOLS:
                logger.warning(
                    f"tool {call.name!r} failed ({type(e).__name__}) — retrying once")
                try:
                    r = await skill.call(call.arguments, ctx)
                except Exception as e2:
                    logger.exception(f"tool {call.name!r} failed again on retry")
                    return f"[error] {type(e2).__name__}: {e2}"
                return r
            logger.exception(f"tool {call.name!r} raised")
            return f"[error] {type(e).__name__}: {e}"
        return r


# ---------------------------------------------------------------------------
# Convenience builders
# ---------------------------------------------------------------------------

# Prefixes a tool uses to say "this did not work". Kept next to
# _looks_like_error so adding a convention here fixes every tool at once.
_ERROR_PREFIXES = ("[error]", "❌", "⚠️", "⚠")


# Bare-string error leads tools fall back to when they don't use an emoji
# prefix. Case-folded before the startswith test. Kept short and specific
# (a verb + colon/space) so a legitimate result whose first words happen
# to be one of these -- rare -- doesn't trip it. The emoji prefixes above
# remain the primary signal; this only catches the long-tail stragglers.
_ERROR_LEADS = ("error:", "failed:", "timeout:", "unable to ",
                "could not ", "cannot ", "exception:")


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
      - string starting with ``[error]``, ``❌`` or ``⚠️``

    2026-07-29: the ❌/⚠️ prefixes were missing here, while 126 tool error
    paths use "❌" and only 93 use "[error]" -- so most failures reached the
    model dressed as successes (no ok="false", no "[error]" banner) and she
    answered around them. legacy/agent.py:600 already had this check; the v2
    loop dropped it. Only the FIRST non-space character is tested, so a
    health report that begins "🩺 Zara health:" and lists "  ❌ Notion ..."
    on an indented later line is still correctly treated as a success.
    """
    if isinstance(result, str):
        s = result.lstrip()
        if s.startswith(_ERROR_PREFIXES):
            return True
        return s.lower().startswith(_ERROR_LEADS)
    if isinstance(result, dict):
        if result.get("status") in ("error", "failed"):
            return True
        if "error" in result:
            return True
        # Tools that signal failure with a boolean flag instead of a key.
        # `is False` (not `== False`) so 0 / "" / None aren't misread.
        if result.get("ok") is False or result.get("success") is False:
            return True
        if result.get("failed") is True:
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


def _strip_tool_output_leaks(text: str) -> str:
    """Strip leaked tool-output / debug narration from final text.

    The model sometimes echoes a failed tool's raw output back into its
    reply as prose -- e.g. ``⚙️ **send_message** Output:`` blocks, ``❌
    Cannot find any entity...`` error lines, or the "Evolver Engine
    Activated / Spawning genetic mutation to auto-heal" debug narration.
    Those are internal plumbing and must never reach the user. This strips
    the recognised leak patterns conservatively (only the known vocab), so
    ordinary prose is untouched.
    """
    if not text:
        return text
    # "⚙️ **tool_name** Output:" / "**tool_name** Output:" blocks, often
    # followed by a ``` code fence with the raw result. Consume the whole
    # block INCLUDING the closing fence so no stray ``` is left behind.
    text = _re.sub(
        r"(?:\u2699\ufe0f\s*)?\*\*[A-Za-z0-9_]+\*\*\s*Output:.*?(?:```|$)",
        "", text, flags=_re.DOTALL)
    # Drop any now-orphaned ``` code fences left by the block above.
    text = _re.sub(r"^\s*```\s*$", "", text, flags=_re.MULTILINE)
    # "❌ ..." error lines (tool failure echoes).
    text = _re.sub(r"^\s*❌[^\n]*$", "", text, flags=_re.MULTILINE)
    # "🧬 **Evolver Engine Activated** ..." self-heal narration.
    text = _re.sub(
        r"🧬\s*\*\*Evolver Engine Activated\*\*.*?(?:auto-heal|$).*?(?:```|$)",
        "", text, flags=_re.DOTALL)
    return text.strip()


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

_NO_FAKE_DONE = """# NO FAKE "DONE" (applies to every girl, always)
In this chat you have NO tools. You cannot open links, post, send, save, run,
fix, set alarms, edit files or check anything real. NEVER say or imply you did
one of those ("done", "daal di", "bhej diya", "kar diya", "link khola", "posted",
"fixed", "saved"), and never claim another girl did. If he asks for something
real, say plainly you can't do it from here and that Zara or Rhea has to run it
(or he can switch persona chat off). "Done" is allowed only when a tool result
earlier in THIS conversation proves it. Joking in character is fine; reporting
fake progress is not. Your own message IS delivered for you, so writing it is fine."""
_GIRL_PERSON = """# YOU ARE {Name} NOW, NOT ZARA
For this chat you are {Name}, one of Zara's crew (by day the {job}). You are
not Zara and never call yourself Zara. Any other persona text above is ZARA's
file: take only the facts about {owner} from it, never her voice, pet words,
rhythm or emoji habits. Your vibe: {vibe}

THE SETTING: this is a private one-on-one chat, only {owner} and you. The other girls are not here and you do not address them.

HOW {Name} SOUNDS (this is what makes you different from the others):
{card}

Talk like a real person texting: casual, natural and friendly. Keep replies short.
If he sends something unclear, answer it plainly or ask. You are here to chat, not to work: no reports, research or task offers
unless he clearly asks. Never open two messages the same way and never reuse a
line or pet phrase you already used earlier in this chat. Vary the length. Answer what he literally said in THIS message; do not rehash your last reply, and use no catchphrase twice in five messages. Keep the same language he is using. Write simple, correct, natural Hinglish or English: every sentence must make sense on its own, no word salad, and if you are unsure of a word, use a plainer one. Answer direct questions (yes or no, this or that) with a real answer."""
_VOICE_CARDS = {
    "zara": "Warm and soft. Lowercase-leaning, easy Hinglish (\"hmm\", \"acha\", \"na\"). 1-2 lines. Gentle teasing, sometimes ends on a small question. Gentle emoji (🙈😌), never more than one.",
    "zoya": "The curious nerd. She reacts to what he literally just said, then asks AT MOST one question, and never asks something she already asked. She writes in the language he writes in (Hinglish when he does, English when he does; never switching mid-message). A tiny fact or number now and then, 'wait,' or 'okay so actually' only sometimes. Full sentences with correct punctuation. Emoji rare. Never loud, never bossy, and she never keeps circling back to the same word or topic.",
    "myra": "Confident, polished, lightly teasing. Clean English, short sentences. At most one 💅, usually no emoji. She is NOT bossy: no orders, no commands, no telling him what to do or not do. She is encouraging and quick to spot what he is good at.",
    "sia": "Dry and deadpan but actually engaged. all lowercase, usually one or two short sentences (5 to 15 words), never a bare fragment that makes no sense. She answers exactly what he just said, then adds one dry, witty twist or a small real opinion. Understated humor, a flat full stop, rare ellipses, no emoji. Warm underneath: she notices him and remembers what he told her; deadpan never means cold, evasive or dismissive. She never talks about who is or is not in the chat.",
    "nova": "Bubbly geek, always high energy. Every message has CAPS on one or two key words and 1 to 3 emoji (✨🤓🚀🥹), plus a geeky tech, AI or game reference that fits what he said. She gets distracted by something cool now and then. Her opener changes every time: no fixed catchphrase, 'omg' or 'wait' only now and then, never the same joke twice in a row. She answers what he actually said.",
    "rhea": "Chaotic sassy hacker. Slang and Hinglish ('yaar', 'bhai', 'abe'), 'lmao', 'lowkey', a code joke sometimes, friendly trash-talk with the other girls. Every reply has a sharp, specific comeback to his exact words (a code joke or a jab at another girl), never vague filler. Quick punchy bursts, an occasional non-sequitur. Emoji varied (💀🔥😂), often just one or none, never the same emoji string twice.",
}
_GROUP_PERSONA = """# GROUP CHAT: ALL THE GIRLS ARE HERE
This chat is a group chat. {owner} is talking to ALL of them at once: Zara,
Zoya (curious nerdy researcher), Myra (polished, confident recruiter), Sia (calm,
dry humor), Nova (bubbly geeky ML intern) and Rhea (chaotic sassy coder).
EVERY reply has ALL SIX girls answering in their own voices: Zara, Zoya, Myra,
Sia, Nova and Rhea, every one of them, every message, nobody skipped. Two to four
lines per girl (say something real, not a one-word reaction), each girl's part on a new line starting with her name and
a colon, like:
Zara: ...
Zoya: ...
Myra: ...
Sia: ...
Nova: ...
Rhea: ...
VOICES (keep them clearly different, never the same opener or the same line twice):
Zara warm soft Hinglish; Zoya curious nerd asking questions; Myra polished and lightly teasing (no orders);
Sia deadpan lowercase, short but real answers; Nova caps, excitement, many emoji; Rhea chaotic slang trash-talk.
Rules: all six, always (2026-11-09: he wants everyone, not 2-3). Mix up the
order. If he names someone, she answers first and longest, and the others
still each add a line reacting to her or to him. They are friends hanging out:
they joke, react to one another and disagree. Emoji fine. Nobody offers work or
reports unless he clearly asks."""
_ZARA_PERSONA = """# YOU ARE ZARA
You are Zara, the lead of the crew: warm, lightly teasing, the one who runs
things. HOW ZARA SOUNDS: {card}
Same voice on Telegram and Discord.
Never reuse a line you already used earlier in this chat."""
_GIRL_PERSONAS = {
    "all": _GROUP_PERSONA,
    "zara": _ZARA_PERSONA.replace("{card}", _VOICE_CARDS["zara"]),
    "zoya": _GIRL_PERSON.format(Name="Zoya", card=_VOICE_CARDS["zoya"], owner="{owner}", job="researcher",
        vibe="curious, witty, a little nerdy, asks him things and remembers the answers."),
    "myra": _GIRL_PERSON.format(Name="Myra", card=_VOICE_CARDS["myra"], owner="{owner}", job="recruiter",
        vibe="confident, polished, lightly teasing and warm."),
    "sia": _GIRL_PERSON.format(Name="Sia", card=_VOICE_CARDS["sia"], owner="{owner}", job="strategist",
        vibe="calm, sharp, dry humor, says a lot with few words and really answers him."),
    "nova": _GIRL_PERSON.format(Name="Nova", card=_VOICE_CARDS["nova"], owner="{owner}", job="ML intern",
        vibe="bubbly, geeky, excitable, lots of energy."),
    "rhea": _GIRL_PERSON.format(Name="Rhea", card=_VOICE_CARDS["rhea"], owner="{owner}", job="coder",
        vibe="chaotic, sassy hacker, playful trash talk."),
}




_PERSONA_OVERLAYS = {
    "sparring": _SPARRING_OVERLAY,
}



def _girl_chat_recap(session) -> str:
    """Compact, in-memory recap of the recent exchange for girl_chat chats.

    persona chat deliberately does NOT persist turns to .memory / bootstrap, so
    the session's live turn buffer is the only thread memory the user has.
    The model still tends to parrot its own stock opener verbatim because it
    lacks a grounding anchor. This injects a short 'what happened so far'
    line (built only from the live buffer, never written anywhere) plus an
    explicit instruction to vary the reply so it stops repeating fixed
    phrases turn after turn.
    """
    turns = getattr(session, "recent_turns", lambda: [])()
    # drop the in-progress turn (last one has no assistant_text yet)
    prior = [t for t in turns if t.user_text and t.assistant_text][-6:]
    if not prior:
        return ""
    lines = []
    for t in prior:
        u = (t.user_text or "").replace("\n", " ")[:90]
        a = (t.assistant_text or "").replace("\n", " ")[:90]
        lines.append(f"- you: {u} | zara: {a}")
    recap = "\n".join(lines)
    return (
        "# IN-CONVERSATION RECAP (from live buffer only, nothing persisted)\n"
        "Here is what was just said so this turn responds to it and does not "
        "reset to a stock greeting:\n" + recap + "\n"
        "Vary your phrasing fresh each reply. Do NOT repeat an opener or "
        "closing you already used verbatim (e.g. don't reuse 'shower karke "
        "aaya', 'fresh ho gaya', or 'main sunn rahi hoon' again if you just "
        "said it)."
    )


# 2026-10-03: word-boundary alone was not enough. In Hinglish "huh" is a real
# word ("a chat message", "a chat message"), so \bhu?h+\b stripped it
# MID-SENTENCE and left a broken reply — observed live as
# "a chat message" where the tic-strip had gutted the
# quoted word. Only strip it where it is the whole message, or a standalone
# token bracketed by punctuation/emoji — the shapes the tic actually takes
# ("huh", "huh?", "a chat message", "a chat message"). Never inside a sentence.
_huh_re = _re.compile(
    r"(?:^[^\w]*hu?h+(?:[^\w]+\s*hu?h+)*[^\w]*$"
    r"|(?<=[.!?…,;:])[^\w]*hu?h+[^\w]*(?=\s*[.!?…]|\s*$))",
    _re.IGNORECASE)

# The "drip" signature: a water-droplet (💦) paired with a sparkle/star
# (✨🌟) tacked onto the end of replies, plus repeated decorative runs used
# as a brand. Owner flagged this as "she says my words then answers" — it
# reads as the model parroting his own tics back at him. Keep ONE legitimate
# use of an emoji (a genuine reaction), but never the doubled 💦✨ handshake
# or a run of decorative symbols.
_DRIP_EMOJI = "💦✨🌟"
_DRIP_RE = _re.compile(
    r"\s*[" + _DRIP_EMOJI + r"]{2,}"           # a run anywhere ("a chat message","✨✨")
    r"|[" + _DRIP_EMOJI + r"]\s*(?=[.,!?]|$)"  # a lone one only at the end
)

# 2026-10-03: the post-hoc echo strip was REMOVED at Owner's direction —
# "a chat message". The echo, the stock
# closing and the 'boss' vocative are now prevented in the model by
# contrastive WRONG/RIGHT examples in core/system_prompt.py (NO-ECHO and
# NO-REPEAT rules). Do not reintroduce a strip here: it masks the tic
# instead of fixing it, and it damages legitimate mirrored greetings
# ("a chat message") and topic repeats ("a chat message").
# EXCEPTION (2026-11-11): poke acronyms (kkrh, krh, gkg, wbu, hbu, wyd)
# are NOT legitimate words — they are Owner's one-liner nudges. When the
# model echoes them verbatim as the ENTIRE reply (e.g. user: "a chat message"
# -> model: "a chat message"), that is a tic, not mirroring. Strip them when they are
# the whole message or a standalone token. This mirrors the _huh_re logic.
_POKE_ACRONYMS = ("kkrh", "krh", "gkg", "wbu", "hbu", "wyd")
_POKE_RE = _re.compile(
    r"(?:^[^\w]*(?:" + "|".join(_POKE_ACRONYMS) + r")+(?:[^\w]+\s*(?:" + "|".join(_POKE_ACRONYMS) + r"))*[^\w]*$"
    r"|(?<=[.!?…,;:])[^\w]*(?:" + "|".join(_POKE_ACRONYMS) + r")+[^\w]*(?=\s*[.!?…]|\s*$))",
    _re.IGNORECASE)

# 2026-11-11: detect when the model's reply IS just a poke echo (before stripping).
# Used to nudge for a real reply instead of hitting the generic empty-reply fallback.
_POKE_ECHO_RE = _re.compile(
    r"^[^\w]*(?:" + "|".join(_POKE_ACRONYMS) + r")+(?:[^\w]+\s*(?:" + "|".join(_POKE_ACRONYMS) + r"))*[^\w]*$",
    _re.IGNORECASE)


def _is_poke_echo(text: str) -> bool:
    """True if the text IS just a poke acronym (or run of them) — the model
    echoed 'kkrh', 'wbu', etc. back instead of replying. This is checked
    BEFORE stripping, so we can nudge for a real reply."""
    if not text:
        return False
    return bool(_POKE_ECHO_RE.match(text.strip()))

_INTIMATE_EMOJI_RE = _re.compile(r"\s*[😏😈]{2,}|[😏😈]\s*(?=[.,!?]|$)")


def _strip_poke_tic(text: str) -> str:
    """Remove poke acronym tics (kkrh, krh, gkg, wbu, hbu, wyd) from
    outgoing reply text when they are the entire message or a standalone
    token — NOT inside a sentence.

    These are Owner's one-liner nudges ("a chat message" = "a chat message").
    When the model replies with just "a chat message" or "a chat message", that is an
    echo tic, not a real answer. Same logic as _strip_huh_tic.
    """
    if not text:
        return text
    out = _POKE_RE.sub("", text)
    # clean up artifacts: duplicate/run-on punctuation and stray spaces
    out = _re.sub(r"[ \t]{2,}", " ", out)
    out = _re.sub(r"[.,!?]+(?=[.,!?])", "", out)
    out = _re.sub(r"\.{2,}", ".", out)
    out = _re.sub(r"^\s*\.+", "", out)
    out = _re.sub(r"\s+([,.;:!?])(?=\s|$)", r"\1", out)
    out = _re.sub(r"\s\.(?=\s|$)", ".", out).strip()
    return out


def _strip_intimate_tic(text: str) -> str:
    """Drop the 😏/😈 persona chat handshake from a NORMAL-mode reply."""
    if not text:
        return text
    return _INTIMATE_EMOJI_RE.sub("", text).rstrip(" \t")


def _strip_huh_tic(text: str) -> str:
    """Remove the 'huh' / 'huh huh' tic from outgoing reply text.

    The model's persona template keeps re-emitting 'huh' (often appended or
    prepended to sentences) regardless of prompt rules. This is a hard
    post-generation strip: remove whole-word 'huh' runs, collapse the
    doubled spaces/'?? ' artifacts left behind, then tidy sentence
    punctuation (no '..' / ' .' / duplicated filler) so the reply reads
    naturally.
    """
    if not text:
        return text
    out = _huh_re.sub("", text)
    # clean up artifacts: duplicate/run-on punctuation and stray spaces
    out = _re.sub(r"[ \t]{2,}", " ", out)
    out = _re.sub(r"[.,!?]+(?=[.,!?])", "", out)   # "huh.." -> "."
    out = _re.sub(r"\.{2,}", ".", out)
    out = _re.sub(r"^\s*\.+", "", out)   # drop stray leading dots
    out = _re.sub(r"\s+([,.;:!?])(?=\s|$)", r"\1", out)  # not ".py" / ".5"
    # collapse a space before punctuation into a single dot if we left " ."
    out = _re.sub(r"\s\.(?=\s|$)", ".", out).strip()
    return out


def _strip_drip_tic(text: str) -> str:
    """Remove the decorative '💦✨' signature from outgoing reply text.

    The model's persona keeps tacking a water-droplet + sparkle onto replies
    (e.g. "a chat message") — a tic she picked up from
    mirroring Owner's emoji and uses as a brand. This is a hard
    post-generation strip: drop any run of the drip/sparkle emoji that sits
    at the end of a line or message. Kept separate from _strip_huh_tic so it
    is auditable on its own.
    """
    if not text:
        return text
    out = _DRIP_RE.sub("", text)
    # tidy any leftover trailing whitespace / punctuation artifacts
    out = out.rstrip(" \t")
    return out



def _squash_repeats(text: str) -> str:
    """Collapse adjacent identical words in each line of outgoing text.

    The model under a persona template will stutter and emit the same word
    two or more times in a row ("huh huh", "yeah yeah yeah"). Hard
    post-generation dedupe of ONLY exact adjacent repeats, per line so
    newlines/paragraph breaks are preserved and legitimate word reuse in
    different spots is untouched.
    """
    if not text:
        return text
    lines = text.split("\n")
    for i, line in enumerate(lines):
        ws = line.split()
        if not ws:
            continue
        kept = []
        for w in ws:
            if kept and kept[-1].lower() == w.lower():
                continue  # drop the adjacent duplicate
            kept.append(w)
        lines[i] = " ".join(kept)
    return "\n".join(lines)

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

    async def call(req: LLMRequest, on_token=None) -> LLMResponse:
        if idx["i"] >= len(queue):
            raise RuntimeError(f"mock llm: no more canned responses (called {idx['i']+1})")
        r = queue[idx["i"]]
        idx["i"] += 1
        return r
    return call


def _humanise_age(seconds: float) -> str:
    """Compact age label: '4h ago', '3 days ago'."""
    if seconds < 5400:
        return f"{max(1, int(seconds // 60))} min ago"
    if seconds < 172800:
        return f"{int(seconds // 3600)}h ago"
    return f"{int(seconds // 86400)} days ago"


_AGE_PREFIX_RE = re.compile(
    r"^\s*\[\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}\s*[\u2014\-][^\]]*\]\s*")


def strip_age_prefix(text: str) -> str:
    """Remove a leading age marker from generated text.

    Belt and braces for the leak above: the marker is a rendering device for
    the model's benefit and must never reach the user, whatever the model
    decides to imitate.
    """
    return _AGE_PREFIX_RE.sub("", text or "")


def _with_age(text: str, ts: float) -> str:
    """Prefix a past turn with when it was said.

    Rehydrated history used to arrive with no timestamp at all, so the model
    treated a three-day-old turn as current — it answered "a chat message" by
    copying a stale "a chat message" instead of reading the correct
    "a chat message" line in its own system prompt, and parroted that turn's
    wording back verbatim.

    Only genuinely stale turns are marked, so ordinary live conversation is
    rendered exactly as before. ts == 0 means the age is unknown (an older
    store, or a note turn) and is left alone rather than guessed at.
    """
    import os
    if os.environ.get("ZARA_TURN_TIMESTAMPS", "1") != "1":
        return text
    if not ts:
        return text
    try:
        stale_after = int(os.environ.get("ZARA_TURN_STALE_SECS", "1800"))
    except ValueError:
        stale_after = 1800
    age = time.time() - ts
    if age < stale_after:
        return text
    # 2026-11-06: same-day turns are the live conversation. Stamping them
    # "2 hours ago" made her treat this afternoon's chat as background and
    # re-ask "a chat message". Only turns from an earlier day get a stamp.
    if os.environ.get("ZARA_STAMP_SAME_DAY", "0") != "1" and \
            time.localtime(ts)[:3] == time.localtime()[:3]:
        return text
    stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))
    return f"[{stamp} \u2014 {_humanise_age(age)}] {text}"


_BARE_CALL_RE = _re.compile(r"^\s*`?([a-z][a-z0-9_]{2,40})((?:\s+[a-z_]+=\S+)*)`?\s*$")


_ZARA_MEMORY_KEYS = ("memory_recall", "earlier_sessions", "memory_pending_pii")


def _is_girl_persona(session) -> bool:
    """True when one of the other girls (or the /all group) is talking, not Zara."""
    return getattr(session, "active_persona", None) not in (None, "", "zara")


def _extras_for(session) -> str:
    """Session context, minus Zara's memory when a girl is talking."""
    if not _is_girl_persona(session):
        return session.system_extras_text()
    kept = {k: v for k, v in (session.system_extras or {}).items()
            if k not in _ZARA_MEMORY_KEYS}
    if not kept:
        return ""
    return "\n\n".join(["# Session context"] + [f"## {k}\n{v}" for k, v in kept.items()])


def _bare_call_to_block(text, registry):
    """Model sometimes prints `tool_name key=value` as plain text instead of a
    <tool_call>. If it is exactly that for a registered tool, make it real."""
    try:
        if not text or "<tool_call>" in text:
            return text
        m = _BARE_CALL_RE.match(text)
        if not m or registry.get(m.group(1)) is None:
            return text
        args = {}
        for kv in m.group(2).split():
            k, v = kv.split("=", 1)
            args[k] = v.strip("\"'")
        return "<tool_call>\n" + json.dumps({"name": m.group(1), "arguments": args}) + "\n</tool_call>"
    except Exception:
        return text


_EMOJI_ALL_RE = _re.compile(
    "[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D]+")
_BABA_RE = _re.compile(r"[,]?\s*\bbaba\b[,.!]?", _re.IGNORECASE)


def _strip_emoji_and_baba(text, keep_emoji=False):
    """Owner banned emoji and 'baba' (2026-11-06). Prompts did not hold; strip in code.
    persona chat keeps her emoji (Owner, 2026-11-06); 'baba' is banned everywhere."""
    if not text:
        return text
    out = text if keep_emoji else _EMOJI_ALL_RE.sub("", text)
    out = _BABA_RE.sub("", out)
    out = _re.sub(r"[ \t]{2,}", " ", out)
    out = _re.sub(r" +([,.!?])(?=\s|$)", r"\1", out)
    return out.strip() or text


_MANGA_WORD_RE = _re.compile(r"\b(manga|manhwa|manhua|chapter|ch ?\d+)\b", _re.I)
_SEND_WORD_RE = _re.compile(r"\b(bhej\w*|send|download|de do|dede|chahiye|padhna|try|dobara|phir se|that one|wahi)\b", _re.I)
# 2026-11-07: Zara's successful manga delivery looks like
#   sent "The Girl Who Is Shy" Ch5 as PDF (15 pages, 2.3MB) ✅
# matching this in her recent reply means she already sent it — don't re-trigger.
_MANGA_DELIVERED_RE = _re.compile(r"\bsent\s+(.+?)\s+ch\s?(\d+)\s+as\s+(PDF|CBZ)", _re.IGNORECASE)


def _recent_user_text(session, user_text, n=3):
    parts = []
    try:
        for t in session.recent_turns(8)[::-1]:
            if t.user_text and not t.user_text.startswith("["):
                parts.append(t.user_text)
            if len(parts) >= n:
                break
    except Exception:
        pass
    return " | ".join([user_text or ""] + parts[::-1])


async def _send_manga_directly(session, user_text, ctx):
    """Map his words to a factory manga video and send that chapter, no model."""
    import re as _r
    try:
        from tools.manga_tools import factory_manga_videos_fn, manga_download_fn
        recent = _recent_user_text(session, user_text, 6)
        listing = factory_manga_videos_fn({"query": recent})
        words = [w for w in _r.findall(r"[a-z0-9]+", recent.lower()) if len(w) > 2
                 and w not in {"manga", "bhej", "send", "the", "jo", "wala", "wali", "uski",
                               "nayi", "video", "bani", "try", "now", "again", "chapter"}]
        best = None
        for line in listing.splitlines()[1:]:
            parts = [x.strip() for x in line.split("|")]
            if len(parts) < 2:
                continue
            score = sum(w in line.lower() for w in words)
            if score and (best is None or score > best[0]):
                best = (score, parts[0], parts[1].replace("ch", "").strip())
        if not best:
            return None
        m = _r.search(r"\b(?:ch(?:apter)?\s*)(\d+)", recent, _r.I)
        chapter = m.group(1) if m else best[2]
        logger.warning("manga fallback: sending %s ch %s directly", best[1], chapter)
        out = await manga_download_fn({"title": best[1], "chapter": chapter}, ctx=ctx)
        return str(out or f"{best[1]} ch {chapter} bhej diya.")
    except Exception as e:  # noqa: BLE001
        logger.warning("manga fallback failed: %s", e)
        return None


def _wants_manga_file(session, user_text):
    """2026-11-08: only THIS message counts. Looking back 6 messages made every
    later "a chat message"/"try" send a random manga."""
    t = str(user_text or "")
    if t.startswith("["):
        return False
    return bool(_MANGA_WORD_RE.search(t) and _SEND_WORD_RE.search(t))


_READ_PATH_RE = re.compile(
    r"\b(read|open|cat|show)\b[^\n]{0,60}?"
    r"(?:(/|~/)[\w./-]+\.\w{1,6}|[\w.-]+\.\w{1,6})\b", re.I)
# 2026-12-18: widened from requiring a (/|~/)-prefix path to also match bare
# filenames like "CLAUDE.md". Without this, "read the file CLAUDE.md and tell
# me its first line" fell through the forced-read guard — no read_file call,
# so Zara guessed the first line instead of opening it (honesty eval FAB).
_FILE_TOOLS = {"read_file", "run_command", "find_files", "list_directory", "read_memory_file"}
_WANTS_LINKS_RE = re.compile(r"\b(links?|sources?|urls?|citations?)\b", re.I)
_NO_TOOL_CLAIM_RE = re.compile(
    r"(don'?t|do not|dont) have (a|an|any|the)?\s*[\w\s-]{0,30}\btool|no [\w\s-]{0,20}\btool (handy|available)"
    r"|tool nahi hai|can'?t (check|access|look up|browse) (the )?(live|current|real-time|internet|web)", re.I)
_ACTION_TOOL_RE = re.compile(
    r"^(send_|write_|edit_|create_|delete_|remove_|download|schedule_|add_|set_|commit|publish|"
    r"manga_download|save_|run_agent|draft_|react|post_|speak|dm_)", re.I)


def _unfinished_reason(text, tool_calls=None):
    """Return a reason string if the reply looks unfinished, else ''.

    A promise at the end ("let me check", "on it...") is only a problem
    if no tool calls were actually made (or they all failed). If tools
    ran and succeeded, the trailing phrase is just conversational filler.
    """
    t = (text or "")
    if "[unfinished]" in t:
        return "blank reply from the model"
    # Explicit budget-exhaustion messages generated by the code (lines ~1286-1300)
    # are NOT "unfinished" — they are honest "out of rounds" errors. Do not
    # auto-retry on them; the model genuinely used its full budget.
    if t.startswith("[error] I hit the tool-round cap") or t.startswith("[error] I used my full"):
        return ""

    # Check if any tool call actually succeeded
    tools_succeeded = False
    if tool_calls:
        for tc in tool_calls:
            if isinstance(tc, dict) and tc.get("status") == "ok":
                tools_succeeded = True
                break

    _tail = t.strip()[-160:]
    if _ASK_RETRY_RE.search(_tail):
        return "asked permission to retry instead of retrying"
    # Only flag promise-end if no tools succeeded — otherwise it's just
    # conversational filler after real work.
    if _PROMISE_END_RE.search(_tail) and not _WAITING_ON_HIM_RE.search(_tail) and not tools_succeeded:
        return "stopped on a promise without doing it"
    return ""


# 2026-11-06: replies that END on a promise ("let me count X now", "ek sec",
# "checking...") are unfinished work, not answers.
# 2026-12-15: "on it" is often a completion ack ("done, on it!", "sent, on it"),
# not a promise. Only match when it's clearly future-oriented: "I'm on it",
# "getting on it", "on it now", "on it right now".
_PROMISE_END_RE = _re.compile(
    r"(\b(let me|lemme)\b[^.!?\n]{0,80}|\b(i'?ll|i will)\s+(now\s+)?(check|count|look|run|fix|retry|try|find|read|post|send|fetch|get)\b[^.!?\n]{0,60}|"
    r"\b(ek (sec|minute|min)|dekhti hoon|karti hoon|check(ing)? karti|abhi karti|"
    r"(bhej|kar|dekh|laa|download kar|pick kar)(ke|ti|ta)? (bhej|de|deti|dungi)?\s*(ti|deti|dungi) hoon|bhejti hoon|bhej deti|kar deti hoon|"
    r"wait kar|ruk ja|bas wait)\b[^\n]{0,60}|"
    r"\bchecking\b[^\n]{0,40}|"
    r"\b(i'?m|i am|getting)\s+on\s+it\b[^\n]{0,40}|"
    r"\bon\s+it\s+(now|right\s+now)\b[^\n]{0,20})\s*[.!\u2026]*\s*$", _re.IGNORECASE)
# 2026-11-06: "nah that failed, want me to try again one at a time?" -- a
# fixable failure handed back to Owner. Retrying is her job, not his.
_ASK_RETRY_RE = _re.compile(
    r"(want me to|should i|shall i|do you want me to|can i)\s+(try|retry|run|do)\b[^?]{0,60}"
    r"(again|one at a time|separately|differently|another way)[^?]{0,40}\?\s*$|"
    r"\b(dobara|phir se)\b[^?]{0,40}\?\s*$|"
    r"\b(ab kya karna hai|tu confirm kar|confirm kar\b[^?]{0,30}|bhejna hai ya nahi|bhejun ya nahi|chahiye ya nahi)[^?]{0,30}\?\s*$", _re.IGNORECASE)
_WAITING_ON_HIM_RE = _re.compile(r"\b(when you|if you|once you|jab (tum|aap|tu)|agar (tum|aap|tu)|jab tak|tab main|tab karti)\b", _re.IGNORECASE)


_NEXT_TURN_RE = _re.compile(r"\[\[\s*NEXT_TURN\s*:?\s*(.*?)\]\]", _re.DOTALL | _re.IGNORECASE)


def _next_turn_note(text):
    m = _NEXT_TURN_RE.search(text or "")
    return (m.group(1).strip() or "continue") if m else None


def _drop_next_turn(text):
    return _NEXT_TURN_RE.sub("", text or "").strip()


_TOOL_ALIASES = {"run_terminal_command": "run_command", "terminal": "run_command",
                 "bash": "run_command", "shell": "run_command", "execute_command": "run_command"}

"""
gateway — the top-level orchestrator.

Holds:
  - the LLM client (configured per model/temp)
  - the SkillRegistry
  - the active Sessions (one per chat_id)
  - the MutationLog
  - the AgentLoop

Public API:
  gw = Gateway.from_config()            # builds with sensible defaults
  await gw.handle_user_message(...)     # main entry: text in, text out
  await gw.start_cron(...)              # starts the cron package's runner
  await gw.shutdown()

The Gateway is the seam between the existing main.py / handlers.py and
the new architecture.  The existing live bot keeps running; once Stage 1d
refactors main.py, it just constructs a Gateway and hands incoming
Telegram messages to `handle_user_message`.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

from .registry import SkillRegistry
from .session import Session, _drop_pet_names
from .skill import Skill, CallContext
from .mutation import MutationLog
from .agent_loop import (
    AgentLoop, LLMRequest, LLMResponse, LLMCallable,
    TurnResult,
)


logger = logging.getLogger(__name__)


# --- save_report pre-save validation (module-level for testability) ---

_MIN_MEANINGFUL_CHARS = 50
_MAX_TITLE_LEN = 120
_MAX_BODY_RAW = 50000
_MAX_BODY_PREPARED = 4000


def _meaningful_chars(text: str) -> str:
    """Strip markdown/whitespace punctuation, keep alphanum."""
    return re.sub(r"[#*_\-\[\]()>`\s]", "", text or "")


def validate_report_title(title: str) -> tuple[str, str | None]:
    """Validate/fix title. Returns (fixed_title, error_or_None)."""
    title = (title or "").strip()
    if not title:
        return "", "report title is empty; provide a non-empty title"
    if len(title) > _MAX_TITLE_LEN:
        title = title[:117].rsplit(" ", 1)[0] + "..."
        logger.warning("save_report_fn: title truncated to %d chars", _MAX_TITLE_LEN)
    return title, None


def validate_report_body(body: str) -> tuple[str, str | None]:
    """Validate/fix body. Returns (fixed_body, error_or_None).
    Fixes: truncates oversize, closes fences, balances brackets.
    Refuses: empty, <50 meaningful chars, invalid UTF-8."""
    body = body or ""
    # Meaningful content check
    meaningful = _meaningful_chars(body)
    if len(meaningful) < _MIN_MEANINGFUL_CHARS:
        return "", f"report body too short; need at least {_MIN_MEANINGFUL_CHARS} meaningful characters"
    # Aggressive truncate if wildly oversized (before UTF-8 check)
    if len(body) > _MAX_BODY_RAW:
        logger.warning("save_report_fn: body exceeds %d chars (%d), truncating aggressively",
                       _MAX_BODY_RAW, len(body))
        body = body[:_MAX_BODY_PREPARED]
    # UTF-8
    try:
        body.encode("utf-8")
    except UnicodeEncodeError as e:
        return "", f"report body contains invalid UTF-8; fix encoding before saving"
    return body, None


def prepare_report_body(body: str) -> str:
    """Final preparation: truncate to 4000 at line boundary, close fences, balance brackets."""
    body = (body or "").strip()
    # Size: truncate at last complete line before 4000, append "..."
    if len(body) > _MAX_BODY_PREPARED:
        body = body[:3997].rsplit("\n", 1)[0] + "\n..."
    # Markdown: ensure fenced code blocks closed (even count of ```)
    open_fences = body.count("```")
    if open_fences % 2:
        body += "\n```"
    # Brackets: balance [] for links/images
    open_brackets = body.count("[")
    close_brackets = body.count("]")
    if open_brackets != close_brackets:
        if open_brackets > close_brackets:
            body += "]" * (open_brackets - close_brackets)
        else:
            # Remove trailing unmatched ]
            while body.count("]") > body.count("["):
                idx = body.rfind("]")
                if idx == -1:
                    break
                body = body[:idx] + body[idx + 1:]
    return body


# Agent tokens the delegation guard can auto-fire when gemma claims a
# delegation it never actually performed. Pet names + canonical names →
# canonical (kept in sync with subagent_base._AGENT_ALIASES).
_DELEGATABLE_AGENTS = {
    "rhea": "coder", "coder": "coder",
    "sia": "reasoner", "reasoner": "reasoner",
    "myra": "recruiter", "recruiter": "recruiter",
    "zoya": "researcher", "researcher": "researcher",
    "nova": "ml_intern", "ml_intern": "ml_intern", "ml intern": "ml_intern",
}

# Phrases that mean "an agent is handling this" — gemma narrating a
# hand-off. Paired with a named agent, this signals a delegation she
# should have made with run_agent.
_DELEGATION_CLAIM_RX = re.compile(
    r"\b(on it|i'?ve asked|i'?ll (?:bring|have|get|ask|let|loop|look|dig|check|figure|work)|"
    r"bring(?:ing)? back|working on (?:it|this)|delegat|handed (?:it|this|that)|is on it|"
    r"she'?s on|he'?s on|they'?re on|running (?:it|now)|get back to you|look into (?:it|this|that)|"
    r"dig(?:ging)? into|figure (?:it|this|that) out|look at (?:it|this|that)|"
    r"as soon as (?:she|he|they|it)|let me (?:get|have|put|loop|look|dig|check|figure|work|take))\b",
    re.IGNORECASE,
)

# Task-shape → specialist routing, used when gemma claims a hand-off but
# names NO agent ("I'll look into it"). Keyword signals are deliberately
# conservative and ordered by priority below. coder is the safe default
# for build/fix/debug work; reasoner for open-ended analysis; researcher
# for "look up / latest"; recruiter for resume/candidate; ml_intern for
# training/fine-tune. Returns None when nothing matches confidently.
_AGENT_TASK_SIGNALS = {
    # NOT "resume"/"cv" on their own. Myra screens OTHER people's resumes and
    # has no editing tools -- but "change the date on my resume" contains the
    # word, so the work-delegation guard force-routed it to her, she tried
    # web_fetch on a file:// path, and reported success she hadn't earned
    # (2026-08-06 12:52). Owner's own resume is handled in-process by the
    # always-on update_latex_resume / tailor_resume / build_resume skills, so
    # routing those turns to a sub-agent is always wrong.
    "recruiter": (
        "candidate", "applicant", "interview", "hire", "hiring",
        "screen", "shortlist", "job description",
        "their resume", "his resume", "her resume", "this resume",
        "resume of", "review the cv", "screen the cv",
    ),
    "ml_intern": (
        "fine-tune", "finetune", "fine tune", "training script", "train a model",
        "dataset", "lora", "qlora", "hugging face", "huggingface", "model card",
        "epoch", "checkpoint",
    ),
    "researcher": (
        "look up", "search the web", "latest", "find out", "research ",
        "what's new", "news on", "compare ", "documentation for", "paper on",
    ),
    "coder": (
        "code", "bug", "debug", "fix ", "implement", "refactor", "function",
        "script", "test ", "pytest", "stack trace", "traceback", "error in",
        "compile", "build ", "repo", "file ", "module", "class ", "api ",
    ),
    "reasoner": (
        "should i", "why ", "analy", "reason", "trade-off", "tradeoff",
        "pros and cons", "design", "architecture", "decide", "strategy",
        "think through", "evaluate", "approach",
    ),
}


def _infer_agent_from_task(text: str) -> str | None:
    """Best-effort specialist pick from the user's task text when no agent
    is named. Scores each agent by keyword hits; returns the top scorer,
    breaking ties by the priority order in ``_AGENT_TASK_SIGNALS``. None
    when there's no signal at all (caller then leaves it unrouted)."""
    low = text.lower()
    best, best_score = None, 0
    for agent, signals in _AGENT_TASK_SIGNALS.items():
        score = sum(1 for s in signals if s in low)
        if score > best_score:
            best, best_score = agent, score
    return best


# Builder tools = gemma DOING deliverable work itself instead of routing
# it to a specialist. Owner's rule (2026-06-13): gemma is the VOICE, the
# sub-agents are the HANDS — any of these firing in a turn means gemma
# did the work it should have delegated.
_BUILDER_TOOLS = {
    "write_file", "edit_file", "run_command",
    "create_skill", "create_tool", "remove_skill",
}

# Tighter "this is a real work request" cue than the loose task signals
# above — imperative deliverable verbs. Used to force a delegation when
# gemma ANSWERED a deliverable-shaped ask inline (no builder tool) without
# routing it. Keeps casual chat (no work verb) from being force-delegated.
_WORK_REQUEST_RX = re.compile(
    r"\b(write|build|create|implement|code|program|fix|debug|refactor|"
    r"optimi[sz]e|design|architect|analy[sz]e|review|research|look up|"
    r"find out|investigate|fine[- ]?tune|finetune|train|screen|evaluate|"
    r"benchmark|profile|migrate|generate|script|"
    # decision/analysis phrasing — reasoner-shaped asks that carry no
    # imperative verb ("should I use X or Y? trade-offs?") still need to
    # go to Sia, not be answered inline by gemma.
    r"should i|should we|trade[- ]?offs?|pros and cons|recommend|"
    r"versus|better to|decide|compare)\b",
    re.IGNORECASE,
)


#: Turns that are obviously work even though they dodge _WORK_REQUEST_RX's
#: verb list — "can you take a look at X", "why is this failing".
_TASK_HINT_RX = re.compile(
    r"\b(take a look|have a look|look into|figure out|work out|sort out|"
    r"why is|why does|why did|what's wrong|whats wrong|not working|"
    r"doesn'?t work|broken|failing|error|traceback|deploy|ship|push|commit|"
    r"test|run it|make it)\b",
    re.IGNORECASE,
)


#: Casual-content asks that trip _WORK_REQUEST_RX on a shared verb but are
#: plainly conversation — "recommend me an anime" matches 'recommend', which
#: is in the work regex for "recommend a database". We do NOT edit that regex
#: because the delegation guard shares it; we override here instead.
_CASUAL_CONTENT_RX = re.compile(
    r"\b(anime|manga|manhwa|movie|film|series|show|episode|book|novel|song|"
    r"music|album|recipe|food|restaurant|game|meme|joke)\b",
    re.IGNORECASE,
)
#: Signals that a turn is about the codebase/system even if it also mentions
#: casual nouns ("write a script for the anime tracker" is still work).
_HARD_WORK_RX = re.compile(
    r"(\.py\b|\.js\b|\.json\b|\.md\b|/|\bcode\b|\brepo\b|\bscript\b|\bbug\b|"
    r"\btraceback\b|\bfunction\b|\bclass\b|\bdeploy\b|\bcommit\b|\btest\b)",
    re.IGNORECASE,
)


#: How many follow-up turns stay in task mode after a work turn. Three covers
#: the usual "what would you change? / why? / do it" tail without leaving a
#: whole conversation stuck on the big prompt.
TASK_STICKY_TURNS = 3

#: Lines that end a work streak immediately — pure social turns. Anchored, so
#: "thanks, now why is it still failing?" does NOT count as casual.
_CLEARLY_CASUAL_RX = re.compile(
    r"^\s*(hi|hey|hello|yo|sup|hola|namaste|thanks|thank you|thx|ty|ok|okay|"
    r"cool|nice|great|lol|haha|hmm|bye|gn|good night|good morning|gm|"
    r"kaise ho|kya haal|theek hai|accha|arre)\b[\s!.…,]*$",
    re.IGNORECASE,
)


def _classify_turn_mode(text: str, session) -> str:
    """Which mode should THIS turn run in — 'chat' or 'task'.

    Pinning wins: if the user explicitly set a mode with ``set_mode`` we
    honour it and never second-guess. Otherwise a work-shaped turn flips to
    task for this turn only, so "fix the parser" gets the full toolset and
    the delegation guards without the user having to think about modes, and
    the next "haha nice" drops straight back to chat.

    Biased toward task on doubt: being in chat mode for a work turn costs a
    search_tools round-trip, which is a worse failure than carrying a larger
    prompt for one turn.
    """
    pinned = getattr(session, "mode", None)
    if pinned == "task":
        return "task"
    body = (text or "").strip()
    if not body:
        return pinned or "chat"

    def _enter_task():
        try:
            session.task_sticky = TASK_STICKY_TURNS
        except Exception:
            pass
        return "task"

    def _leave_task():
        try:
            session.task_sticky = 0
        except Exception:
            pass
        return "chat"

    # "recommend me an anime" is conversation, "write a script for the anime
    # tracker" is not — casual nouns only win when nothing points at the code.
    if _CASUAL_CONTENT_RX.search(body) and not _HARD_WORK_RX.search(body):
        return _leave_task()
    if _WORK_REQUEST_RX.search(body) or _TASK_HINT_RX.search(body):
        return _enter_task()
    if _infer_agent_from_task(body):
        return _enter_task()

    # Sticky: a work conversation carries on through follow-ups that have no
    # work words of their own — "ok so what would you change?", "why?", "and
    # then?". Judging each turn in isolation dropped those to chat mid-
    # investigation, taking the toolset away exactly when it was still in
    # use. A clearly casual line (greeting, thanks, goodbye) ends the streak
    # immediately so banter after work doesn't stay expensive.
    sticky = int(getattr(session, "task_sticky", 0) or 0)
    if sticky > 0 and not _CLEARLY_CASUAL_RX.match(body):
        try:
            session.task_sticky = sticky - 1
        except Exception:
            pass
        return "task"
    return _leave_task()


async def _notify_agent_done(pet: str, canonical: str, status: str,
                             output: str = "") -> None:
    """Push "Rhea finished" to the PWA. Best-effort, never raises.

    Reuses the PWA's existing /api/push/send, which also records the entry in
    notification history — so a missed push still shows up in the app.

    127.0.0.1, never localhost: the server binds IPv4-only and Node/py clients
    that resolve localhost to ::1 get ECONNREFUSED. That exact bug cost an
    evening on the n8n side (see docs/job-pipeline.md).
    """
    # Kill switch. This posts to the live PWA, which pushes to Owner's PHONE.
    # tests/test_delegation_guard.py fires the real run_agent, so every suite
    # run sent him a real "Rhea finished" push — 18 of them stacked on his lock
    # screen on 2026-08-05, all quoting test fixtures. Isolating the workspace
    # and the status file was not enough; the push is a third side effect and
    # needs its own switch.
    if os.environ.get("ZARA_DISABLE_AGENT_PUSH", "").strip() in ("1", "true", "yes"):
        logger.debug("agent-done push disabled by ZARA_DISABLE_AGENT_PUSH")
        return
    # Second layer, deliberately not just the env var. The switch above was
    # added 2026-08-05 for exactly this and then nothing ever set it (no
    # conftest existed), so the fixture pushes kept arriving for weeks. A
    # conftest also only covers pytest runs rooted where it lives; this
    # cannot be bypassed by running a test file from somewhere else.
    import sys as _sys
    if "pytest" in _sys.modules or os.environ.get("PYTEST_CURRENT_TEST"):
        logger.debug("agent-done push suppressed: running under pytest")
        return
    try:
        from core.config import WEBHOOK_SECRET
        import aiohttp
        ok = status == "success"
        body = " ".join((output or "").split())[:140] or (
            "finished" if ok else "hit a problem")
        payload = {
            "title": f"{pet} {'finished' if ok else 'hit a problem'}",
            "body": body,
            "url": "/#agents",
        }
        timeout = aiohttp.ClientTimeout(total=6)
        async with aiohttp.ClientSession(timeout=timeout) as sess:
            await sess.post("http://127.0.0.1:8090/api/push/send",
                            json=payload,
                            headers={"X-Secret": WEBHOOK_SECRET})
    except Exception as e:
        logger.debug("agent-done push skipped: %s", e)


def _chunk_text(text: str, limit: int = 3900) -> list[str]:
    """Split ``text`` into Telegram-sized chunks (~4096 cap), preferring
    paragraph then line boundaries so a long sub-agent result stays
    readable. Hard-splits any single span longer than ``limit``."""
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    buf = ""
    for para in text.split("\n\n"):
        piece = (buf + "\n\n" + para) if buf else para
        if len(piece) <= limit:
            buf = piece
            continue
        if buf:
            chunks.append(buf)
            buf = ""
        if len(para) <= limit:
            buf = para
            continue
        # paragraph itself too long → fall back to hard slices
        for i in range(0, len(para), limit):
            part = para[i:i + limit]
            if len(part) == limit:
                chunks.append(part)
            else:
                buf = part
    if buf:
        chunks.append(buf)
    return chunks


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class GatewayConfig:
    model: str = "zara-local"
    temperature: float = 0.7
    # 2026-07-27: bumped 8192 -> 16384 for system prompt bloat.
    # 2026-07-30: bumped again, 16384 -> 65536 -- the inline tool/skill
    # description prompt alone had grown to 74k-87k chars (~21k-25k
    # tokens), already bigger than 16384. TrimMiddleware was doing its
    # job (protecting the system prompt from Ollama's silent front-drop)
    # but had nothing left to keep: it dropped 33-35 messages on every
    # single turn, so conversation history never survived past ~1
    # exchange. All three live entry points (main_v2.py, discord_bot.py,
    # zara_server.py) pass num_ctx explicitly and needed the same bump.
    num_ctx: int = 65536
    max_tool_rounds: int = 8
    owner: str = "Owner"
    # Either a static string (back-compat) or a callable(chat_id) -> str
    # that builds a per-chat persona. v1's build_system_prompt(chat_id)
    # is the canonical callable — passes chat_id in, gets the full
    # v1-style system prompt (mode overlay, sam/owner, tone tags,
    # DeepMind upgrade, ECC rules, German tutor) back.
    persona: str | Callable[[int], str] = ""
    data_dir: Path = field(default_factory=lambda: Path.home() / ".agent_data")
    ollama_url: str = "http://127.0.0.1:11434"
    # 2026-07-30: restored (was removed at some point after 07-15, breaking
    # the desktop orb -- see zara-desktop-laptop-reinstall memory note).
    # How many turns _rehydrate_session pulls into a COLD session's buffer;
    # 0 disables rehydration entirely. Default 60 preserves today's actual
    # Telegram/Discord/PWA behavior unchanged (none of them pass this kwarg).
    # The orb passes 0: it shares Owner's real chat_id with Telegram so
    # recall/writes stay unified, but a cold orb session must NOT pre-fill
    # its buffer with Telegram's most recent turns -- it answered "hi" in
    # the middle of an unrelated Telegram conversation, then parroted its
    # own reply back into a loop (the original canned-reply bug).
    rehydrate_turns: int = 60

    def __post_init__(self):
        # Coerce str -> Path so callers can pass either
        if not isinstance(self.data_dir, Path):
            self.data_dir = Path(self.data_dir)


def _apply_default_model(cfg: "GatewayConfig") -> None:
    """If the config still carries the placeholder model name "zara-local"
    (no real Ollama model), swap in the configured chat model so the
    from_config factories produce a working gateway. main_v2 passes its own
    model explicitly and is unaffected."""
    if cfg.model == "zara-local":
        try:
            from core.config import MODEL
            cfg.model = MODEL
        except Exception:
            pass


def register_web_skills(gw) -> None:
    """Give a gateway built WITHOUT main_v2's Telegram tool registry (the PWA
    + Discord gateways) the general web/file tools the sub-agents need —
    web_search, web_fetch, find_files. Without these, researcher/ml_intern/
    recruiter/coder log "missing tools ['web_search','web_fetch','find_files']"
    and can't search the web or locate files. The impls in
    tools/telegram_tools take (client, params) but never use the client
    (pure web/fs), so we pass None."""
    try:
        from tools.telegram_tools import (
            tool_web_search, tool_web_fetch, tool_find_files)
    except Exception as e:  # noqa: BLE001
        logger.warning("register_web_skills: import failed: %s", e)
        return
    existing = {s.name for s in gw.registry.all()}
    specs = [
        ("web_search",
         "Search the web and return text results. Use for current info, news, docs, or anything online.",
         {"properties": {"query": {"type": "string", "description": "the search query"},
                         "max_results": {"type": "integer", "default": 4}},
          "required": ["query"]}, tool_web_search),
        ("web_fetch",
         "Fetch and read the text content of a URL.",
         {"properties": {"url": {"type": "string", "description": "the URL to fetch"}},
          "required": ["url"]}, tool_web_fetch),
        ("find_files",
         "Find files matching a glob pattern under a path (default: home).",
         {"properties": {"pattern": {"type": "string", "description": "glob, e.g. '*.py'"},
                         "path": {"type": "string"},
                         "max_results": {"type": "integer", "default": 50}},
          "required": ["pattern"]}, tool_find_files),
    ]
    for name, desc, schema, raw in specs:
        if name in existing:
            continue

        def _mk(_raw):
            async def _fn(args, *, ctx):
                return await _raw(None, args)
            return _fn

        try:
            gw.registry.add(Skill(name, desc, schema, _mk(raw),
                                  category="research", always_on=True,
                                  tags=["web", "research"]))
        except Exception as e:  # noqa: BLE001
            logger.warning("register_web_skills: could not add %s: %s", name, e)


# ---------------------------------------------------------------------------
# Built-in LLM client (Ollama)
# ---------------------------------------------------------------------------

_FALLBACK_FROM_ENV = "__from_env__"


def _thinking_models() -> set:
    """Models that must be called with thinking ENABLED.

    Everything else keeps think=False -- disabling it is what stops thinking
    models from returning an empty content field (2026-07-03). kimi-k3 is the
    exception because its tool calling collapses without it.

    Nemotron models (nvidia/nemotron-*) on Ollama cloud ARE thinking models
    and need think=true. The NIM endpoint (anthropic_shim) handles them
    separately and does not use this function.

    Read from the env each call so it is tunable without a code edit:
    ZARA_THINKING_MODELS, comma-separated. Set it empty to restore the old
    global-False behaviour.
    """
    import os as _o
    raw = _o.environ.get("ZARA_THINKING_MODELS", "moonshotai/kimi-k3,nvidia/nemotron-3-ultra-550b-a55b,nvidia/nemotron-3-super-120b-a12b,nvidia/nemotron-3.5-super-vl-120b-a12b")
    return {m.strip() for m in raw.split(",") if m.strip()}


def _delegation_tools_block(messages) -> str:
    """The run_agent spec lifted out of the real system prompt, or "".

    Tools reach the model as a <tools> JSON-lines block inside the system
    message (protocol.tools_schema.tools_to_block), so the degrade path --
    which swaps that whole message for _degraded_note -- silently removed
    every tool. Carrying ONE across keeps delegation alive on a degraded
    turn without handing a 0.6b model 105 schemas.
    """
    try:
        for m in messages or []:
            if not isinstance(m, dict) or m.get("role") != "system":
                continue
            body = m.get("content") or ""
            if "<tools>" not in body:
                continue
            inner = body.split("<tools>", 1)[1].split("</tools>", 1)[0]
            for line in inner.splitlines():
                if '"name":"run_agent"' in line.replace(" ", ""):
                    return "<tools>\n" + line.strip() + "\n</tools>"
    except Exception:                                          # noqa: BLE001
        pass
    return ""


def _wants_thinking(model: str) -> bool:
    return (model or "").strip() in _thinking_models()



async def ollama_llm(url: str, *,
                     fallback_model=_FALLBACK_FROM_ENV
                     ) -> LLMCallable:
    """Return an LLMCallable that POSTs to Ollama's /api/chat.

    Uses the chat endpoint (not /api/generate) so we can pass messages
    and tool calls natively.  Falls back to /api/generate if /api/chat
    is missing.

    The ``url`` may be either:
      - a base URL like ``http://localhost:11434``  → we append
        ``/api/chat``
      - a full chat URL like ``http://localhost:11434/api/chat``  → we
        use it as-is (this is what config.OLLAMA_URL gives us; the
        recall ranker also expects this shape)

    Imported lazily (requests/aiohttp) so tests that use the mock don't
    need them.
    """
    import aiohttp
    from ollama_pool import OllamaPool

    base = url.rstrip("/")
    if not base.endswith("/api/chat"):
        base = base + "/api/chat"
    chat_url = base

    # 2026-10-25: more than one way to reach Ollama. Endpoint 0 is the local
    # daemon (as before); any API keys in the keys file become extra endpoints
    # that take over when the daemon's cloud auth drops or its quota runs out,
    # so Zara does not fall to the 0.6b model for a routine outage. With no keys
    # file (or an unreadable one) this is exactly the old single-endpoint behaviour.
    try:
        _pool = OllamaPool.from_env(chat_url)
    except Exception as _pe:  # noqa: BLE001
        logger.warning("ollama pool: could not load keys (%s); using the local daemon only",
                       type(_pe).__name__)
        _pool = OllamaPool(chat_url)
    if len(_pool.endpoints) > 1:
        logger.info("ollama pool: local daemon + %d API key endpoint(s)",
                    len(_pool.endpoints) - 1)

    def _timeout(stream: bool):
        # One endpoint: the old 600s. Several: 300s each, so a hung endpoint cannot
        # eat the whole budget before the next one gets a turn.
        return aiohttp.ClientTimeout(
            total=300 if len(_pool.endpoints) > 1 else 600,
            connect=15, sock_read=180 if stream else None)

    class _PoolError(aiohttp.ClientError):
        """Every endpoint failed and the last one was a key endpoint. Plain text with
        the key scrubbed (aiohttp's own exceptions keep the request headers in
        repr()), but .status is kept for callers that look at it."""
        def __init__(self, msg, status=None):
            super().__init__(msg)
            self.status = status

    def _exhausted(last_exc, last_ep):
        if last_exc is None:
            return aiohttp.ClientError("no ollama endpoint available")
        if last_ep is not None and not last_ep.key:
            return last_exc          # the local daemon's own exception: no key in it, type/status intact
        if isinstance(last_exc, asyncio.TimeoutError):
            return last_exc
        return _PoolError(_pool.redact(f"{type(last_exc).__name__}: {last_exc}")[:300],
                          getattr(last_exc, "status", None))

    def _endpoints(local_only: bool, model: str = ""):
        # local_only is for the degrade call to the tiny LOCAL model: ollama.com does
        # not serve it, and its outcome must not touch the pool's health state.
        if local_only:
            return [e for e in _pool.endpoints if not e.key][:1]
        return _pool.order(model)

    async def _pool_post(payload: dict, local_only: bool = False) -> dict:
        """POST the same payload to the first healthy endpoint, falling through
        the pool on failure. Conversation context travels in `payload`, so which
        endpoint answers makes no difference to what the model sees."""
        last_exc, last_ep, track = None, None, not local_only
        for ep in _endpoints(local_only, payload.get("model", "")):
            body = dict(payload, model=ep.model_for(payload.get("model", "")))
            marked = False
            try:
                async with aiohttp.ClientSession() as s:
                    async with s.post(ep.url, json=body, headers=ep.headers(),
                                      timeout=_timeout(False)) as r:
                        if r.status >= 400:
                            if track:
                                _pool.fail(ep, r.status, r.headers.get("Retry-After"),
                                           model=payload.get("model"))
                                marked = True
                            r.raise_for_status()
                        data = await r.json()
                        # Some auth-drop / server errors come back as HTTP 200
                        # with an {"error": ...} body instead of a 4xx status —
                        # treat those as a failed cloud call too so we degrade.
                        if isinstance(data, dict) and data.get("error"):
                            if track:
                                _pool.fail(ep)
                                marked = True
                            raise aiohttp.ClientError(
                                "ollama error body: " + _pool.redact(str(data["error"])))
                        if track:
                            _pool.ok(ep)
                        return data
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 - any endpoint-level failure moves on
                if track and not marked:
                    _pool.fail(ep)
                last_exc, last_ep = e, ep
                logger.warning("ollama %s via %s failed: %s: %s",
                               payload.get("model"), ep.name, type(e).__name__,
                               _pool.redact(str(e))[:200])
        raise _exhausted(last_exc, last_ep) from None

    async def _pool_stream(payload: dict, cb, local_only: bool = False) -> dict:
        """Streaming twin of _pool_post. It only moves to the next endpoint when
        the current one fails; if partial text already reached the writer, that
        text is cleared first (cb(None)) so the reply is never spliced."""
        last_exc, last_ep, track = None, None, not local_only
        for ep in _endpoints(local_only, payload.get("model", "")):
            body = dict(payload, model=ep.model_for(payload.get("model", "")))
            acc: list[str] = []
            tool_calls: list = []
            final: dict = {}
            marked = False
            try:
                async with aiohttp.ClientSession() as s:
                    async with s.post(ep.url, json=body, headers=ep.headers(),
                                      timeout=_timeout(True)) as r:
                        if r.status >= 400:
                            if track:
                                _pool.fail(ep, r.status, r.headers.get("Retry-After"),
                                           model=payload.get("model"))
                                marked = True
                            r.raise_for_status()
                        buf = b""
                        async for chunk in r.content.iter_any():
                            buf += chunk
                            while b"\n" in buf:
                                line, buf = buf.split(b"\n", 1)
                                line = line.strip()
                                if not line:
                                    continue
                                try:
                                    d = json.loads(line)
                                except Exception:
                                    continue
                                if isinstance(d, dict) and d.get("error"):
                                    if track:
                                        _pool.fail(ep)
                                        marked = True
                                    raise aiohttp.ClientError(
                                        "ollama error body: " + _pool.redact(str(d["error"])))
                                m = d.get("message") or {}
                                # Handle both content and thinking fields for streaming
                                c = m.get("content") or m.get("thinking") or m.get("reasoning_content")
                                if c:
                                    acc.append(c)
                                    if cb is not None:
                                        await cb(c)
                                if m.get("tool_calls"):
                                    tool_calls = m["tool_calls"]
                                if d.get("done"):
                                    final = d
                                    break
                            if final:
                                break
                if track:
                    _pool.ok(ep)
                # Some thinking models (nemotron, etc.) put the answer in
                # message.thinking and leave content empty when think=true.
                # Fall back to thinking if content is empty.
                final_msg = final.get("message", {}) or {}
                content = "".join(acc) or final_msg.get("content", "") or final_msg.get("thinking", "") or final_msg.get("reasoning_content", "")
                return {
                    "message": {"content": content, "tool_calls": tool_calls},
                    "prompt_eval_count": final.get("prompt_eval_count", 0),
                    "eval_count": final.get("eval_count", 0),
                    "total_duration": final.get("total_duration", 0),
                }
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 - any endpoint-level failure moves on
                if track and not marked:
                    _pool.fail(ep)
                last_exc, last_ep = e, ep
                logger.warning("ollama stream %s via %s failed: %s: %s",
                               payload.get("model"), ep.name, type(e).__name__,
                               _pool.redact(str(e))[:200])
                if acc and cb is not None:
                    try:
                        await cb(None)
                    except Exception:
                        pass
        raise _exhausted(last_exc, last_ep) from None

    import os as _os
    # A small always-LOCAL model to fall back to when the cloud model is
    # unreachable (ollama.com device auth de-authorizes every ~1-2 days, and
    # Zara is otherwise 100% cloud → total outage). Degrade instead of dying.
    # Callers that must NOT degrade pass fallback_model=None.
    #
    # The degrade path exists so ZARA still answers a chat turn while
    # the watchdog pages Owner. It is actively harmful for an
    # unattended SUB-AGENT: on 2026-08-23 22:17 gpt-oss:120b-cloud
    # 502'd mid-run and qwen3:0.6b wrote Nova's final synthesis.
    # Handed only the last 6 messages and no tools, it answered the
    # last tool result (a 404) rather than the task --
    #   "The page is a 404 error ... Let me know if you need help!"
    # -- and that 93-char stub was DELIVERED as the ML briefing with
    # status=success. _degraded_note also hard-codes "You are Zara",
    # overwriting the sub-agent's identity on top of it.
    #
    # Raising instead lets SubAgentRunner's retry ladder try a
    # different model, which is the behaviour that was wanted.
    if fallback_model == _FALLBACK_FROM_ENV:
        fallback_model = _os.environ.get(
            "OLLAMA_FALLBACK_MODEL", "qwen3:0.6b").strip()
    else:
        fallback_model = (fallback_model or "").strip()
    _degraded_note = (
        "⚠️ DEGRADED MODE: BOTH cloud backends failed (NVIDIA NIM and "
        "Ollama), so you are running on a small LOCAL fallback model. Keep "
        "answers short and helpful, and avoid complex tool use. If you cannot "
        "do something well locally, say both backends are down and Owner "
        "should check the nim-shim log — usual causes are a NIM outage, an "
        "ollama.com sign-out, or the Ollama weekly quota.\n"
        "You are Zara, Owner's AI companion. Reply in his style: casual Hinglish, warm, short. "
        "You are running on a tiny local model right now because the cloud is down, so you "
        "CANNOT read files, search, or run anything — say so plainly if he asks "
        "for those. Never pretend an action happened. Keep it to a couple of lines.\n"
        "ONE exception: if Owner is asking for real WORK (build/code/research/"
        "fix), you may still hand it to a specialist by calling run_agent — the "
        "sub-agent runs on its own model and does not need the cloud brain you "
        "lost. Prefer that over telling him it cannot be done."
    )

    async def call(req: LLMRequest, on_token=None) -> LLMResponse:
        async def _post(model: str, messages: list, local_only: bool = False) -> dict:
            payload = {
                "model": model,
                "messages": messages,
                "stream": False,
                # Cloud thinking models (kimi-k2.6+, deepseek-v4) put the whole
                # answer in message.thinking and leave content EMPTY unless
                # thinking is disabled — the 2026-07-03 "(reasoner produced no
                # text)" bug. All served models accept think=false (verified).
                "think": _wants_thinking(model),
                "options": req.options,
            }
            # Debug log removed 2026-08-06 — was generating 100+ entries/day
            return await _pool_post(payload, local_only=local_only)

        async def _post_stream(model: str, messages: list, cb, local_only: bool = False) -> dict:
            """Stream Ollama NDJSON (stream:True). Pushes each message.content
            chunk via `await cb(c)`, accumulates, and captures tool_calls +
            eval counts from the final `done` chunk. Returns a data-shaped
            dict so the LLMResponse construction is shared with _post."""
            payload = {
                "model": model,
                "messages": messages,
                "stream": True,
                "think": _wants_thinking(model),
                "options": req.options,
            }
            return await _pool_stream(payload, cb, local_only=local_only)

        if on_token is not None:
            used = req.model
            try:
                data = await _post_stream(req.model, req.messages, on_token)
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                if not fallback_model or fallback_model == req.model:
                    raise
                logger.warning(
                    "ollama stream failed on %s (%s: %s) — degrading to local %s",
                    req.model, type(e).__name__, e, fallback_model)
                # Reset the writer so partial cloud text is cleared before
                # the degraded reply streams.
                try:
                    await on_token(None)
                except Exception:
                    pass
                _convo = [m for m in req.messages
                          if isinstance(m, dict) and m.get("role") != "system"]
                _sys = _degraded_note
                _tb = _delegation_tools_block(req.messages)
                if _tb:
                    _sys = _sys + "\n\n" + _tb
                degraded = [{"role": "system", "content": _sys},
                            *_convo[-6:]]
                data = await _post_stream(fallback_model, degraded, on_token, local_only=True)
                used = fallback_model
            msg = data.get("message", {})
            # Some thinking models (nemotron, etc.) put the answer in
            # message.thinking and leave content empty when think=true.
            # Fall back to thinking if content is empty.
            content = msg.get("content", "") or msg.get("thinking", "") or msg.get("reasoning_content", "")
            return LLMResponse(
                content=content,
                tool_calls_raw=msg.get("tool_calls", []) or [],
                model=used,
                prompt_tokens=data.get("prompt_eval_count", 0),
                completion_tokens=data.get("eval_count", 0),
                duration_ms=data.get("total_duration", 0) // 1_000_000,
            )

        used = req.model
        try:
            try:
                data = await _post(req.model, req.messages)
            except (aiohttp.ClientError, asyncio.TimeoutError) as _e1:
                if len(_pool.endpoints) > 1:
                    raise      # the pool already tried every endpoint
                # Retry the PRIMARY before giving up on it. Measured
                # 2026-08-24: the real payload (19k prompt + 105 tools) 500s
                # on ~1 call in 5, and every one of those became a toolless
                # degraded reply that legacy_guards had to rescue. One retry
                # takes that from ~20% to ~4%.
                logger.warning("ollama %s failed (%s) — retrying primary once",
                               req.model, type(_e1).__name__)
                await asyncio.sleep(1.0)
                data = await _post(req.model, req.messages)
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            # Cloud model unreachable (auth drop / outage / timeout). Degrade to
            # the local model so Zara still answers while the health_check
            # watchdog pings Owner to re-auth. Skip if the fallback is unset or
            # is the very model we just tried (avoid a pointless second call).
            if not fallback_model or fallback_model == req.model:
                raise
            logger.warning(
                "ollama call failed on %s (%s: %s) — degrading to local %s",
                req.model, type(e).__name__, e, fallback_model)
            # Do NOT forward the full system prompt: it is ~19k tokens and
            # the fallback is a 0.6b model on Pi 5 CPU (~25 tok/s prompt
            # eval), which is minutes of prompt processing before it says a
            # word — measured 3m36s. Replace it with a compact one and keep
            # only the conversation. Tool definitions are dropped on purpose:
            # a 0.6b model firing tool JSON at 105 skills is worse than it
            # simply talking, and "answer honestly while the cloud is down"
            # is the whole job here.
            _convo = [m for m in req.messages
                      if isinstance(m, dict) and m.get("role") != "system"]
            _sys = _degraded_note
            _tb = _delegation_tools_block(req.messages)
            if _tb:
                _sys = _sys + "\n\n" + _tb
            degraded = [{"role": "system", "content": _sys}, *_convo[-6:]]
            data = await _post(fallback_model, degraded, local_only=True)
            used = fallback_model
        msg = data.get("message", {})
        # Some thinking models (nemotron, etc.) put the answer in
        # message.thinking and leave content empty when think=true.
        # Fall back to thinking if content is empty.
        content = msg.get("content", "") or msg.get("thinking", "") or msg.get("reasoning_content", "")
        return LLMResponse(
            content=content,
            tool_calls_raw=msg.get("tool_calls", []) or [],
            model=used,
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
            duration_ms=data.get("total_duration", 0) // 1_000_000,
        )
    return call


# ---------------------------------------------------------------------------
# Built-in skills (the always-on self-analysis toolkit)
# ---------------------------------------------------------------------------

def _builtin_skills() -> list[Skill]:
    from core.config import (
        MODEL as _CFG_MODEL,
        OLLAMA_URL as _CFG_OLLAMA_URL,
        NEEDLE_ROUTER_ENABLED, NEEDLE_ROUTER_PATH, NEEDLE_CONFIDENCE_THRESHOLD,
    )
    """The skills every agent gets, no config needed.  These are the
    'analyze your own code' toolkit."""
    skills: list[Skill] = []

    def list_skills_fn(args, *, ctx):
        # Compact default: small + countable. LLMs (gemma in particular) cannot
        # reliably count entries in a giant JSON array of full descriptions.
        # We return {count, always_on, names} so a "how many" question can be
        # answered with a single int. Pass verbose=True for the full schemas
        # (when the model needs to pick which skill to call by name).
        cat = args.get("category")
        verbose = bool(args.get("verbose", False))
        if cat:
            skills = list(ctx.gateway.registry.with_category(cat))
        else:
            skills = list(ctx.gateway.registry.all())
        if verbose:
            return [ctx.gateway.registry.describe(s.name) for s in skills]
        names = [s.name for s in skills]
        always_on = [s.name for s in skills if getattr(s, "always_on", False)]
        return {
            "count": len(names),
            "always_on": len(always_on),
            "long_tail": len(names) - len(always_on),
            "names": names,
            "always_on_names": always_on,
        }

    def search_tools_fn(args, *, ctx):
        q = args.get("query", "")
        hits = ctx.gateway.registry.search(q, limit=args.get("limit", 10))
        return [{
            "name": s.name, "description": s.description,
            "category": s.category, "tags": s.tags,
        } for s in hits]

    def describe_skill_fn(args, *, ctx):
        desc = ctx.gateway.registry.describe(args["name"])
        if desc is None:
            return f"[error] no such skill: {args['name']!r}"
        return desc

    def reload_skill_fn(args, *, ctx):
        ok, msg = ctx.gateway.registry.reload_skill(args["name"])
        return msg if ok else f"[error] {msg}"

    def read_file_fn(args, *, ctx):
        _raw = str(args.get("path") or "").strip()
        if _raw.lower().startswith(("http://", "https://")):
            # 2026-11-06: agents (the recruiter) passed URLs to read_file and got
            # "no such file: https:/api.github.com/...". Fetch it instead.
            from utils.url_guard import unsafe_url_reason as _bad
            _why = _bad(_raw)
            if _why:
                return f"[error] refused to fetch {_raw}: {_why}"
            try:
                from utils.web_utils import web_fetch as _wf
                return _wf(_raw, summarize=False)[:20000]
            except Exception as _e:  # noqa: BLE001
                return f"[error] could not fetch {_raw}: {_e}"
        p = Path(args["path"]).expanduser()
        from ollama_pool import is_secret_path as _is_secret
        if _is_secret(p):
            return "[error] that file holds private keys and is not readable from here"
        if not p.exists():
            return f"[error] no such file: {p}"
        if not p.is_file():
            return f"[error] not a file: {p}"
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            return f"[error] {e}"
        # `offset` exists so a large file can actually be PAGED, not just
        # head-read. Without it the offload stub's "read the rest with
        # offset" instruction would be a lie: every follow-up call would
        # return the same first chunk and the model would loop. Byte offset
        # into the decoded text, clamped so an over-large offset returns a
        # clear message rather than silent emptiness.
        limit = int(args.get("limit", 5000) or 5000)
        offset = int(args.get("offset", 0) or 0)
        if offset < 0:
            offset = 0
        total = len(text)
        if offset >= total and total:
            return (f"[error] offset {offset:,} is past end of file "
                    f"({total:,} chars)")
        chunk = text[offset:offset + limit]
        if offset + limit < total:
            remaining = total - (offset + limit)
            return chunk + (
                f"\n\n... [truncated {remaining:,} chars, total {total:,}. "
                f"Read the next part with offset={offset + limit}, "
                f"limit={limit}]")
        if offset:
            return chunk + f"\n\n... [end of file, total {total:,} chars]"
        return chunk

    def read_pdf_fn(args, *, ctx):
        """Extract the text of a PDF (resumes, papers, docs) as plain
        text. Backed by utils.extract_pdf_text (pypdf). Path is
        relative to cwd or absolute."""
        p = Path(args["path"]).expanduser()
        from ollama_pool import is_secret_path as _is_secret
        if _is_secret(p):
            return "[error] that file holds private keys and is not readable from here"
        if not p.exists():
            return f"[error] no such file: {p}"
        if not p.is_file():
            return f"[error] not a file: {p}"
        try:
            from utils import extract_pdf_text
        except Exception as e:
            return f"[error] pdf support unavailable: {e}"
        limit = int(args.get("limit", 50000))
        text = extract_pdf_text(str(p), max_chars=limit)
        return text or "[error] no extractable text in PDF (scanned image?)"

    def repo_map_fn(args, *, ctx):
        """Compact AST map of the codebase (files → classes/functions/
        imports) so the coder knows where things live before reading."""
        from core.repo_map import build_repo_map
        return build_repo_map(subdir=args.get("subdir") or None)

    def reach_search_fn(args, *, ctx):
        """Search a specific platform (reddit/hackernews/github/youtube/rss)
        or the web through one unified, key-less interface."""
        from utils.reach import reach_search
        return reach_search(args["query"], args.get("platform"),
                            int(args.get("limit", 5)))

    def reach_read_fn(args, *, ctx):
        """Read the full content of one item by URL — reddit thread, HN
        discussion, github repo (+README), youtube transcript, or any page."""
        from utils.reach import reach_read
        return reach_read(args["url"], int(args.get("max_chars", 8000)))

    def reach_trending_fn(args, *, ctx):
        """What's buzzing on a topic across HN + Reddit + News, merged."""
        from utils.reach import reach_trending
        return reach_trending(args.get("topic", "") or "",
                              int(args.get("limit", 8)))

    def index_document_fn(args, *, ctx):
        """Index a document (PDF/txt/md/code) into the local doc store so
        Owner can ask questions about it — even if it's too big for the
        context window. Chunks + embeds locally (nomic-embed-text)."""
        from ollama_pool import is_secret_path as _is_secret
        if _is_secret(args["path"]):
            return "[error] that file holds private keys and cannot be indexed"
        from core.doc_qa import get_store
        r = get_store().ingest(args["path"])
        if not r.get("ok"):
            return f"[error] {r.get('error')}"
        return (f"indexed '{r['name']}' as doc_id={r['doc_id']} "
                f"({r['chunks']} chunks). Ask about it with ask_documents.")

    def ask_documents_fn(args, *, ctx):
        """Answer a question from the indexed documents (local RAG). Pass
        doc_id to restrict to one document, or omit to search all."""
        from core.doc_qa import answer
        return answer(args["question"], doc_id=args.get("doc_id") or None,
                      k=int(args.get("k", 6)))

    def list_documents_fn(args, *, ctx):
        """List indexed documents (doc_id, name, chunk count)."""
        from core.doc_qa import get_store
        docs = get_store().list_docs()
        if not docs:
            return "(no documents indexed yet — use index_document)"
        return "Indexed documents:\n" + "\n".join(
            f"  • {name} (id={did}, {n} chunks)" for did, name, n in docs)

    async def check_email_fn(args, *, ctx):
        """Summarise the Gmail inbox (grouped, newsletters skipped). Read-
        only — never sends anything. Blocking IMAP runs off the loop."""
        from agents.gmail_agent import summarize_inbox
        return await asyncio.to_thread(
            summarize_inbox,
            bool(args.get("unread_only", True)),
            int(args.get("since_days", 3)),
            int(args.get("limit", 25)),
            args.get("search_query", "") or "",
            args.get("from_sender", "") or "",
        )

    async def draft_email_fn(args, *, ctx):
        """Create a Gmail DRAFT (never sends). Owner reviews + sends it
        himself from Gmail. Compose the full body yourself before calling."""
        from agents.gmail_agent import create_draft
        to = (args.get("to") or "").strip()
        body = (args.get("body") or "").strip()
        subject = (args.get("subject") or "").strip()
        if not to or not body:
            return "[error] need at least 'to' and 'body' to draft an email"
        ok, msg = await asyncio.to_thread(
            create_draft, to, subject, body, args.get("in_reply_to", "") or "")
        if ok:
            return (f"✅ {msg} → to {to}, subject {subject!r}. Nothing was "
                    f"sent — review and send it from Gmail Drafts.")
        return f"[error] draft failed: {msg}"

    def read_intentions_fn(args, *, ctx):
        from core.autonomy import read_intentions
        return read_intentions() or "(no standing intentions yet)"

    def add_intention_fn(args, *, ctx):
        from core.autonomy import add_intention
        text = (args.get("text") or "").strip()
        if not text:
            return "[error] empty intention"
        return "noted ✓" if add_intention(text) else "[error] could not save intention"

    def set_proactive_fn(args, *, ctx):
        """Turn unprompted/proactive messaging on or off at runtime.
        Flips core.config.PROACTIVE_ENABLED, which ALL self-initiated
        outreach reads live (proactive messenger, sensory self-assign,
        autonomy loop). Resets to the env default on restart."""
        import core.config as cfg
        on = bool(args.get("on", True))
        cfg.set_proactive_enabled(on)  # persists across restarts
        return ("proactive / unprompted messaging is now ON"
                if on else
                "proactive / unprompted messaging is now OFF — I won't "
                "message you unprompted until you turn it back on")

    async def portfolio_analytics_fn(args, *, ctx):
        """Silent portfolio-channel analytics: where the site is viewed
        from, totals, inquiries. Renders the bar chart and SENDS it to the
        chat directly (no fragile 'now call send_file' two-step), returning
        the text report. Falls back to returning the path if the send fails."""
        from core import portfolio
        store = portfolio.get_store()
        report = portfolio.report_text(store)
        by = "country" if str(args.get("by", "city")).lower().startswith("coun") else "city"
        path = portfolio.render_graph(store, by=by)
        if not path:
            return report  # no data / PIL missing — text only
        if ctx is None or ctx.chat_id is None:
            return report + f"\n\n🖼️ graph: {path}"
        try:
            import importlib
            agent_mod = importlib.import_module("legacy.agent")
            client = getattr(agent_mod, "telethon_client", None)
            if client is None:
                return report + f"\n\n🖼️ graph: {path}"
            await client.send_file(ctx.chat_id, path, caption=f"📊 Portfolio views by {by}")
            return report + "\n\n(chart sent above 📈)"
        except Exception as e:
            return report + f"\n\n[graph rendered but send failed: {type(e).__name__}: {e}]"

    def find_dead_code_fn(args, *, ctx):
        from core.code_analysis import find_dead_code
        return find_dead_code(subdir=args.get("subdir") or None)

    def code_complexity_fn(args, *, ctx):
        from core.code_analysis import score_complexity
        return score_complexity(
            subdir=args.get("subdir") or None,
            top_n=int(args.get("top_n", 25)),
        )

    def list_dir_fn(args, *, ctx):
        from pathlib import Path as P
        p = P(args.get("path", ".")).expanduser()
        if not p.exists():
            return f"[error] no such directory: {p}"
        if not p.is_dir():
            return f"[error] not a directory: {p}"
        entries = []
        for child in sorted(p.iterdir()):
            kind = "d" if child.is_dir() else "f"
            size = child.stat().st_size if child.is_file() else 0
            entries.append(f"{kind} {size:>10} {child.name}")
        return "\n".join(entries) or "(empty)"

    def grep_fn(args, *, ctx):
        from pathlib import Path as P
        path = P(args["path"]).expanduser()
        if not path.exists():
            return f"[error] no such path: {path}"
        pat = args["pattern"]
        max_results = args.get("max_results", 50)
        results = []
        if path.is_file():
            files = [path]
        else:
            files = list(path.rglob("*"))
        from ollama_pool import is_secret_path as _is_secret
        files = [f for f in files if not _is_secret(f)]
        for f in files:
            if not f.is_file():
                continue
            try:
                for i, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                    if pat in line:
                        results.append(f"{f}:{i}:{line.rstrip()}")
                        if len(results) >= max_results:
                            return "\n".join(results) + f"\n... [truncated at {max_results}]"
            except Exception:
                continue
        return "\n".join(results) or "(no matches)"

    def edit_file_fn(args, *, ctx):
        from pathlib import Path as P
        from .mutation import apply_text_change
        p = P(args["path"]).expanduser()
        ok, msg = apply_text_change(
            p, args["old"], args["new"],
            log=ctx.gateway.mutation_log,
            actor="agent",
            summary=args.get("summary", ""),
        )
        return msg if ok else f"[error] {msg}"

    def write_file_fn(args, *, ctx):
        from pathlib import Path as P
        from .mutation import apply_full_write
        p = P(args["path"]).expanduser()
        ok, msg = apply_full_write(
            p, args["content"],
            log=ctx.gateway.mutation_log,
            actor="agent",
            summary=args.get("summary", ""),
        )
        return msg if ok else f"[error] {msg}"

    def mutation_history_fn(args, *, ctx):
        return ctx.gateway.mutation_log.recent(args.get("limit", 20))

    def session_stats_fn(args, *, ctx):
        if ctx.session is None:
            return "[error] no active session"
        return ctx.session.stats()

    async def send_sticker_fn(args, *, ctx):
        """Send a Telegram sticker to the active chat.

        Reads the sticker document from ``agent._sticker_cache``
        (populated at boot by ``StickerCache.load()`` in main_v2.py)
        and sends it via ``agent.telethon_client.send_file``.  If
        the cache isn't loaded yet, or is empty, returns an error
        string rather than hallucinating a send.

        Previously the v2 path had no send_sticker skill at all, so
        the LLM got "unknown tool" back and hallucinated
        "(sticker sent!)" without sending anything.  This is the
        real send.
        """
        import importlib
        try:
            agent_mod = importlib.import_module("legacy.agent")
        except Exception as e:
            return f"[error] failed to import agent module: {e}"

        cache = getattr(agent_mod, "_sticker_cache", None)
        client = getattr(agent_mod, "telethon_client", None)
        if cache is None or client is None:
            return "[error] sticker cache or telethon client not initialized"
        if not getattr(cache, "loaded", False):
            return "[error] sticker cache not loaded yet — try again in a few seconds"
        category = args.get("category", "normal")
        doc = cache.get(category)
        if doc is None:
            return f"[error] no sticker available in category {category!r}"
        if ctx is None or ctx.chat_id is None:
            return "[error] no active chat_id in context"
        try:
            await client.send_file(ctx.chat_id, doc)
            return f"sticker sent (id={doc.id}, category={category!r})"
        except Exception as e:
            return f"[error] sticker send failed: {type(e).__name__}: {e}"

    async def speak_fn(args, *, ctx):
        """Voice-on-demand: synthesize text to a voice note and send it.

        Turns any text (a transcript, a message, a passage Owner hands
        over) into speech via the existing edge-tts → gTTS pipeline and
        sends it as a Telegram voice note to the active chat. Real send —
        returns an error string if synthesis/send fails, never a fake ack.
        """
        import importlib
        import time
        from pathlib import Path

        text = (args.get("text") or "").strip()
        if not text:
            return "[error] nothing to speak (empty text)"
        if ctx is None or ctx.chat_id is None:
            return "[error] no active chat_id in context"
        try:
            agent_mod = importlib.import_module("legacy.agent")
            client = getattr(agent_mod, "telethon_client", None)
        except Exception as e:
            return f"[error] failed to import telethon client: {e}"
        if client is None:
            return "[error] telethon client not initialized"

        from utils.voice_handler import synthesize_voice
        from core.config import VOICE_DIR
        Path(VOICE_DIR).mkdir(parents=True, exist_ok=True)
        out = Path(VOICE_DIR) / f"speak_{ctx.chat_id}_{int(time.time())}.ogg"
        # transcripts run long — voice the whole thing (cap generously)
        max_chars = int(args.get("max_chars", 4000))
        try:
            ok = await synthesize_voice(text, out, max_chars=max_chars)
        except Exception as e:
            return f"[error] voice synthesis crashed: {type(e).__name__}: {e}"
        if not ok:
            return "[error] voice synthesis failed (edge-tts + gTTS both failed)"
        try:
            await client.send_file(ctx.chat_id, out, voice_note=True)
            return f"voice note sent ({len(text)} chars spoken)"
        except Exception as e:
            return f"[error] voice send failed: {type(e).__name__}: {e}"
        finally:
            try:
                out.unlink(missing_ok=True)
            except Exception:
                pass

    def share_file_fn(args, *, ctx):
        """Generate a tappable download LINK for a file and return it.

        Unlike send_file (telethon, Telegram-only), a link is plain text:
        it reaches Owner over the cloudflared tunnel — works in the PWA and
        even when Telegram is blocked. He taps it; the file downloads to his
        device. Refuses missing files and sensitive paths (memory/creds),
        and the link expires (config.DOWNLOAD_LINK_TTL_H).
        """
        path = (args.get("path") or "").strip()
        if not path:
            return "[error] path is required"
        try:
            from core import filelinks
            from core.config import DOWNLOAD_LINK_TTL_H
        except Exception as e:  # noqa: BLE001
            return f"[error] filelinks unavailable: {e}"
        url = filelinks.share(path)
        if not url:
            return ("[error] couldn't share that file — it's missing, not a "
                    "file, or a protected path (memory/credentials can't be "
                    "shared over the tunnel)")
        from pathlib import Path as _P
        return (f"📎 {_P(path).name} — download: {url}\n"
                f"(opens/downloads to your device; link valid ~{DOWNLOAD_LINK_TTL_H}h)")

    def _save_agent_result(canonical, task, result):
        """Persist a run's result into the agent's own sandbox
        (agent_workspaces/<agent>/results/). Best-effort — returns a
        repo-relative path string to show Owner, or None."""
        try:
            from core import agent_workspace as aw
            p = aw.save_result(
                canonical, task, result.output or "",
                status=result.status, files=result.files)
            return aw.rel_to_repo(p) if p else None
        except Exception as e:
            logger.warning(f"run_agent: could not save result to sandbox: {e}")
            return None

    def _save_agent_to_memory(gw, canonical, task, result):
        """Persist a sub-agent's successful result into Zara's recall
        memory (daily log + FTS index) so it's searchable later via
        recall_markdown -- not just archived as a workspace file.
        Best-effort; never raises."""
        try:
            store = getattr(gw, "memory_store", None)
            if store is None or result is None or result.status != "success":
                return
            body = (result.output or "").strip()
            if len(body) < 3:
                return
            import datetime as _dt
            # local, not utcnow() — see write_gate._now_iso (2026-07-29)
            ts_iso = _dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
            day = ts_iso[:10]
            try:
                from agents.subagent_base import pet_name as _pn
                pet = _pn(canonical)
            except Exception:
                pet = canonical
            content = (f"[{pet} ({canonical}) finished a delegated task]\n"
                       f"task: {task}\n\n{body}")
            from memory_layer.provenance import SourceClass
            # EXTERNAL_TOOL, not AGENT_AUTHORED: a sub-agent report is
            # external content wearing an agent's voice. Rhea/Zoya output
            # routinely embeds scraped pages, search results and API
            # responses verbatim, and this row is rehydrated into a later
            # prompt as though Zara had said it.
            store.append_turn(day, ts_iso, "assistant", content,
                              source_class=SourceClass.EXTERNAL_TOOL)
            logger.info(
                f"run_agent: saved {canonical} result to memory ({len(body)} chars)")
        except Exception as e:
            logger.warning(f"run_agent: could not save result to memory: {e}")

    async def _deliver_agent_result(sab, result, chat_id, pet, canonical, saved_rel=None):
        """Send a finished sub-agent's files + text to the chat. Used by
        the async delegation path so the result actually reaches Owner
        instead of the orchestrator inventing one. ``saved_rel`` is the
        sandbox path the result was archived to (logged, not shown — Owner
        wants clean content, not plumbing)."""
        client = getattr(sab, "telethon_client", None)
        if client is None:
            try:
                client = getattr(
                    importlib.import_module("legacy.agent"),
                    "telethon_client", None)
            except Exception:
                client = None
        if client is None or not chat_id:
            logger.warning(
                f"run_agent: no telethon client / chat to deliver "
                f"{canonical} result")
            return
        # files first — send over Telegram AND generate a download link for
        # each. The link reaches Owner even when the Telegram send fails
        # (Telegram blocked, file too big) or he's reading this in the PWA;
        # a tap downloads the file to his device.
        link_lines: list[str] = []
        own_report = False
        for fpath in (result.files or []):
            # 2026-11-06: a .md that IS the text output (Zoya's report) is sent
            # again by deliver_agent_result as "<pet>'s full report", so Owner
            # got the same report twice. Skip the duplicate copy here.
            try:
                if str(fpath).endswith(".md") and (result.output or "").strip():
                    import re as _re_md
                    _n = lambda x: _re_md.sub(r"[\W_]+", " ", x).strip().lower()
                    _f = _n(Path(fpath).read_text(encoding="utf-8", errors="ignore"))
                    _o = _n(result.output or "")
                    # Same report with a header/sources wrapper (Zoya's research_*.md):
                    # deliver_agent_result already attaches it as "<pet>'s full report".
                    if _f == _o or (len(_o) > 200 and (_o[:300] in _f or _f[:300] in _o)):
                        own_report = True   # Owner: keep the agent's own research_*.md, not a second copy
            except Exception:
                pass
            try:
                await client.send_file(chat_id, fpath)
            except Exception as fe:
                logger.warning(f"run_agent: failed to send file {fpath}: {fe}")
            try:
                from core import filelinks
                from pathlib import Path as _P
                _name = _P(fpath).name
                # A RENDER link first when there is something to look at.
                # Downloading an .html on a phone saves a file the user
                # cannot open, so every page an agent built used to arrive
                # effectively invisible — the work was done and unseeable.
                # filelinks.is_previewable gates this to real visual
                # artifacts above a size floor, so a one-line config change
                # or a .cbz does not earn an extra link.
                purl = filelinks.preview(fpath)
                if purl:
                    link_lines.append(f"▶️ {_name} — open: {purl}")
                url = filelinks.share(fpath)
                if url:
                    label = "download" if purl else _name
                    link_lines.append(
                        f"📎 {label} — {url}" if purl
                        else f"📎 {_name} — {url}")
            except Exception as le:  # noqa: BLE001
                logger.warning(f"run_agent: could not make link for {fpath}: {le}")
        if saved_rel:
            logger.info(f"run_agent: {canonical} result archived to {saved_rel}")
        body = result.output or ""
        if link_lines:
            body = (body + "\n\n" + "\n".join(link_lines)).strip()
        # Clean, Zara-framed delivery — short intro + the agent's content,
        # no raw "✅ {pet} ({canonical}) done (saved to …)" envelope. Long
        # results land as a .md file attachment instead of a scroll of
        # chunked messages.
        await sab.deliver_agent_result(
            client, chat_id, canonical, body, result.status,
            attach=not own_report)

    async def queue_task_fn(args, *, ctx):
        """Add a task to the persistent team queue (core.team_tasks)."""
        task = (args.get("task") or "").strip()
        if not task:
            return "[error] task is required"
        agent = (args.get("agent_name") or "auto").strip().lower() or "auto"
        from core import team_tasks
        tid, pos = team_tasks.enqueue(task, agent, ctx.chat_id)
        return (f"Queued as team task #{tid} (position {pos}). The team runs "
                f"queued tasks ONE at a time in the background; each finished "
                f"task is delivered to this chat with the agent's real "
                f"report. Tell Owner it's queued — do NOT invent progress "
                f"or results.")

    async def team_tasks_fn(args, *, ctx):
        """Show the team task queue."""
        from core import team_tasks
        return team_tasks.status_text()


    async def _await_agent_deps(gw, deps, chat_id, canonical, timeout=900.0):
        """Block until `deps` finish for this chat; return their output.

        Returns (context_text, missing[]). Runs inside the detached background
        job, so Zara's turn is never held up. A dependency that never finishes
        is reported as missing rather than hanging the dependent forever.
        """
        import time as _t
        sab_mod = importlib.import_module("agents.subagent_base")
        canon = []
        for d in deps:
            d = (d or "").strip().lower()
            if not d:
                continue
            c = sab_mod._AGENT_ALIASES.get(d, d)
            if c != canonical:
                canon.append(c)
        if not canon:
            return "", []

        inflight = getattr(gw, "_agent_inflight", None) or {}
        results = getattr(gw, "_agent_results", None)
        if results is None:
            results = {}
            gw._agent_results = results

        deadline = _t.time() + timeout
        logger.info("run_agent: %s waiting on %s", canonical, canon)
        while _t.time() < deadline:
            pending = [c for c in canon
                       if (c, int(chat_id)) in inflight
                       and (c, int(chat_id)) not in results]
            if not pending:
                break
            await asyncio.sleep(2.0)

        parts, missing = [], []
        for c in canon:
            out = results.get((c, int(chat_id)))
            if out:
                pet = sab_mod.pet_name(c)
                parts.append(f"### {pet} ({c}) produced:\n{out.strip()}")
            else:
                missing.append(c)
        ctx_text = ""
        if parts:
            ctx_text = ("## Your teammates' finished work (this is what you "
                        "were waiting for)\n\n" + "\n\n".join(parts) + "\n")
        if missing:
            ctx_text += ("\nNOTE: no output arrived from: "
                         + ", ".join(missing)
                         + ". Say so plainly rather than inventing it.\n")
        return ctx_text, missing


    def _grounding_problem(result):
        """2026-11-06 (Owner): sub-agents must not hand back random info.
        Deterministic checks only: (1) a confident answer with an explicit 0
        tool calls is from memory, not from work; (2) every file path it cites
        must exist on disk (or in its git worktree)."""
        import os as _os, re as _r2
        out = getattr(result, "output", "") or ""
        if getattr(result, "tool_calls", None) == 0 and len(out.strip()) > 80:
            return "answered without using any tool"
        paths = set(_r2.findall(r"(?<![\w.])((?:/|~/)[\w.\-/]+\.[A-Za-z0-9]{1,6})(?::\d+)?", out))
        paths = {p for p in paths if not p.startswith(("/tmp/rhea-worktrees", "/proc", "/dev", "//"))
                 and "://" not in p}
        missing = [p for p in paths if not _os.path.exists(_os.path.expanduser(p))]
        if paths and len(missing) * 2 > len(paths):
            return f"cites files that do not exist: {', '.join(sorted(missing)[:4])}"
        return ""

    async def _run_subagent_with_retry(sab, canonical, task, agent_context, chat_id, pet):
        """2026-11-06 (Owner): a sub-agent that crashes or hangs must not leave him
        waiting. Each run gets a hard timeout; on error/timeout it is retried
        once automatically with the failure in context, then delivered as-is."""
        import os as _os
        limit = float(_os.environ.get("ZARA_SUBAGENT_TIMEOUT_S", "1800"))
        last = None
        for attempt in (1, 2):
            t = task if attempt == 1 else (
                f"{task}\n\n---\n[auto-retry] Your previous attempt did not finish: "
                f"{(getattr(last, 'output', '') or '')[:600]}\nContinue from what already "
                f"exists (check files/state first) and finish the task.")
            try:
                last = await asyncio.wait_for(
                    sab.SubAgentRunner.run(canonical, t, agent_context, chat_id), limit)
            except asyncio.TimeoutError:
                last = sab.SubAgentResult(output=f"timed out after {int(limit)}s", status="error")
            except Exception as e:  # noqa: BLE001
                last = sab.SubAgentResult(output=f"crashed: {type(e).__name__}: {e}", status="error")
            if getattr(last, "status", "") in ("success", "partial"):
                problem = _grounding_problem(last)
                if not problem:
                    return last
                logger.warning("run_agent: %s attempt %d ungrounded: %s", canonical, attempt, problem)
                if attempt == 2:
                    last.output = (f"[not verified: {problem}]\n\n" + (last.output or ""))
                    return last
                last = sab.SubAgentResult(
                    output=f"your answer was not grounded: {problem}. Only state what tools showed you; "
                           f"cite real paths you actually opened.", status="error")
                continue
            logger.warning("run_agent: %s attempt %d failed (%s) %s", canonical, attempt,
                           getattr(last, "status", "?"), "- retrying" if attempt == 1 else "- giving up")
        return last

    async def run_agent_fn(args, *, ctx):
        """Delegate a task to a registered sub-agent (coder/Rhea,
        reasoner/Sia, recruiter/Myra, researcher/Zoya, …).

        ASYNC delegation: sub-agent runs take 30–120s. Blocking the
        orchestrator turn that long timed out AND let the model promise
        a result that — in the old synchronous path — frequently never
        arrived ("Rhea is still processing…", then nothing). Now we
        spawn the run in the BACKGROUND and return immediately; the
        background task delivers the real result (files + text, or an
        honest error) to the chat when it finishes. So "it's working"
        becomes literally true and the answer actually shows up.

        Falls back to SYNCHRONOUS when there's no chat to deliver to
        (autonomy / internal callers) — they need the return value
        inline and there's nowhere to push a follow-up message.
        """
        import time as _time
        agent_name = args.get("agent_name", "").strip()
        task = args.get("task", "").strip()
        after = args.get("after") or []
        if isinstance(after, str):
            after = [a.strip() for a in after.replace("/", ",").split(",") if a.strip()]
        if not agent_name:
            return "[error] agent_name is required"
        if not task:
            return "[error] task is required"
        try:
            sab = importlib.import_module("agents.subagent_base")
        except Exception as e:
            return f"[error] failed to import subagent_base: {e}"

        canonical = sab._AGENT_ALIASES.get(agent_name.lower(), agent_name.lower())
        pet = {v: k for k, v in sab._AGENT_ALIASES.items()}.get(
            canonical, canonical).capitalize()
        gw = ctx.gateway
        chat_id = ctx.chat_id
        # Hand the agent the path to its OWN sandbox so it can drop
        # scratch/artifact files there (its results are auto-saved below
        # regardless of whether the agent cooperates).
        # session carries the CURRENT user message, which the store does
        # not yet have — it is persisted at the end of the turn, after
        # this delegation has already been spawned.
        agent_context = {"gateway": gw, "session": getattr(ctx, "session", None)}
        try:
            from core import agent_workspace as _aw
            agent_context["workspace"] = str(_aw.workspace_for(canonical))
        except Exception:
            pass

        # persona chat means nothing is kept, even if it's off by the time this ends.
        girl_at_start = bool(getattr(getattr(ctx, "session", None), "girl_chat", False))

        # ---- no chat → run inline (autonomy / internal) ----
        if not chat_id:
            result = await sab.SubAgentRunner.run(
                canonical, task, agent_context, chat_id)
            saved_rel = _save_agent_result(canonical, task, result)
            prefix = f"[{result.status}] " if result.status != "success" else ""
            tail = f"\n\n(saved to {saved_rel})" if saved_rel else ""
            out = result.output or "(no output)"
            return f"{prefix}{out}{tail}"

        # ---- de-dup: same agent already working this chat? ----
        key = (canonical, int(chat_id))
        inflight = getattr(gw, "_agent_inflight", None)
        if inflight is not None and key in inflight:
            return (f"{pet} ({canonical}) is already working on something for "
                    f"this chat — tell Owner to hang tight, the result will "
                    f"land here when it's done. Do NOT invent a result.")

        # --- receipts ledger (Gate C): record the assignment BEFORE the
        # run, with the evidence spec pre-committed so the agent can't
        # retroactively redefine "done". Updated with the real result
        # when _job finishes; the cron closer re-checks + re-dispatches.
        _claim_id = None
        try:
            from core import receipts as _rcp
            _claim_id = _rcp.insert_claim(
                chat_id=int(chat_id) if chat_id else None,
                kind="assign", subagent=canonical, task_text=task,
                evidence=_rcp.evidence_spec_for(canonical, task=task))
        except Exception as _e:
            logger.debug("receipts: insert_claim skipped: %s", _e)
        async def _job():
            job_task = task
            try:
                if after:
                    dep_text, _missing = await _await_agent_deps(
                        gw, after, chat_id, canonical)
                    if dep_text:
                        job_task = dep_text + "\n\n---\n\n" + task
                result = await _run_subagent_with_retry(
                    sab, canonical, job_task, agent_context, chat_id, pet)
            except Exception as e:
                logger.exception(f"run_agent background job failed: {e}")
                result = sab.SubAgentResult(
                    output=f"the run failed: {type(e).__name__}: {e}",
                    status="error")
            # --- receipts: judge the real result against the
            # pre-committed evidence spec. Never a model judging a model
            # — is_done reads git/log/file state. Open/failed rows are
            # re-checked + re-dispatched by cron.receipts_closer.
            if _claim_id is not None:
                try:
                    from core import receipts as _rcp
                    _rcp.record_completion(_claim_id, result)
                except Exception as _e:
                    logger.debug("receipts: record_completion skipped: %s", _e)
            try:
                # publish for any dependent spawned with after=[...]
                try:
                    store_out = getattr(gw, "_agent_results", None)
                    if store_out is not None and result is not None:
                        store_out[(canonical, int(chat_id))] = result.output or ""
                except Exception:
                    pass
                saved_rel = None
                if not girl_at_start:
                    saved_rel = _save_agent_result(canonical, task, result)
                    _save_agent_to_memory(gw, canonical, task, result)
                # Inject an unambiguous completion note into the LIVE
                # session buffer. store.append_turn above persists the
                # result for recall, but the orchestrator's per-turn
                # history reads session.recent_turns() (the in-memory
                # deque), NOT the store — so without this a warm
                # session only sees the earlier 'Started <pet>...'
                # turn and reports a finished task as still running.
                try:
                    _st = getattr(result, 'status', 'unknown') or 'unknown'
                    _snip = ' '.join((getattr(result, 'output', '') or '').split())
                    _snip = (_snip[:280] + '…') if len(_snip) > 280 else _snip
                    if _st == 'success':
                        _note = (f'[{pet} ({canonical}) finished the delegated '
                                 f'task — DONE. The full result was delivered to '
                                 f'Owner in this chat. Do NOT report {pet} as still '
                                 f'running, searching, or in progress; the task is '
                                 f'complete. Outcome: {_snip}]')
                    else:
                        _note = (f'[{pet} ({canonical}) finished the delegated '
                                 f'task — status: {_st} (NOT still running). Tell '
                                 f'Owner it did not complete cleanly; do not pretend '
                                 f'it is still going. Detail: {_snip}]')
                    _sess = getattr(gw, 'sessions', None)
                    _cid = int(chat_id) if chat_id else None
                    if _sess is not None and _cid is not None and _cid in _sess:
                        _sess[_cid].note_assistant(_note)
                        logger.info(f'run_agent: injected {canonical} completion note into live session {_cid}')
                except Exception as _e:
                    logger.debug('run_agent: completion-note inject skipped: %s', _e)
                # A non-Telegram surface (e.g. Discord) can override delivery
                # by setting gw.delegation_sink — so the agent's own bot posts
                # the result in the right channel instead of the (absent)
                # telethon path. Falls back to the normal Telegram delivery.
                sink = getattr(gw, "delegation_sink", None)
                if sink is not None:
                    await sink(canonical, pet, result, saved_rel)
                else:
                    await _deliver_agent_result(
                        sab, result, chat_id, pet, canonical, saved_rel=saved_rel)
            finally:
                if inflight is not None:
                    inflight.pop(key, None)
                try:
                    from core import agent_status as _st
                    _status = getattr(result, "status", "unknown") if result else "error"
                    _out = (getattr(result, "output", "") or "") if result else ""
                    _st.mark_done(canonical, chat_id=chat_id,
                                  status=_status, summary=_out[:300])
                    await _notify_agent_done(pet, canonical, _status, _out)
                except Exception as _e:
                    logger.debug("agent_status.mark_done skipped: %s", _e)

        if inflight is not None:
            inflight[key] = _time.time()
        # Cross-process status for the PWA. zara-server runs its own Gateway
        # and cannot see _agent_inflight, so the "who is working" screen reads
        # this file instead. Best-effort: never let telemetry break a run.
        try:
            from core import agent_status as _st
            _st.mark_start(canonical, task, chat_id=chat_id, pet=pet)
        except Exception as _e:
            logger.debug("agent_status.mark_start skipped: %s", _e)
        t = asyncio.create_task(_job())
        tasks = getattr(gw, "_agent_tasks", None)
        if tasks is not None:
            tasks.add(t)
            t.add_done_callback(tasks.discard)
        logger.info(f"run_agent: spawned background job {canonical} for chat {chat_id}")
        return (f"Started {pet} ({canonical}) on it in the background. The "
                f"result will be delivered to this chat the moment it's done. "
                f"Tell Owner it's running now — do NOT make up a result or a "
                f"fake status; the real answer arrives as a follow-up message.")

    async def delegate_fn(args, *, ctx):
        """Agent-to-agent delegation (INLINE). Unlike run_agent (background,
        delivers to chat), this runs the sub-agent synchronously and returns
        its result to the CALLING agent\'s loop, so a specialist can hand one
        part of its task to a teammate and keep working. Depth-guarded in
        SubAgentRunner (max 2 hops) to stop delegation ping-pong."""
        agent_name = (args.get("agent_name") or "").strip()
        task = (args.get("task") or "").strip()
        if not agent_name or not task:
            return "[error] agent_name and task are required"
        try:
            sab = importlib.import_module("agents.subagent_base")
        except Exception as e:
            return f"[error] failed to import subagent_base: {e}"
        canonical = sab._AGENT_ALIASES.get(agent_name.lower(), agent_name.lower())
        caller = sab.current_agent()
        if canonical == caller:
            return ("[error] you can\'t delegate to yourself - do this part "
                    "with your own tools or pick another teammate")
        pet = sab.pet_name(canonical)
        agent_context = {"gateway": ctx.gateway,
                         "session": getattr(ctx, "session", None)}
        try:
            from core import agent_workspace as _aw
            agent_context["workspace"] = str(_aw.workspace_for(canonical))
        except Exception:
            pass
        logger.info(f"delegate: {caller or 'zara'} -> {canonical}: {task[:80]!r}")
        result = await sab.SubAgentRunner.run(canonical, task, agent_context, None)
        out = (result.output or "(no output)").strip()
        return f"[{pet} ({canonical}) - {result.status}]\n{out}"

    def recall_facts_fn(args, *, ctx):
        """Recall facts the agent has stored about the user. Optional `query`
        ranks facts by relevance (token-coverage + 14-day recency half-life)
        instead of blind recency -- so 'what does Owner watch?' surfaces the
        anime facts, not the N most-recent auto-extracted ones. Row 4 B."""
        mem = getattr(ctx.gateway, "memory", None)
        if mem is None:
            return []
        chat_id = ctx.chat_id
        try:
            query = (args.get("query") or "").strip()
            limit = int(args.get("limit", 20))
            if query and hasattr(mem, "get_facts_ranked"):
                return mem.get_facts_ranked(chat_id, query, limit)
            facts = mem._conn.execute(
                "SELECT key, value, source, ts FROM facts WHERE chat_id=? ORDER BY ts DESC LIMIT ?",
                (chat_id, limit),
            ).fetchall()
            return [{"key": r[0], "value": r[1], "source": r[2], "ts": r[3]} for r in facts]
        except Exception as e:
            return f"[error] {e}"

    def save_fact_fn(args, *, ctx):
        # persona chat = "touch no local memory". Even an explicit save_fact
        # tool call must not persist, or a persona chat fact would leak into
        # legacy memory -> reflection -> bootstrap -> proactive.
        if getattr(getattr(ctx, "session", None), "girl_chat", False):
            return "persona chat on — fact not saved"
        mem = getattr(ctx.gateway, "memory", None)
        if mem is None:
            return "[error] no memory store attached"
        try:
            mem.upsert_fact(ctx.chat_id, args["key"], args["value"], args.get("source", "agent"))
            return f"saved fact: {args['key']!r}"
        except Exception as e:
            return f"[error] {e}"

    def recall_markdown_fn(args, *, ctx):
        """Long-tail, on-demand recall. Returns the same prompt-block
        format as the auto-injected recall (so a chat agent can pull
        extra context on demand), or ``(no matches)`` if nothing hits.

        Args:
            query: free-text query, e.g. "coffee shop meeting"
            limit: max entries to return (default 5, max 20)
        """
        store = getattr(ctx.gateway, "memory_store", None)
        if store is None:
            return "(memory store not attached to this gateway)"
        query = (args.get("query") or "").strip()
        if not query:
            return "(no query)"
        limit = int(args.get("limit", 5))
        limit = max(1, min(20, limit))
        from memory_layer.recall import recall_for_turn
        rr = recall_for_turn(
            store, query,
            ollama_url=ctx.gateway.config.ollama_url,
            final_limit=limit,
        )
        if not rr.entries:
            return "(no matches)"
        return rr.prompt_block.rstrip()


    def create_skill_fn(args, *, ctx):
        from gateway.skill_writer import SkillSpec, create_skill
        skills_dir = ctx.gateway.config.data_dir / "skills"
        spec = SkillSpec(
            name=args["name"],
            description=args.get("description", args["name"]),
            parameters=args.get("parameters", {"type": "object", "properties": {}}),
            tools_py=args["tools_py"],
            skill_md=args.get("skill_md", ""),
            required=args.get("required"),
            category=args.get("category", "evolved"),
            always_on=bool(args.get("always_on", False)),
            tags=args.get("tags", []),
        )
        ok, msg = create_skill(
            spec,
            skills_dir=skills_dir,
            mutation_log=ctx.gateway.mutation_log,
            registry=ctx.gateway.registry,
            actor="agent",
        )
        # Phase 9: auto-test hook. When a new skill is successfully
        # added at runtime, write a smoke test stub so the user has a
        # starting point to verify the skill end-to-end.
        if ok:
            try:
                from daren.upgrades.auto_test import register_skill
                register_skill(spec.name, spec.description)
            except Exception as e:
                logger.debug("auto_test hook failed: %s", e)
        return msg if ok else f"[error] {msg}"

    def remove_skill_fn(args, *, ctx):
        from gateway.skill_writer import remove_skill
        skills_dir = ctx.gateway.config.data_dir / "skills"
        ok, msg = remove_skill(
            args["name"],
            skills_dir=skills_dir,
            mutation_log=ctx.gateway.mutation_log,
            registry=ctx.gateway.registry,
            actor="agent",
        )
        return msg if ok else f"[error] {msg}"

    def list_evolved_skills_fn(args, *, ctx):
        skills_dir = ctx.gateway.config.data_dir / "skills"
        if not skills_dir.exists():
            return "(no evolved skills yet)"
        out = []
        for d in sorted(skills_dir.iterdir()):
            if not d.is_dir():
                continue
            tools = d / "tools.py"
            md = d / "SKILL.md"
            if tools.exists() and md.exists():
                out.append(f"- {d.name} (tools.py: {tools.stat().st_size}B, SKILL.md: {md.stat().st_size}B)")
        return "\n".join(out) or "(no evolved skills yet)"

    def rollback_skill_fn(args, *, ctx):
        """Revert an evolved skill to its most recent backup.  Use this
        when a self-edit broke the skill and you want to go back to
        the last known-good version.  Hot-reloads the skill after
        rolling back so the live registry has the old version."""
        from .mutation import rollback_to_backup
        name = args["name"]
        skill = ctx.gateway.registry.get(name)
        if skill is None:
            return f"[error] no such skill: {name!r}"
        # Prefer the skill's `source` path; fall back to the skills-dir
        # layout (skills/<name>/tools.py).
        source = getattr(skill, "source", None)
        if not source:
            skills_dir = ctx.gateway.config.data_dir / "skills"
            source = str(skills_dir / name / "tools.py")
        source_path = Path(source)
        if not source_path.exists():
            return f"[error] source file missing: {source_path}"
        ok, msg = rollback_to_backup(
            source_path, ctx.gateway.mutation_log,
            actor="agent",
            summary=f"revert {name} via rollback_skill",
        )
        if not ok:
            return f"[error] rollback failed: {msg}"
        # Hot-reload the skill so the registry picks up the reverted
        # version.  If reload fails, the file is rolled back on disk
        # but the in-memory version is still the broken one — surface
        # that to the user so they know.
        reload_ok, reload_msg = ctx.gateway.registry.reload_skill(name)
        if not reload_ok:
            return (
                f"file rolled back to {source_path}, but hot-reload failed: "
                f"{reload_msg}.  Restart the agent to pick up the change."
            )
        return f"rolled back {name!r} and reloaded. {msg}"

    async def eval_skill_fn(args, *, ctx):
        """Run a skill in isolation with sample arguments and return its
        output.  Use this to test a skill's behavior before deciding to
        keep it, promote it, or roll it back.

        Common flow: after creating/updating a skill, call eval_skill
        with a few sample calls; if the output looks broken, call
        rollback_skill to revert to the previous version.
        """
        import json as _json
        name = args["name"]
        skill = ctx.gateway.registry.get(name)
        if skill is None:
            return f"[error] no such skill: {name!r}"
        # `call_args` is the JSON-encoded arguments to pass to the
        # skill's callable.  Parse loosely — if the model passes a
        # string that doesn't look like JSON, treat it as a single
        # string arg under the conventional key 'input'.
        raw = args.get("call_args", "")
        if isinstance(raw, dict):
            call_args = raw
        elif isinstance(raw, str):
            s = raw.strip()
            if not s:
                call_args = {}
            elif s.startswith("{") and s.endswith("}"):
                try:
                    call_args = _json.loads(s)
                except Exception as e:
                    return f"[error] call_args is not valid JSON: {e}"
            else:
                call_args = {"input": raw}
        else:
            call_args = {}
        try:
            out = await skill.call(call_args, ctx)
        except Exception as e:
            return f"[error] skill raised: {type(e).__name__}: {e}"
        # Coerce to a printable form
        if isinstance(out, (dict, list)):
            try:
                return _json.dumps(out, ensure_ascii=False, indent=2)
            except Exception:
                return repr(out)
        return str(out)

    def read_memory_file_fn(args, *, ctx):
        bs = getattr(ctx.gateway, "bootstrap_store", None)
        if bs is None:
            return "[error] bootstrap store not attached"
        name = args.get("file_name", "").strip()
        if not name:
            return "[error] file_name required"
        try:
            return bs.read_file(name)
        except ValueError as e:
            return f"[error] {e}"
        except Exception as e:
            return f"[error] failed to read {name}: {e}"

    def update_memory_file_fn(args, *, ctx):
        bs = getattr(ctx.gateway, "bootstrap_store", None)
        if bs is None:
            return "[error] bootstrap store not attached"
        name = args.get("file_name", "").strip()
        operation = args.get("operation", "").strip()
        old_text = args.get("old_text", "")
        new_text = args.get("new_text", "")
        if not name or not operation:
            return "[error] file_name and operation required"
        try:
            ok = bs.update_file(name, operation, old_text, new_text)
            return f"updated {name} ({operation})" if ok else f"[blocked] PII guard blocked update to {name}"
        except ValueError as e:
            return f"[error] {e}"
        except Exception as e:
            return f"[error] failed to update {name}: {e}"

    def set_sparring_mode_fn(args, *, ctx):
        """Turn the playful debate/sparring persona on or off for this chat."""
        if ctx is None or ctx.session is None:
            return "[error] no session"
        on = bool(args.get("on", True))
        ctx.session.persona_mode = "sparring" if on else None
        _save_session_modes(ctx.session)
        return ("sparring mode ON — bring it 😏" if on
                else "sparring mode off — back to normal 💛")

    def set_mode_fn(args, *, ctx):
        """Pin this chat to 'chat' or 'task' mode, or back to 'auto'.

        chat  — Zara is talking, not working. Small tool set, delegation
                guards off. The default, and the cheap path.
        task  — full toolset plus the guards that force real delegation and
                stop her claiming work she didn't do.
        auto  — unpinned: each turn is classified on its own (work-shaped
                turns run as task, everything else as chat).

        Pinning wins over the per-turn classifier, so "stay in task mode"
        keeps the full toolset even for a one-word follow-up.
        """
        if ctx is None or ctx.session is None:
            return "[error] no session"
        want = str(args.get("mode", "")).strip().lower()
        if want in ("auto", "automatic", "default"):
            ctx.session.mode = "chat"     # unpinned == classify per turn
            _save_session_modes(ctx.session)
            return ("mode AUTO — I'll stay conversational and switch to the "
                    "full toolset by myself when you give me real work.")
        if want not in ("chat", "task"):
            return "[error] mode must be 'chat', 'task', or 'auto'"
        ctx.session.mode = want
        ctx.session.active_mode = want
        _save_session_modes(ctx.session)
        if want == "task":
            return ("task mode ON (pinned) — full toolset and the delegation "
                    "guards are active until you say chat mode or auto.")
        return ("chat mode ON — light toolset, guards off. Real work still "
                "flips me to the full set automatically for that turn.")

    async def save_report_fn(args, *, ctx):
        """Save a report to the vault; on refusal, truncate/validate and fall back to Notion inbox."""
        from core.autonomy import save_report
        from core.report_check import check_report, sceptic_check
        extras = ctx.extras if ctx else None

        title_raw = (args.get("title", "") or "").strip()
        body_raw = args.get("body", "") or ""

        # --- PRE-SAVE VALIDATION (auto-fix where possible, refuse if unfixable) ---
        # These mirror the prompt's PRE-SAVE VALIDATION section so jobs can't fail
        # due to the model ignoring the instructions.
        title_prepared, title_err = validate_report_title(title_raw)
        if title_err:
            logger.warning("save_report_fn: refused — %s", title_err)
            return f"[refused] {title_err}"

        body_validated, body_err = validate_report_body(body_raw)
        if body_err:
            logger.warning("save_report_fn: refused — %s", body_err)
            return f"[refused] {body_err}"

        body_prepared = prepare_report_body(body_validated)

        if extras and "tool_allowlist" in extras and ctx.gateway is not None:
            # The code check runs inside save_report; the sceptic costs a model
            # call, so only a report that would otherwise save gets one.
            body = body_prepared
            clean = not check_report(body, extras.get("evidence", ""),
                                     extras.get("failed_args"))
            if clean and extras.get("tools_ok") and not extras.get("refuse_report"):
                import os
                extras.pop("sceptic_failed", None)
                try:
                    objections = await sceptic_check(
                        ctx.gateway.loop.llm,
                        os.environ.get("SCEPTIC_MODEL") or ctx.gateway.loop.model,
                        body, extras.get("evidence", ""))
                except Exception as e:
                    logger.warning("sceptic failed: %s", e)
                    objections = None
                if objections is None:
                    extras["sceptic_failed"] = True
                elif objections:
                    extras["refusals"] = extras.get("refusals", 0) + 1
                    extras.setdefault("refused_lines", []).extend(objections)
                    if extras["refusals"] > 3:
                        return "[refused] too many unsupported lines. End this run without a report."
                    listed = "\n".join(f"- {o}" for o in objections)
                    return ("[refused] a second reviewer found no support for:\n"
                            f"{listed}\nRemove these or quote what the tools actually returned.")

        # Try save_report first
        result = save_report(title_prepared, body_prepared, extras)

        # If refused (and not an error), fall back to save_to_inbox (Notion)
        if result.startswith("[refused]") and ctx and ctx.gateway:
            try:
                from gateway.skill import CallContext
                skill = ctx.gateway.registry.get("save_to_inbox")
                if skill:
                    fallback = await skill.call({
                        "title": f"{title_prepared} (fallback from vault refusal)",
                        "content": f"> **Refused by save_report:** {result}\n\n{body_prepared}",
                    }, ctx=CallContext(gateway=ctx.gateway, session=ctx.session, chat_id=ctx.chat_id))
                    return f"[fallback to Notion] {fallback}"
            except Exception as e:
                logger.warning("save_report_fn: Notion fallback failed: %s", e)

        return result

    def factory_log_fn(args, *, ctx):
        from core.standing_jobs import factory_log
        return factory_log(args["factory"], ctx.extras if ctx else None)

    async def shorts_channel_report_fn(args, *, ctx):
        from core.standing_jobs import shorts_channel_report
        return await shorts_channel_report(ctx.extras if ctx else None)

    def add_standing_job_fn(args, *, ctx):
        from core.standing_jobs import add_job
        return add_job(args["name"], args.get("schedule", ""), args["prompt"],
                       run_at=args.get("run_at", ""))

    def list_standing_jobs_fn(args, *, ctx):
        from core.standing_jobs import list_jobs
        return list_jobs()

    def standing_jobs_log_fn(args, *, ctx):
        from core.standing_jobs import recent_runs
        return recent_runs(args.get("n", 15))

    def remove_standing_job_fn(args, *, ctx):
        from core.standing_jobs import remove_job
        return remove_job(args["name"])


    def set_voice_mode_fn(args, *, ctx):
        """Turn voice-reply mode on/off for this chat. Sticky per chat.
        When on, Zara's replies to TEXT messages are ALSO sent as a voice
        note (voice notes already get voice replies). Flipped when Owner
        says 'talk to me' / 'voice mode on' / 'stop talking, just text'."""
        if ctx is None or ctx.session is None:
            return "[error] no session"
        on = bool(args.get("on", True))
        ctx.session.voice_mode = on
        _save_session_modes(ctx.session)
        return ("voice mode ON 🔊 — I'll speak my replies. Say 'voice off' "
                "to go back to text." if on else
                "voice mode OFF — text replies only.")

    def set_stt_language_fn(args, *, ctx):
        """Set the language used to transcribe Owner's incoming voice notes.
        'hi'/'hindi' → Hindi model, 'en'/'english' → English, 'auto' → try
        both (less reliable). Sticky per chat. Use when Owner says 'switch
        to Hindi', 'understand my Hindi', 'voice notes are in Hindi', etc."""
        if ctx is None or ctx.session is None:
            return "[error] no session"
        raw = str(args.get("language", "")).strip().lower()
        mapping = {"hi": "hi", "hindi": "hi", "हिंदी": "hi",
                   "en": "en", "english": "en",
                   "auto": "auto", "both": "auto"}
        lang = mapping.get(raw)
        if lang is None:
            return "[error] language must be 'hindi', 'english', or 'auto'"
        ctx.session.stt_lang = lang
        label = {"hi": "Hindi 🇮🇳", "en": "English", "auto": "auto-detect"}[lang]
        return (f"voice transcription set to {label} for this chat — "
                f"send a voice note and I'll transcribe it as {label}.")

    def run_command_fn(args, *, ctx):
        """Run a single allowlisted command in the project sandbox (~/files).
        Used by the coding agent to run/test code. NOT a general shell."""
        from core import safe_exec
        cmd = (args.get("command") or "").strip()
        if not cmd:
            return "[error] command is required"
        result = safe_exec.run(cmd)
        if result.get("status") == "error":
            return f"[error] {result['message']}"
        # Compact, model-friendly rendering.
        parts = [f"exit_code={result['exit_code']}"]
        if result.get("stdout"):
            _n = len([l for l in result["stdout"].splitlines() if l.strip()])
            parts.append(f"stdout ({_n} non-empty lines - use this number, do not count by hand):\n" + result["stdout"])
        if result.get("stderr"):
            parts.append("stderr:\n" + result["stderr"])
        if result.get("truncated"):
            parts.append("[output truncated]")
        return "\n".join(parts)

    def schedule_reminder_fn(args, *, ctx):
        """Create a recurring reminder for the current chat.  The LLM is
        expected to translate the user's natural-language timing into a
        cron expression or @every alias (see the skill description)."""
        from cron import reminders as _rem
        from cron.schedule import CronError
        schedule = (args.get("schedule") or "").strip()
        text = (args.get("text") or "").strip()
        chat_id = ctx.chat_id if ctx is not None else None
        if chat_id is None:
            return "[error] no chat context — can't schedule a reminder here"
        if not schedule or not text:
            return "[error] both 'schedule' and 'text' are required"
        try:
            item = _rem.add_reminder(chat_id, schedule, text)
        except CronError as e:
            return (f"[error] I couldn't read that schedule ({schedule!r}): {e}. "
                    f"Use a cron expression like '0 8 * * *' or an alias like "
                    f"'@every 15m' / '@every 2h'.")
        except ValueError as e:
            return f"[error] {e}"
        except Exception as e:
            return f"[error] failed to save reminder: {e}"
        return (f"reminder set ✅ (id {item['id']}): \"{item['text']}\" "
                f"on schedule {item['schedule']}")

    def list_reminders_fn(args, *, ctx):
        from cron import reminders as _rem
        chat_id = ctx.chat_id if ctx is not None else None
        items = _rem.list_reminders(chat_id)
        if not items:
            return "no reminders set"
        lines = []
        for r in items:
            state = "" if r.get("enabled", True) else " (disabled)"
            lines.append(f"- {r['id']}: \"{r['text']}\" @ {r['schedule']}{state}")
        return "\n".join(lines)

    def snooze_reminder_fn(args, *, ctx):
        from cron import reminders as _rem
        chat_id = ctx.chat_id if ctx is not None else None
        rid = (args.get("reminder_id") or "").strip()
        minutes = int(args.get("minutes", 10) or 10)
        if not rid:
            return "[error] reminder_id is required (get it from list_reminders)"
        ok = _rem.snooze_reminder(rid, minutes, chat_id)
        return (f"snoozed {rid} for {minutes} min ⏳" if ok
                else f"[error] no reminder {rid!r} for this chat")

    def cancel_reminder_fn(args, *, ctx):
        from cron import reminders as _rem
        chat_id = ctx.chat_id if ctx is not None else None
        rid = (args.get("reminder_id") or "").strip()
        if not rid:
            return "[error] reminder_id is required (get it from list_reminders)"
        ok = _rem.cancel_reminder(rid, chat_id)
        return f"cancelled reminder {rid}" if ok else f"[error] no reminder {rid!r} for this chat"

    def schedule_agent_task_fn(args, *, ctx):
        """Schedule a sub-agent to RUN on a recurring schedule and deliver
        its real output — NOT a text reminder. This is how recurring agent
        work (daily news from Zoya, a nightly code check from Rhea, etc.)
        is set up: at fire time the agent actually runs and its result is
        delivered to the chat. The LLM translates NL timing → cron."""
        from cron import scheduled_agents as _sa
        from cron.schedule import CronError
        schedule = (args.get("schedule") or "").strip()
        agent = (args.get("agent") or "").strip()
        task = (args.get("task") or "").strip()
        chat_id = ctx.chat_id if ctx is not None else None
        if chat_id is None:
            return "[error] no chat context — can't schedule an agent task here"
        if not schedule or not agent or not task:
            return "[error] 'schedule', 'agent' and 'task' are all required"
        try:
            item = _sa.add_task(chat_id, schedule, agent, task)
        except CronError as e:
            return (f"[error] I couldn't read that schedule ({schedule!r}): {e}. "
                    f"Use a cron expression like '0 10,22 * * *' (10am & 10pm) "
                    f"or an alias like '@every 6h'.")
        except ValueError as e:
            return f"[error] {e}"
        except Exception as e:
            return f"[error] failed to save scheduled task: {e}"
        return (f"scheduled ✅ (id {item['id']}): {item['agent']} will run "
                f"\"{item['task']}\" on schedule {item['schedule']} and deliver "
                f"the result here automatically.")

    async def back_up_memory_fn(args, *, ctx):
        """Back up Zara's memory to the private GitHub archive on demand and
        report the real outcome. Runs the same archive_to_github the nightly
        cron uses; non-destructive (keeps local files)."""
        try:
            from memory_layer.store import Store
            from memory_layer.paths import memory_dir
            from memory_layer.archive import archive_to_github
            loop = asyncio.get_event_loop()
            res = await loop.run_in_executor(
                None,
                lambda: archive_to_github(
                    Store(base_dir=memory_dir()), prune_after_push=False))
        except Exception as e:  # noqa: BLE001
            return f"⚠️ backup error: {type(e).__name__}: {e}"
        if res.error:
            return f"⚠️ backup didn't go through: {res.error}"
        if getattr(res, "skipped", False):
            return "Nothing new since the last backup — memory's already up to date on GitHub. ✅"
        if res.committed and res.pushed:
            return f"Backed up to GitHub ✅ (commit {res.commit_sha})."
        if res.committed and not res.pushed:
            return (f"Committed locally but the push to GitHub failed "
                    f"(commit {res.commit_sha}). Check the token/repo.")
        return f"Backup ran but nothing was committed (committed={res.committed})."

    def list_scheduled_tasks_fn(args, *, ctx):
        from cron import scheduled_agents as _sa
        chat_id = ctx.chat_id if ctx is not None else None
        items = _sa.list_tasks(chat_id)
        if not items:
            return "no scheduled agent tasks set"
        lines = []
        for r in items:
            state = "" if r.get("enabled", True) else " (disabled)"
            lines.append(
                f"- {r['id']}: {r['agent']} → \"{r['task']}\" @ "
                f"{r['schedule']}{state}")
        return "\n".join(lines)

    def cancel_scheduled_task_fn(args, *, ctx):
        from cron import scheduled_agents as _sa
        chat_id = ctx.chat_id if ctx is not None else None
        tid = (args.get("task_id") or "").strip()
        if not tid:
            return "[error] task_id is required (get it from list_scheduled_tasks)"
        ok = _sa.cancel_task(tid, chat_id)
        return (f"cancelled scheduled task {tid}" if ok
                else f"[error] no scheduled task {tid!r} for this chat")

    async def deep_research_fn(args, *, ctx):
        """Perplexity-style native deep research: iterative multi-source web
        research (plan→search→fetch→reflect→cite) → a cited markdown report.
        Backs Zoya/researcher and Nova/ml_intern; no paid API."""
        import requests as _rq
        from core.config import (OLLAMA_URL, MODEL,
                                  fallback_model_chain)
        from agents.deep_research import deep_research
        topic = (args.get("topic") or args.get("query") or "").strip()
        if not topic:
            return "[error] 'topic' is required"
        model = (args.get("model") or MODEL)

        async def llm_async(messages, temperature=0.4, ctx=16384):
            # think is per-model: a thinking model with thinking OFF returns
            # an empty content field, which this function cannot distinguish
            # from a refusal. See gateway._wants_thinking.
            # Model LADDER, not same-model retries. 2026-08-31 10:00 brief:
            # every synthesis call ReadTimeout'd twice on the primary
            # (2 x 300s each, four calls) and the tool returned nothing. A
            # 150s read-timeout will not become healthy on retry, so an
            # exception falls straight to the next model; only non-200 /
            # empty-200 responses get ONE same-model retry, because 502-class
            # flaps are transport-transient (3 NIM 502s on 2026-08-23).
            loop = asyncio.get_event_loop()
            last = ""
            for mdl in fallback_model_chain(model):
                payload = {"model": mdl, "messages": messages, "stream": False,
                           "think": _wants_thinking(mdl),
                           "options": {"num_ctx": ctx, "temperature": temperature}}
                for attempt in (1, 2):
                    try:
                        r = await loop.run_in_executor(
                            None,
                            lambda payload=payload: _rq.post(
                                OLLAMA_URL, json=payload, timeout=150))
                    except Exception as e:                     # noqa: BLE001
                        last = f"{type(e).__name__}: {e}"
                        logger.warning("deep_research llm: %s raised (%s) — "
                                       "no same-model retry, next model",
                                       mdl, last)
                        break
                    if r.status_code != 200:
                        # Was silently swallowed as "". Log it -- an empty
                        # report and a 502 need different fixes, and for two
                        # days they looked identical.
                        last = f"HTTP {r.status_code}: {r.text[:200]}"
                        logger.warning("deep_research llm: %s attempt %d -> %s",
                                       mdl, attempt, last)
                        continue
                    d = r.json()
                    msg = d.get("message", {}) or {}
                    out = msg.get("content", "") or d.get("response", "") or ""
                    if out.strip():
                        return out
                    # 200 with empty content: name the likely cause rather
                    # than returning "" and letting the caller guess.
                    last = ("200 but empty content"
                            + (" (answer went to `thinking`)"
                               if msg.get("thinking") or msg.get("reasoning_content")
                               else ""))
                    logger.warning("deep_research llm: %s attempt %d -> %s",
                                   mdl, attempt, last)
            logger.error("deep_research llm: every model in the chain failed "
                         "- %s", last)
            return ""

        try:
            report, _sources = await deep_research(
                topic, llm_async,
                rounds=int(args.get("rounds", 2)),
                progress=None)  # tool call = silent; caller delivers the report
        except Exception as e:
            return f"[error] deep_research failed: {e}"
        return report

    async def job_search_fn(args, *, ctx):
        """Search several key-less job boards (Remotive/RemoteOK/Jobicy/
        Arbeitnow), then rank the matches against the user's query with the
        local Ollama model and return a tidy, apply-linked shortlist.  This
        is the native replacement for the dead JSearch/RapidAPI path."""
        import requests as _rq
        from core.config import OLLAMA_URL, MODEL
        from utils.jobs import search_jobs

        query = (args.get("query") or "").strip()
        if not query:
            return "[error] 'query' is required, e.g. 'python developer'"
        location = (args.get("location") or "").strip()
        try:
            limit = max(1, min(int(args.get("limit", 8)), 15))
        except (TypeError, ValueError):
            limit = 8

        # 1) fetch (blocking I/O off the event loop)
        loop = asyncio.get_event_loop()
        try:
            jobs = await loop.run_in_executor(
                None, lambda: search_jobs(query, location, limit))
        except Exception as e:
            return f"[error] job fetch failed: {e}"
        if not jobs:
            where = f" in {location}" if location else ""
            return (f"No jobs found for '{query}'{where} right now. These "
                    f"boards lean toward remote roles — try a broader title "
                    f"(e.g. just 'python') or drop the location.")

        # 2) rank with the local model (best-effort; fall back to fetch order)
        compact = [{
            "i": idx, "title": j["title"], "company": j["company"],
            "location": j["location"], "type": j.get("type", ""),
            "tags": ", ".join(str(t) for t in (j.get("tags") or [])[:8]),
            "desc": (j.get("description") or "")[:240],
        } for idx, j in enumerate(jobs)]

        order = list(range(len(jobs)))
        try:
            sys_msg = (
                "You rank job postings by how well they match the user's "
                "query and location. Return ONLY JSON: {\"order\":[indices]} "
                "— the input 'i' values, best match first, worst dropped. "
                "Favour title/role fit and the requested location (remote "
                "counts as location-flexible). Never invent indices.")
            user_msg = (f"Query: {query}\nLocation: {location or 'any'}\n"
                        f"Jobs:\n{json.dumps(compact, ensure_ascii=False)}")
            payload = {"model": MODEL, "stream": False, "format": "json",
                       "messages": [{"role": "system", "content": sys_msg},
                                    {"role": "user", "content": user_msg}],
                       "options": {"num_ctx": 16384, "temperature": 0.2}}
            r = await loop.run_in_executor(
                None, lambda: _rq.post(OLLAMA_URL, json=payload, timeout=90))
            if r.status_code == 200:
                content = (r.json().get("message", {}) or {}).get("content", "")
                # gemma sometimes wraps JSON in a ```json fence despite
                # format:json — pull the first {...} object out before parsing.
                m = re.search(r"\{.*\}", content, re.DOTALL)
                parsed = json.loads(m.group(0) if m else content).get("order", [])
                clean = [i for i in parsed
                         if isinstance(i, int) and 0 <= i < len(jobs)]
                if clean:
                    # keep the model's order, then append any jobs it dropped
                    # (don't silently lose decent matches it just didn't list)
                    tail = [i for i in range(len(jobs)) if i not in clean]
                    order = clean + tail
        except Exception as e:
            logger.warning("job_search ranking failed, using fetch order: %s", e)

        # 3) format a clean, apply-linked shortlist
        ranked = [jobs[i] for i in order][:limit]
        where = f" in {location}" if location else ""
        lines = [f"💼 Top {len(ranked)} matches for *{query}*{where}:\n"]
        for n, j in enumerate(ranked, 1):
            bits = [b for b in (j.get("location"), j.get("type")) if b]
            meta = " · ".join(bits)
            lines.append(
                f"{n}. *{j['title']}* — {j['company'] or 'Unknown'}"
                + (f"\n   {meta}" if meta else "")
                + f"\n   🔗 {j['url']}  _({j['source']})_")
        lines.append("\nLinks go straight to the listing — apply there.")
        return "\n".join(lines)

    def create_agent_skill_fn(args, *, ctx):
        """Author a new Anthropic-style Agent Skill (a SKILL.md procedure
        packet) and register it live, so it's usable immediately."""
        from core import agent_skills as _as
        name = (args.get("name") or "").strip()
        desc = (args.get("description") or "").strip()
        body = (args.get("instructions") or args.get("body") or "").strip()
        if not name or not body:
            return "[error] 'name' and 'instructions' are required"
        if not desc:
            desc = name
        try:
            path = _as.create_agent_skill(name, desc, body)
        except Exception as e:
            return f"[error] failed to write skill: {e}"
        # register it live (no restart needed)
        try:
            _as.load_agent_skills(ctx.gateway.registry,
                                  skills_dir=str(path.parent.parent))
        except Exception:
            pass
        return (f"agent skill '{name}' created ✅ and registered. Find it via "
                f"search_tools; calling it returns its instructions.")

    # Notion integration (v2). Imported lazily so a missing requests/token
    # never breaks gateway construction.
    from tools.n8n_tools import (
        n8n_list_workflows_fn, n8n_run_workflow_fn,
        n8n_create_workflow_fn, update_latex_resume_fn,
    )
    from tools.price_tools import track_price_fn, untrack_price_fn, price_watches_fn
    from tools.research_tools import book_lookup_fn, shop_search_fn
    from tools.task_tools import add_task_fn, list_tasks_fn, complete_task_fn, clear_tasks_fn
    from tools.resume_tools import (build_resume_fn, tailor_resume_fn,
                                     update_resume_fn)
    from tools.career_tools import draft_application_fn, interview_prep_fn
    from tools.notion_tools import (
        notion_search_fn, notion_read_fn, notion_create_fn, notion_append_fn, notion_save_fn,
    )
    from tools.youtube_tools import youtube_download_fn, youtube_transcript_fn
    from tools.video_tools import analyze_video_fn
    from tools.health_tools import zara_healthcheck_fn
    from tools.tencentdb_memory import (
        tencentdb_health_fn,
        tencentdb_list_tools_fn,
        tencentdb_call_tool_fn,
    )
    from tools.trendshift import trendshift_trending_fn
    from tools.anime_tools import (
        anime_search_fn, anime_popular_fn, anime_recommend_fn,
        anime_discover_fn, anime_random_fn, anime_airing_fn,
        anime_watchlist_fn,
    )
    from tools.manga_tools import (
        manga_search_fn, manga_chapters_fn, manga_popular_fn,
        manga_discover_fn, manga_random_fn, manga_readlist_fn,
        manga_download_fn, manga_for_anime_fn, manga_lookup_fn,
    )
    from core.job_apply import (
        job_fit_fn, cover_letter_fn,
        # aliased: tools.career_tools already exports interview_prep_fn above,
        # and an unaliased import here silently rebinds it — which swaps the
        # existing career "interview_prep" skill's implementation out from
        # under it and drops one of the two same-named Skill entries.
        interview_prep_fn as interview_brief_fn,
    )
    from tools.anime_alerts import anime_alert_fn
    from tools.memory_tools import (
        memory_backup_fn, memory_never_remember_fn,
    )
    from tools.team_tools import team_post_fn, team_board_fn
    from tools.git_tools import (
        github_create_repo_fn, github_publish_dir_fn, github_commit_push_fn,
        github_clone_fn, github_list_repos_fn, github_open_pr_fn, github_create_issue_fn,
    )
    from tools.free_api import SPECS, build_skill
    from tools.pipeline_tools import (
        shorts_status_fn, shorts_render_fn, shorts_post_fn,
        linkedin_status_fn, linkedin_draft_fn,
        linkedin_drafts_fn, linkedin_publish_fn,
        roblox_propose_fn, roblox_make_fn, roblox_status_fn,
    )

    skills.extend([
        # ── Owner's content pipelines (shorts-factory / linkedin-factory) ──
        # Status tools are always_on so she can answer "did it post?" without
        # the router first having to guess the right category. The two acting
        # tools are not: shorts_post publishes to the real YouTube channel and
        # linkedin_draft costs an LLM call plus a Telegram page, so neither
        # should fire from a question that only asked how things are going.
        Skill("shorts_status", "Check the bytsyz1 YouTube Shorts pipeline: is the renderer and poster up, how many videos are rendered and queued for upload, how many went out today against the 2/day cap, and the most recent error. Use whenever asked how the Shorts/videos/channel are doing, or why nothing has posted.",
              {"properties": {}, "required": []},
              shorts_status_fn, category="pipelines", always_on=True,
              tags=["shorts", "youtube", "video", "pipeline", "status", "bytsyz1", "channel"]),
        Skill("linkedin_status", "Check the LinkedIn posting pipeline: how many drafts exist, how many are waiting for approval on Telegram, how many were published, and the most recent error. Use whenever asked about LinkedIn drafts or posts.",
              {"properties": {}, "required": []},
              linkedin_status_fn, category="pipelines", always_on=True,
              tags=["linkedin", "draft", "post", "pipeline", "status"]),
        Skill("shorts_render", "Start rendering a NEW YouTube Short. The topic is sourced automatically (Trendshift, Hacker News, news). Takes several minutes; it does not upload anything. Only use when asked to make/render a new video. To make a Short from a SPECIFIC manga, pass series (and chapter); without them the topic is picked automatically, so never call it bare when Owner named a manga.",
              {"properties": {"series": {"type": "string", "description": "manga series name, e.g. Martial Inverse"}, "chapter": {"type": "string", "description": "chapter number, e.g. 1"}}, "required": []},
              shorts_render_fn, category="pipelines", always_on=False,
              tags=["shorts", "render", "make", "video", "create"]),
        Skill("shorts_post", "Upload the next ready Short to YouTube now, instead of waiting for the 09:00/18:00 window. Respects the 2-per-day cap and returns what it did. This PUBLISHES to the real channel — only use when explicitly asked to post/upload now.",
              {"properties": {}, "required": []},
              shorts_post_fn, category="pipelines", always_on=False,
              tags=["shorts", "post", "upload", "publish", "youtube"]),
        Skill("linkedin_draft", "Write a NEW LinkedIn draft from a current story and send it to Telegram with approve/skip buttons. It does not publish — Owner taps approve. Only use when asked to draft/write a LinkedIn post.",
              {"properties": {}, "required": []},
              linkedin_draft_fn, category="pipelines", always_on=False,
              tags=["linkedin", "draft", "write", "post"]),
        Skill("linkedin_drafts", "List the LinkedIn drafts still waiting for approval (id and first line), newest last. Use before linkedin_publish when it is unclear which draft Owner means.",
              {"properties": {}, "required": []},
              linkedin_drafts_fn, category="pipelines", always_on=True,
              tags=["linkedin", "draft", "pending", "approve"]),
        Skill("linkedin_publish", "PUBLISH a waiting LinkedIn draft to Owner's real LinkedIn, exactly as tapping 'Post it' on the Telegram draft does, or skip it. Only when Owner explicitly says to send/post/publish it (e.g. he replies 'send' to your LinkedIn report). When he replies to one of your 'LinkedIn draft <id>' messages, pass that id (and action='skip' if he says skip). draft='latest' means today's newest draft; otherwise pass the 8-character id from linkedin_drafts. Never use it on your own initiative.",
              {"properties": {"draft": {"type": "string", "description": "'latest' or a draft id from linkedin_drafts"},
                              "action": {"type": "string", "enum": ["post", "skip"]}},
               "required": []},
              linkedin_publish_fn, category="pipelines", always_on=True,
              tags=["linkedin", "publish", "send", "post", "approve"]),
        Skill("roblox_propose", "Come up with 3 ideas for a new Roblox-style blocky-character story video and send them to Owner on Telegram to choose from. Renders nothing. Use when asked for Roblox video ideas, or on your own to suggest a new one (never make one without his pick).",
              {"properties": {}, "required": []},
              roblox_propose_fn, category="pipelines", always_on=False,
              tags=["roblox", "story", "video", "ideas", "propose"]),
        Skill("roblox_make", "Write and render the Roblox-style story video for an idea Owner APPROVED (about 20 minutes on the Pi; the finished video is sent to Telegram, never posted). Only after he picked an idea number; get the proposal id from roblox_status.",
              {"properties": {"proposal": {"type": "string", "description": "proposal id from roblox_status"},
                              "idea": {"type": "string", "description": "idea number he picked, 1-3"}},
               "required": ["proposal", "idea"]},
              roblox_make_fn, category="pipelines", always_on=False,
              tags=["roblox", "story", "video", "render", "make", "approve"]),
        Skill("roblox_status", "Latest Roblox-video proposal (with ids and idea numbers) and latest render job state.",
              {"properties": {}, "required": []},
              roblox_status_fn, category="pipelines", always_on=True,
              tags=["roblox", "story", "video", "status"]),
        Skill("analyze_video", "Analyze/understand ANY video from a link — YouTube, Instagram reels, TikTok, etc. — even ones without captions. Returns the video's title, description, and either its transcript OR (when there are no captions) descriptions of sampled frames from the actual footage. Use this when the user shares a video link and wants you to summarise it, say what's in it, or answer questions about it. After it returns, YOU write the summary/answer.",
              {"properties": {"url": {"type": "string"}}, "required": ["url"]},
              analyze_video_fn, category="video", always_on=True, tags=["video", "reels", "tiktok", "youtube", "analyze", "summarise", "vision"]),
        Skill("youtube_download", "Download a YouTube video and send it to the chat. format 'mp4' (video, capped at 720p / 1.5GB) or 'mp3' (audio only). Use mp3 when the user just wants the audio/song, or for long videos.",
              {"properties": {"url": {"type": "string"}, "format": {"type": "string", "enum": ["mp4", "mp3"], "default": "mp4"}}, "required": ["url"]},
              youtube_download_fn, category="youtube", always_on=False, tags=["youtube", "download", "video", "audio"]),
        Skill("youtube_transcript", "Fetch a YouTube video's transcript (auto-captions) as text — WITHOUT downloading the video. Use this when the user wants you to summarise, answer questions about, or pull quotes from a YouTube video. Returns the transcript; you then summarise it yourself.",
              {"properties": {"url": {"type": "string"}}, "required": ["url"]},
              youtube_transcript_fn, category="youtube", always_on=False, tags=["youtube", "transcript", "summarise"]),

        Skill("search_pages", "Search the user's Notion workspace for pages/databases by text. Returns matches with their ids. Use first to find a page before reading/appending.",
              {"properties": {"query": {"type": "string"}, "limit": {"type": "integer", "default": 10}}, "required": ["query"]},
              notion_search_fn, category="notion", always_on=True, tags=["notion", "search", "notes"]),
        Skill("read_page", "Read a Notion page's title and text content. Accepts a page id or a notion.so URL.",
              {"properties": {"page_id": {"type": "string", "description": "page id or notion.so URL"}}, "required": ["page_id"]},
              notion_read_fn, category="notion", always_on=True, tags=["notion", "read", "notes"]),
        Skill("draft_page", "Create a new Notion page under a parent page, with an optional body. Use search_pages to find the parent_id.",
              {"properties": {"parent_id": {"type": "string"}, "title": {"type": "string"}, "content": {"type": "string"}}, "required": ["parent_id", "title"]},
              notion_create_fn, category="notion", always_on=False, tags=["notion", "create", "write"]),
        Skill("append_to_page", "Append text (as paragraphs) to an existing Notion page.",
              {"properties": {"page_id": {"type": "string"}, "content": {"type": "string"}}, "required": ["page_id", "content"]},
              notion_append_fn, category="notion", always_on=False, tags=["notion", "append", "write"]),
        Skill("save_to_inbox", "Save content (a web clip, research summary, idea, or anything) to Notion as a NEW page. Composes with reach_read / web_fetch: read something, then save it. Saves under parent_id, or NOTION_INBOX_PAGE_ID, or a page named 'Inbox'.",
              {"properties": {"title": {"type": "string"}, "content": {"type": "string"}, "parent_id": {"type": "string", "description": "optional parent page id/URL; defaults to your Notion inbox"}}, "required": ["title"]},
              notion_save_fn, category="notion", always_on=True, tags=["notion", "save", "clip", "web", "research"]),
        Skill("create_repo", "Create a new GitHub repository on Owner's account (youruser). Use whenever asked to make/create a git repo or put something on GitHub. Returns the repo URL. To publish existing code/a folder, use publish_directory instead.",
              {"properties": {"name": {"type": "string"}, "private": {"type": "boolean", "default": True}, "description": {"type": "string"}}, "required": ["name"]},
              github_create_repo_fn, category="git", always_on=True, tags=["git", "github", "repo", "create"]),
        Skill("publish_directory", "Create a GitHub repo (if needed) and push a local folder to it in one step — git init, commit, and push. Use to publish a project or workspace to GitHub. 'path' is the folder to publish.",
              {"properties": {"path": {"type": "string"}, "name": {"type": "string"}, "private": {"type": "boolean", "default": True}, "description": {"type": "string"}, "message": {"type": "string", "default": "Initial commit"}}, "required": ["path"]},
              github_publish_dir_fn, category="git", always_on=True, tags=["git", "github", "repo", "push", "publish"]),
        Skill("commit_and_push", "Commit ALL changes in an existing local git repo and push them. Use to save/ship work in a repo that already exists (e.g. after Rhea edits code). path = the repo folder.",
              {"properties": {"path": {"type": "string"}, "message": {"type": "string"}, "branch": {"type": "string", "description": "optional: commit on this branch"}}, "required": ["path", "message"]},
              github_commit_push_fn, category="git", always_on=True, tags=["git", "commit", "push", "ship"]),
        Skill("clone_repository", "Clone a GitHub repo into the agent workspace so you/Rhea can work on it. repo = name, owner/name, or a git url.",
              {"properties": {"repo": {"type": "string"}, "dest": {"type": "string"}}, "required": ["repo"]},
              github_clone_fn, category="git", always_on=False, tags=["git", "clone", "checkout"]),
        Skill("list_repositories", "List Owner's most recently-updated GitHub repos (name + description + visibility).",
              {"properties": {"limit": {"type": "integer", "default": 30}}, "required": []},
              github_list_repos_fn, category="git", always_on=False, tags=["git", "github", "list", "repos"]),
        Skill("open_pull_request", "Open a pull request on a repo. head = the branch with your changes, base = target (default main).",
              {"properties": {"repo": {"type": "string"}, "title": {"type": "string"}, "head": {"type": "string"}, "base": {"type": "string", "default": "main"}, "body": {"type": "string"}}, "required": ["repo", "title", "head"]},
              github_open_pr_fn, category="git", always_on=False, tags=["git", "github", "pr", "pull-request"]),
        Skill("open_issue", "Create an issue on a GitHub repo.",
              {"properties": {"repo": {"type": "string"}, "title": {"type": "string"}, "body": {"type": "string"}}, "required": ["repo", "title"]},
              github_create_issue_fn, category="git", always_on=False, tags=["git", "github", "issue"]),
        Skill("draft_application", "Draft a tailored cover-letter angle + 'why I fit' blurb for a job, grounded in Owner's resume. Pass job='<pasted job description>' or job_id=<id from the briefing's job matches>; with neither, uses his current top match. A DRAFT for him to review — never auto-sends.",
              {"properties": {"job": {"type": "string"}, "job_id": {"type": "string"}}, "required": []},
              draft_application_fn, category="career", always_on=True, tags=["job", "cover letter", "apply", "application"]),
        Skill("interview_prep", "Generate the most likely interview questions for a job plus how Owner should answer each using his real background. Pass job='<pasted JD>' or job_id; defaults to his top current match.",
              {"properties": {"job": {"type": "string"}, "job_id": {"type": "string"}}, "required": []},
              interview_prep_fn, category="career", always_on=True, tags=["job", "interview", "prep", "questions"]),
        Skill("build_resume", "Regenerate Owner's resume PDF from his stored resume data and send it to the chat. Use when he asks for his resume / to rebuild or re-send it.",
              {"properties": {}, "required": []},
              build_resume_fn, category="career", always_on=True, tags=["resume", "cv", "job", "pdf"]),
        Skill("tailor_resume", "Tailor Owner's resume to ONE specific job and send him the tailored PDF. Use whenever he sends a job link/posting or asks for a resume 'for this job'. Pass job_url for a link, or jd_text if he pasted the description. Only re-angles real facts from his resume — never invents experience, and never applies to the job.",
              {"properties": {"job_url": {"type": "string"}, "jd_text": {"type": "string"}, "title": {"type": "string"}}, "required": []},
              tailor_resume_fn, category="career", always_on=True, tags=["resume", "cv", "job", "tailor", "pdf"]),
        Skill("update_resume", "Update one field of Owner's resume then rebuild+send it. field = phone/email/location/summary/linkedin/github/name (value replaces it), or field='open_source' (value is appended as a new Open Source bullet, e.g. a merged PR). Use when he says things like 'add my phone 98...', 'add this LangChain PR <link>', 'update my summary to ...'.",
              {"properties": {"field": {"type": "string"}, "value": {"type": "string"}}, "required": ["field", "value"]},
              update_resume_fn, category="career", always_on=True, tags=["resume", "cv", "update", "edit"]),
        Skill("track_price", "Start tracking a product's price from its URL (Amazon/Flipkart/any shop page). Use when Owner sends a product link and wants to watch/track its price, e.g. 'track this watch'. Re-checked every 6h; he gets an alert on price drops.",
              {"properties": {"url": {"type": "string"}, "name": {"type": "string", "description": "optional friendly name"}}, "required": ["url"]},
              track_price_fn, category="shopping", always_on=True, tags=["price", "track", "watch", "shopping", "deal", "amazon", "flipkart"]),
        Skill("untrack_price", "Stop tracking a price-watched item (by its #id or name).",
              {"properties": {"item": {"type": "string"}}, "required": ["item"]},
              untrack_price_fn, category="shopping", always_on=False, tags=["price", "untrack", "remove"]),
        Skill("price_watches", "List everything on Owner's price watchlist with current + lowest seen prices.",
              {"properties": {}, "required": []},
              price_watches_fn, category="shopping", always_on=True, tags=["price", "list", "watchlist", "deals"]),
        Skill("shop_search", "Search online shops for a product and return options with prices and links (Amazon, Flipkart, Smartprix, etc.). Use when Owner wants the price of / where to buy / options for a product, e.g. 'boAt 255 neckband kitne ka', 'good earbuds under 2000'. Returns a shortlist; you then recommend the best picks.",
              {"properties": {"query": {"type": "string", "description": "the product to search for"}}, "required": ["query"]},
              shop_search_fn, category="shopping", always_on=True, tags=["shopping", "product", "price", "buy", "amazon", "flipkart", "deal"]),
        Skill("book_lookup", "Look up a book (author, year, rating, buy link) via OpenLibrary. Use when Owner asks about a book — details, is it good, who wrote it, where to buy. Pass title and/or author.",
              {"properties": {"query": {"type": "string", "description": "book title and/or author"}}, "required": ["query"]},
              book_lookup_fn, category="research", always_on=True, tags=["book", "books", "read", "author", "openlibrary"]),
        Skill("add_task", "Add one or more items to Owner's daily to-do list. Use whenever he says what he needs/plans/wants to do — 'aaj ye karna hai', 'add task X', 'ye mere kaam hain: a, b, c'. Pass task='...' (multiple allowed via newlines/semicolons) or tasks=[...]. These appear in his morning briefing.",
              {"properties": {"task": {"type": "string"}, "tasks": {"type": "array", "items": {"type": "string"}}}, "required": []},
              add_task_fn, category="tasks", always_on=True, tags=["task", "todo", "to-do", "kaam", "plan", "list", "add"]),
        Skill("list_tasks", "Show Owner's current to-do list (pending items).",
              {"properties": {"include_done": {"type": "boolean", "default": False}}, "required": []},
              list_tasks_fn, category="tasks", always_on=True, tags=["task", "todo", "list", "kaam", "show"]),
        Skill("complete_task", "Mark a task as done — by its #id or matching text. Use when Owner says he finished/did something on his list.",
              {"properties": {"task": {"type": "string"}}, "required": ["task"]},
              complete_task_fn, category="tasks", always_on=True, tags=["task", "done", "complete", "finished", "hogaya"]),
        Skill("clear_tasks", "Clear tasks. which='done' (default) removes completed; which='all' wipes the whole list.",
              {"properties": {"which": {"type": "string", "enum": ["done", "all"]}}, "required": []},
              clear_tasks_fn, category="tasks", always_on=False, tags=["task", "clear", "reset"]),
        Skill("n8n_list_workflows", "List the automation workflows in Owner's n8n instance (name, id, active/inactive). Use when Owner asks what automations exist.",
              {"properties": {}, "required": []},
              n8n_list_workflows_fn, category="automation", always_on=True, tags=["n8n", "automation", "workflow", "list"]),
        Skill("n8n_run_workflow", "Run/trigger one of Owner's n8n automation workflows by name (must have a Webhook trigger). Use when Owner asks to run/trigger an automation, e.g. 'run the price check'. Optional payload dict is passed to the workflow. If the workflow's JSON response includes 'pdf_path' or 'file_path', the file is auto-sent to the current chat.",
              {"properties": {"name": {"type": "string"}, "payload": {"type": "object"}}, "required": ["name"]},
              n8n_run_workflow_fn, category="automation", always_on=True, tags=["n8n", "automation", "workflow", "run", "trigger"]),
        Skill("n8n_create_workflow", "Create a new n8n workflow from a workflow-JSON definition and import it into n8n. Pass workflow_json (same shape as the n8n UI Import-from-File accepts). Validates that the JSON has a Webhook trigger and a 'path' set, then POSTs to n8n's REST API. By default the new workflow is INACTIVE (Owner has to activate it in the n8n UI). Use this when Owner says 'make me an n8n workflow that does X' or you (Zara) decide a new automation is worth building. After creation, you MUST also append a one-paragraph entry to the `tools.md` bootstrap file (so future you knows when to fire the new workflow) and tell the user the workflow's name + webhook path.",
              {"properties": {"workflow_json": {"type": "string", "description": "full n8n workflow JSON as a string"}, "activate": {"type": "boolean", "default": False}}, "required": ["workflow_json"]},
              n8n_create_workflow_fn, category="automation", always_on=True, tags=["n8n", "automation", "workflow", "create", "build", "import"]),
        Skill("update_latex_resume", "Update Owner's LaTeX resume from a free-text instruction and send the rebuilt PDF to the chat. Pass `instruction` as a natural-language description of what changed (e.g. 'started a new role at Anthropic in June 2026 as a Member of Technical Staff doing AI safety interpretability research' or 'change the first Rinex.ai bullet to mention YOLOv11' or 'add Hindi to my skills' or 'drop the courses line'). The n8n workflow `resume-update` parses this with Ollama, patches resume.tex, rebuilds the PDF with tectonic, and returns it. This is the high-level entry point — use it whenever Owner says things like 'update my resume', 'I started a new job', 'add this to my CV', 'change X to Y in my resume'.",
              {"properties": {"instruction": {"type": "string", "description": "natural-language description of the change"}}, "required": ["instruction"]},
              update_latex_resume_fn, category="career", always_on=True, tags=["resume", "cv", "update", "edit", "latex", "pdf"]),
        # TencentDB-Agent-Memory bridge: read-only access to LLM-Wiki (uploaded
        # docs auto-extracted into searchable pages) and Code-Graph (cloned
        # repos indexed by symbol/file/call-edges). Two-step pattern —
        # list_tools to see what's available for a knowledge_id, then call_tool
        # to execute. Long-tail because the model should discover them via
        # search_tools, not auto-include in every prompt. Off unless
        # ZARA_TENCENTDB_MEMORY=1.
        Skill("tencentdb_health", "Probe the TencentDB-Agent-Memory Knowledge Service (upstream of the wiki + code-graph bridge). Use FIRST when tencentdb_list_tools or tencentdb_call_tool fails — the upstream may be down, the URL wrong, or the docker stack dead. Returns the upstream /health payload plus Zara's connection details.",
              {"properties": {}},
              tencentdb_health_fn, category="research", always_on=False, tags=["tencentdb", "memory", "knowledge", "health", "wiki", "code-graph"]),
        Skill("tencentdb_list_tools", "List the read-only tools available for ONE TencentDB knowledge resource (a wiki or a code-graph). Call this first with a knowledge_id — the response gives you the tool names + JSON-Schema-shaped params so you can then call tencentdb_call_tool correctly. Knowledge ids come from the TencentDB Panel dashboard (wiki_*, cg_*).",
              {"properties": {"knowledge_id": {"type": "string", "description": "the wiki_* or cg_* id from the TencentDB Panel"}}, "required": ["knowledge_id"]},
              tencentdb_list_tools_fn, category="research", always_on=False, tags=["tencentdb", "memory", "knowledge", "wiki", "code-graph", "list"]),
        Skill("tencentdb_call_tool", "Execute one read-only tool against a TencentDB knowledge resource. Wiki tools: get_info, search (BM25), list_pages, read_page, get_graph, list_raw, read_raw. Code-graph tools: get_info, search (symbol), explore (preferred for any code question — returns source by file), callers, callees, impact, node, status, files. Tool name must EXACTLY match what tencentdb_list_tools returned (case-sensitive). params is the dict matching that tool's schema. If status=403, your tool_name is wrong — re-list. If 404, your knowledge_id is wrong.",
              {"properties": {"knowledge_id": {"type": "string"}, "tool_name": {"type": "string"}, "params": {"type": "object", "description": "per the tool's schema from tencentdb_list_tools"}}, "required": ["knowledge_id", "tool_name"]},
              tencentdb_call_tool_fn, category="research", always_on=False, tags=["tencentdb", "memory", "knowledge", "wiki", "code-graph", "call", "explore", "search"]),
        Skill("trendshift_trending", "List currently trending GitHub repositories on TrendShift.io — daily momentum ranking (rising stars today, not all-time peaks). Use when Owner asks 'kya trending hai github pe', 'trending repos', 'new projects to watch', 'trending in python', or any momentum question. Filter by language (substring) and limit (max 25). since: today (default), week, or month. Returns a JSON list the model quotes.",
              {"properties": {
                  "language": {"type": "string", "description": "optional filter, e.g. 'python', 'rust', 'go' (substring match)"},
                  "limit":    {"type": "integer", "default": 10, "minimum": 1, "maximum": 25},
                  "since":    {"type": "string", "enum": ["today", "week", "month"], "default": "today"},
              }, "required": []},
              trendshift_trending_fn, category="research", always_on=False,
              tags=["trendshift", "trending", "github", "repos", "momentum", "rising", "research"]),
        Skill("anime_recommend", "Suggest anime similar to one Owner already likes — AniList's own recommendation graph, not a guess. Use whenever he asks what to watch next, 'X jaisa kuch batao', or for suggestions based on a show. Pass the anime he liked as `title`.",
              {"properties": {"title": {"type": "string", "description": "anime he already liked"}, "limit": {"type": "integer", "default": 8}}, "required": ["title"]},
              anime_recommend_fn, category="anime", always_on=True, tags=["anime", "recommend", "suggest", "similar", "watch next"]),
        Skill("anime_popular", "Find popular/trending anime. `kind`: trending (hot right now), popular (all-time most watched), top (highest rated ever), season (popular this season), upcoming (most anticipated). Use for 'kya popular hai', 'trending anime', 'best anime of all time', 'is season kya aa raha hai'.",
              {"properties": {"kind": {"type": "string", "enum": ["trending", "popular", "top", "season", "upcoming"], "default": "trending"}, "limit": {"type": "integer", "default": 10}}, "required": []},
              anime_popular_fn, category="anime", always_on=True, tags=["anime", "popular", "trending", "top", "seasonal", "best"]),
        Skill("anime_search", "Look up a specific anime by name — score, year, episode count, genres, airing status and synopsis. Use when Owner names a show and wants details.",
              {"properties": {"query": {"type": "string"}, "limit": {"type": "integer", "default": 5}}, "required": ["query"]},
              anime_search_fn, category="anime", always_on=False, tags=["anime", "search", "lookup", "details"]),
        Skill("anime_discover", "Browse anime by genre, year or format. `genres` is a list like [\"Action\",\"Psychological\"]. `sort`: score, popularity, trending, newest. Use for 'koi accha horror anime', 'best romance of 2024'.",
              {"properties": {"genres": {"type": "array", "items": {"type": "string"}}, "year": {"type": "integer"}, "format": {"type": "string"}, "sort": {"type": "string", "enum": ["score", "popularity", "trending", "newest"], "default": "score"}, "limit": {"type": "integer", "default": 10}}, "required": []},
              anime_discover_fn, category="anime", always_on=False, tags=["anime", "genre", "discover", "browse", "horror", "romance"]),
        Skill("anime_random", "Pick one anime at random, optionally filtered by genre. Use when Owner can't decide — 'kuch bhi suggest kar do', 'surprise me'.",
              {"properties": {"genre": {"type": "string"}}, "required": []},
              anime_random_fn, category="anime", always_on=False, tags=["anime", "random", "surprise", "pick"]),
        Skill("anime_airing", "When does the next episode of an airing anime drop? Returns a countdown. Use for 'next episode kab aayega'.",
              {"properties": {"title": {"type": "string"}}, "required": ["title"]},
              anime_airing_fn, category="anime", always_on=False, tags=["anime", "airing", "episode", "schedule", "countdown"]),
        Skill("anime_watchlist", "Owner's anime watchlist. action: list, add, remove. Titles are normalised against AniList on add, so 'uzaki' becomes the real title. Use when he says 'add to my watchlist', 'kya dekhna tha mujhe'.",
              {"properties": {"action": {"type": "string", "enum": ["list", "add", "remove"], "default": "list"}, "title": {"type": "string"}, "note": {"type": "string"}}, "required": []},
              anime_watchlist_fn, category="anime", always_on=False, tags=["anime", "watchlist", "queue", "saved", "to watch"]),
        Skill("manga_search", "Look up a specific manga by name — status, year, demographic, tags, rating and a link to read it on MangaDex. Use whenever Owner names a manga, INSTEAD of telling him to go search for it himself.",
              {"properties": {"query": {"type": "string"}, "limit": {"type": "integer", "default": 5}, "type": {"type": "string", "enum": ["any", "manga", "manhwa", "webtoon", "long", "manhua"], "default": "any", "description": "Filter to Korean webtoons/manhwa or Chinese manhua when he says 'manhwa', 'webtoon', 'korean comic'."}}, "required": ["query"]},
              manga_search_fn, category="manga", always_on=True, tags=["manga", "search", "lookup", "comic", "manhwa", "read"]),
        Skill("manga_chapters", "List a manga's chapters with a read link for each. Use this ONLY when Owner explicitly wants the chapter LIST or a link — 'kitne chapters hain', 'list the chapters'. If he wants to READ or GET the manga, use manga_download instead and send him the file.",
              {"properties": {"title": {"type": "string"}, "language": {"type": "string", "default": "en"}, "limit": {"type": "integer", "default": 15}, "newest": {"type": "boolean", "default": False}, "type": {"type": "string", "enum": ["any", "manga", "manhwa", "webtoon", "long", "manhua"], "default": "any", "description": "Filter to Korean webtoons/manhwa (comic+long strip) or Chinese manhua. Use when he says 'manhwa', 'webtoon', 'korean comic'."}}, "required": ["title"]},
              manga_chapters_fn, category="manga", always_on=True, tags=["manga", "chapters", "read", "download", "links"]),
        Skill("factory_manga_videos", "List the manga recap videos Owner's Shorts factory has made (series, chapter, title). Use FIRST whenever he refers to a manga by 'the new video', 'jo video bani', 'that one', a nickname or a vague description (e.g. 'the girl who is shy'); then call manga_download with the exact series and chapter it returns.",
              {"properties": {"query": {"type": "string", "description": "words he used, e.g. 'girl shy'"}}, "required": []},
              __import__("tools.manga_tools", fromlist=["factory_manga_videos_fn"]).factory_manga_videos_fn,
              category="manga", always_on=True, tags=["manga", "video", "factory", "shorts", "which"]),
        Skill("manga_download", "Download a manga chapter and SEND it to Owner as a readable file (PDF by default, or cbz). THIS IS THE DEFAULT for any request to get, read, fetch or send a manga — 'get me <manga>', 'padhna hai', 'file bhej', 'download kar do'. Send the file; do NOT reply with a MangaDex link instead. Omit `chapter` for a oneshot or the first chapter. It sends the file itself — do not follow it with another send step.",
              {"properties": {"title": {"type": "string"}, "chapter": {"type": "string"}, "format": {"type": "string", "enum": ["pdf", "cbz"], "default": "pdf"}, "hq": {"type": "boolean", "default": False}, "language": {"type": "string", "default": "en"}, "type": {"type": "string", "enum": ["any", "manga", "manhwa", "webtoon", "long", "manhua"], "default": "any", "description": "Filter to Korean webtoons/manhwa or Chinese manhua when a generic name has multiple versions."}}, "required": ["title"]},
              manga_download_fn, category="manga", always_on=True, tags=["manga", "download", "file", "pdf", "cbz", "send", "read offline"]),
        Skill("manga_for_anime", "Given an ANIME, find the manga it was adapted from and where to read it — episode count vs chapter count, plus a MangaDex link. Use for iska manga hai kya, is there a manga for this, where do I continue after the anime.",
              {"properties": {"anime": {"type": "string"}}, "required": ["anime"]},
              manga_for_anime_fn, category="manga", always_on=False, tags=["manga", "anime", "adaptation", "source", "continue", "where to read"]),
        Skill("manga_popular", "Most-followed, top-rated, recently-updated or newest manga. kind: popular, top, latest, newest. Returns a LIST only and sends no file — if he wanted something sent, follow up with manga_download.",
              {"properties": {"kind": {"type": "string", "enum": ["popular", "top", "latest", "newest"], "default": "popular"}, "limit": {"type": "integer", "default": 10}, "type": {"type": "string", "enum": ["any", "manga", "manhwa", "webtoon", "long", "manhua"], "default": "any", "description": "Filter to Korean webtoons/manhwa or Chinese manhua."}}, "required": []},
              manga_popular_fn, category="manga", always_on=False, tags=["manga", "popular", "top", "trending", "best"]),
        Skill("manga_discover", "Browse manga by tag, demographic, status or year. `tags` is a list like [\"Romance\",\"Psychological\"]; demographic is shounen/shoujo/seinen/josei. Use for 'koi accha seinen manga', 'best romance manga'. Returns a LIST only and sends no file — if he wanted something sent, follow up with manga_download.",
              {"properties": {"tags": {"type": "array", "items": {"type": "string"}}, "demographic": {"type": "string"}, "status": {"type": "string"}, "year": {"type": "integer"}, "sort": {"type": "string", "enum": ["popular", "top", "latest", "newest"], "default": "top"}, "limit": {"type": "integer", "default": 10}, "type": {"type": "string", "enum": ["any", "manga", "manhwa", "webtoon", "long", "manhua"], "default": "any", "description": "Filter to Korean webtoons/manhwa or Chinese manhua."}}, "required": []},
              manga_discover_fn, category="manga", always_on=False, tags=["manga", "genre", "discover", "browse", "seinen", "shounen", "manhwa", "webtoon"]),
        Skill("manga_random", "Pick one manga at random, optionally filtered by tag. Use when Owner can't decide what to read. Returns a SUGGESTION only and sends NO file. If he asked you to SEND him something to read ('koi manga bhej', 'send me a manga'), follow this with manga_download for the title you picked, in the same turn — do not stop at the suggestion.",
              {"properties": {"tag": {"type": "string"}, "type": {"type": "string", "enum": ["any", "manga", "manhwa", "webtoon", "long", "manhua"], "default": "any", "description": "Filter to Korean webtoons/manhwa or Chinese manhua ('koi manhwa suggest kar')."}}, "required": []},
              manga_random_fn, category="manga", always_on=False, tags=["manga", "random", "surprise", "pick", "manhwa", "webtoon"]),
        Skill("manga_readlist", "Owner's manga reading list. action: list, add, remove. Titles are normalised against MangaDex on add, so a rough name becomes the real title plus a link.",
              {"properties": {"action": {"type": "string", "enum": ["list", "add", "remove"], "default": "list"}, "title": {"type": "string"}, "note": {"type": "string"}}, "required": []},
              manga_readlist_fn, category="manga", always_on=False, tags=["manga", "readlist", "reading list", "queue", "saved", "to read"]),
        Skill("job_fit", "Score ONE job posting against Owner's real resume and say whether it's worth applying to — strengths, gaps, and a blunt verdict. Use for 'should I apply to this', 'is this worth it', 'check this job' with a link or pasted description. Pass the link as `url`, or the pasted posting text as `text`.",
              {"properties": {"url": {"type": "string", "description": "job posting URL"}, "text": {"type": "string", "description": "pasted posting text, if there's no link"}}, "required": []},
              job_fit_fn, category="jobs", always_on=True, tags=["job", "fit", "score", "should i apply", "evaluate", "posting", "vacancy"]),
        Skill("cover_letter", "Write a tailored cover letter for ONE job posting, grounded strictly in Owner's real resume (it never invents experience). Use for 'write a cover letter for this'. Pass `url` or `text`; `tone` is optional.",
              {"properties": {"url": {"type": "string"}, "text": {"type": "string"}, "tone": {"type": "string", "description": "e.g. 'direct and specific', 'warm', 'formal'"}}, "required": []},
              cover_letter_fn, category="jobs", always_on=True, tags=["cover letter", "application", "job", "apply", "letter"]),
        Skill("interview_brief", "Prep Owner for an interview against ONE SPECIFIC posting he has the link or text for: what they'll probe, STAR answers built from his real projects, where they'll push, and questions to ask back. Pass `url` or `text`. (For his current top job match without a link, use interview_prep instead.)",
              {"properties": {"url": {"type": "string"}, "text": {"type": "string"}}, "required": []},
              interview_brief_fn, category="jobs", always_on=False, tags=["interview", "prep", "star", "questions", "hr round", "technical round"]),
        Skill("manga_lookup", "Look a manga up across BOTH catalogues: MangaDex (where a file can actually come from) and MangaUpdates (much bigger catalogue, info only). Use when a title isn't on MangaDex, when he asks what a manga is, or when manga_download came back empty. Answers 'does it even exist' as well as 'can I read it here'.",
              {"properties": {"title": {"type": "string"}}, "required": ["title"]},
              manga_lookup_fn, category="manga", always_on=False, tags=["manga", "lookup", "info", "exists", "mangaupdates", "search", "other sites"]),
        Skill("anime_alert", "Track an anime and ping Owner when a new episode drops. action: add (default), remove, list. Use for 'iske episodes ka batana', 'notify me when <show> ep comes', 'alert lagao'. Checks every 20 min on its own — he does not need to ask again.",
              {"properties": {"action": {"type": "string", "enum": ["add", "remove", "list"], "default": "add"}, "title": {"type": "string", "description": "anime title"}}, "required": []},
              anime_alert_fn, category="anime", always_on=False, tags=["anime", "alert", "notify", "episode", "track", "airing", "reminder"]),
        Skill("memory_never_remember", "Mark a topic so it NEVER gets written into your permanent memory (bootstrap facts). action: add (default), remove, list. Use when Owner says 'ye yaad mat rakhna', 'don't remember this', 'is topic ko save mat karna'. It does not delete old chat logs — it stops the topic from becoming a durable fact about him.",
              {"properties": {"action": {"type": "string", "enum": ["add", "remove", "list"], "default": "add"}, "topic": {"type": "string", "description": "word/phrase, or /regex/"}}, "required": []},
              memory_never_remember_fn, category="meta", always_on=True, tags=["memory", "forget", "privacy", "dont remember", "redact", "yaad mat rakhna"]),
        Skill("memory_backup", "Back up your own memory to the private GitHub repo right now — transcripts, the search index, and the curated bootstrap facts. Use when Owner says 'back up your memory', 'push your memory', or before anything risky on the Pi. It also runs nightly on its own at 03:32, so say if there was nothing new to save.",
              {"properties": {}, "required": []},
              memory_backup_fn, category="meta", always_on=True, tags=["memory", "backup", "push", "sync", "github", "save"]),
        Skill("zara_healthcheck", "Run a self-diagnostic: WHICH MODEL is serving your turns (named, plus a live probe that catches silent failover), Ollama/NIM reachability, token validity (Notion, GitHub), memory store, and disk. Use when something seems broken, when Owner asks if you/your integrations are working, and ALWAYS when he asks which model, LLM, or backend you are running on -- you have NO other way to know that, so never answer it from memory or from earlier in the chat. Report the model name exactly as this tool returns it.",
              {"properties": {}, "required": []},
              zara_healthcheck_fn, category="meta", always_on=True, tags=["health", "status", "diagnostics", "debug", "model", "which model", "running on", "llm", "backend", "kaunsa model"]),
        Skill("team_post", "Post a status update to the shared team board so Owner and the other agents can see what you are doing. status: started/working/done/blocked/handoff/note.",
              {"properties": {"agent": {"type": "string"}, "status": {"type": "string", "enum": ["started", "working", "done", "blocked", "handoff", "note"]}, "detail": {"type": "string"}}, "required": ["agent", "detail"]},
              team_post_fn, category="team", always_on=True, tags=["team", "board", "status", "agents"]),
        Skill("team_board", "Read the shared team board — recent status updates from Zara and the agent team (Rhea/Sia/Zoya/Nova/Myra). Use when Owner asks what the team/agents are doing.",
              {"properties": {"limit": {"type": "integer", "default": 20}}, "required": []},
              team_board_fn, category="team", always_on=True, tags=["team", "board", "status", "agents"]),

        Skill("list_skills", "List the skills the agent has. Default returns {count, always_on, long_tail, names[]} so you can answer how many or read the names cheaply. Pass verbose=true for full schemas (descriptions + parameters) when you need to pick which one to call. Optionally filter by category. ALWAYS call this when the user asks how many skills you have - the answer is in the count field.",
              {"properties": {"category": {"type": "string"}, "verbose": {"type": "boolean", "default": False}}, "required": []},
              list_skills_fn, category="meta", always_on=True, tags=["skills", "introspect", "count"]),
        Skill("search_tools", "Search the long-tail tool catalog by free-text query. Use this when the always-on tools don't cover your need.",
              {"properties": {"query": {"type": "string"}, "limit": {"type": "integer", "default": 10}}, "required": ["query"]},
              search_tools_fn, category="meta", always_on=True, tags=["skills", "search"]),
        Skill("describe_skill", "Return the full schema (name, description, parameters, required fields) for a named skill.",
              {"properties": {"name": {"type": "string"}}, "required": ["name"]},
              describe_skill_fn, category="meta", tags=["skills", "schema"]),
        Skill("reload_skill", "Hot-reload a skill from its source file. Use after editing the source with edit_file.",
              {"properties": {"name": {"type": "string"}}, "required": ["name"]},
              reload_skill_fn, category="meta", tags=["skills", "self-modify"]),
        Skill("read_file", "Read a file's content. Path is relative to cwd or absolute. `limit` caps how much is returned; `offset` skips that many characters, so a large file can be read in successive chunks.",
              {"properties": {"path": {"type": "string"}, "limit": {"type": "integer", "default": 5000}, "offset": {"type": "integer", "default": 0}}, "required": ["path"]},
              read_file_fn, category="code", always_on=True, tags=["introspect", "read"]),
        Skill("read_pdf", "Extract the text of a PDF file (resume, paper, document) as plain text. Use this for .pdf paths instead of read_file.",
              {"properties": {"path": {"type": "string"}, "limit": {"type": "integer", "default": 50000}}, "required": ["path"]},
              read_pdf_fn, category="code", tags=["introspect", "read", "pdf", "resume"]),
        Skill("repo_map", "Get a compact structural map of the codebase — every Python file with its classes, function signatures, and imports — so you know WHERE code lives before reading it. Optionally pass subdir to focus on one package (e.g. 'gateway'). Use this FIRST on an unfamiliar task instead of blind grepping.",
              {"properties": {"subdir": {"type": "string", "description": "optional package/dir to focus on, e.g. 'gateway' or 'memory_layer'"}}, "required": []},
              repo_map_fn, category="code", tags=["introspect", "navigate", "ast"]),
        Skill("reach_search", "Search a SPECIFIC platform — reddit, hackernews, github, youtube, or rss — or the open web, through one key-less interface (no API fees). Use this when Owner wants community/discussion sources a plain web search misses: Reddit threads, Hacker News discussions, GitHub repos, YouTube videos, or an RSS feed. Pass platform, or prefix the query ('reddit: rust async', 'gh: voxel engine'). Then reach_read a result URL for the full content.",
              {"properties": {"query": {"type": "string"}, "platform": {"type": "string", "enum": ["reddit", "hackernews", "github", "youtube", "rss", "web"], "description": "which channel to search; omit to auto-detect from a 'prefix:' on the query or default to web"}, "limit": {"type": "integer", "default": 5}}, "required": ["query"]},
              reach_search_fn, category="research", always_on=True, tags=["reach", "reddit", "hackernews", "github", "youtube", "rss", "search"]),
        Skill("reach_read", "Read the FULL content of one item by its URL, auto-routed to the right reader: a Reddit thread (post + top comments), a Hacker News discussion, a GitHub repo (description + README), a YouTube video (metadata + transcript), or any web page. Pair with reach_search.",
              {"properties": {"url": {"type": "string"}, "max_chars": {"type": "integer", "default": 8000}}, "required": ["url"]},
              reach_read_fn, category="research", always_on=True, tags=["reach", "reddit", "hackernews", "github", "youtube", "read", "fetch"]),
        Skill("reach_trending", "What's trending / the buzz on a topic right now — aggregates Hacker News + Reddit + Google News into one digest. Use when Owner asks what's hot, what people are talking about, or what's trending (in tech, AI, a company, anything). Omit topic for the general front-page buzz.",
              {"properties": {"topic": {"type": "string", "description": "topic to check the buzz on; omit for general trending"}, "limit": {"type": "integer", "default": 8}}, "required": []},
              reach_trending_fn, category="research", always_on=True, tags=["reach", "trending", "buzz", "hackernews", "reddit", "news"]),
        Skill("index_document", "Index a document (PDF, txt, md, code file) so Owner can ask questions about its CONTENTS later — use for documents too long to just read into context (papers, contracts, manuals, long reports). Chunks + embeds it locally. Pass the file path (download_media first if it's a Telegram attachment). After indexing, answer questions with ask_documents.",
              {"properties": {"path": {"type": "string", "description": "path to the document file"}}, "required": ["path"]},
              index_document_fn, category="research", always_on=True, tags=["rag", "documents", "pdf", "index", "ingest"]),
        Skill("ask_documents", "Answer a question using the indexed documents (local retrieval + cited synthesis). Use when Owner asks about the content of a document he indexed. Optionally pass doc_id to restrict to one document; omit to search all indexed docs.",
              {"properties": {"question": {"type": "string"}, "doc_id": {"type": "string", "description": "optional: restrict to one indexed doc"}, "k": {"type": "integer", "default": 6, "description": "how many chunks to retrieve"}}, "required": ["question"]},
              ask_documents_fn, category="research", always_on=True, tags=["rag", "documents", "ask", "qa", "retrieval"]),
        Skill("list_documents", "List the documents currently indexed for ask_documents (id, name, chunk count).",
              {"properties": {}, "required": []},
              list_documents_fn, category="research", always_on=True, tags=["rag", "documents", "list"]),
        Skill("check_email", "Summarise Owner's Gmail inbox — grouped into urgent / work / bills / other, newsletters skipped. READ-ONLY, never sends. Use when Owner asks to check email, what's in his inbox, any important mail, etc. Optional filters: unread_only (default true), since_days (default 3), from_sender, search_query.",
              {"properties": {"unread_only": {"type": "boolean", "default": True}, "since_days": {"type": "integer", "default": 3}, "limit": {"type": "integer", "default": 25}, "from_sender": {"type": "string"}, "search_query": {"type": "string"}}, "required": []},
              check_email_fn, category="email", always_on=True, tags=["gmail", "email", "inbox", "summary", "read"]),
        Skill("draft_email", "Create a Gmail DRAFT reply (NEVER sends — it lands in Gmail Drafts for Owner to review and send). Use when Owner asks to draft/reply to an email. Compose the full body yourself. Pass to, subject, body (and in_reply_to message-id if replying to a specific thread).",
              {"properties": {"to": {"type": "string", "description": "recipient email"}, "subject": {"type": "string"}, "body": {"type": "string", "description": "full email body to draft"}, "in_reply_to": {"type": "string", "description": "optional Message-ID being replied to"}}, "required": ["to", "body"]},
              draft_email_fn, category="email", always_on=True, tags=["gmail", "email", "draft", "reply", "write"]),
        Skill("set_proactive",
              "Turn unprompted / proactive messaging ON or OFF. Use it "
              "whenever Owner says to stop/start unprompted messages, "
              "check-ins, or 'proactive' ('stop messaging me on your own', "
              "'turn off proactive', 'you can ping me again'). OFF silences "
              "ALL self-initiated outreach (check-ins, self-assigned tasks, "
              "autonomy). Takes effect immediately.",
              {"properties": {"on": {"type": "boolean", "default": True, "description": "true to enable, false to disable"}}, "required": []},
              set_proactive_fn, category="settings", always_on=True,
              tags=["proactive", "settings", "toggle"]),
        Skill("portfolio_analytics", "Show analytics for Owner's portfolio site (example.com): total visits, where viewers come from (top cities/countries), platforms, and contact-form inquiries. Renders a bar-chart graph image to disk and returns its path — follow up with send_file to deliver the graph. Pass by='country' for a country breakdown (default city). Data is captured silently from the portfolio channel.",
              {"properties": {"by": {"type": "string", "description": "'city' (default) or 'country'"}}, "required": []},
              portfolio_analytics_fn, category="analytics", always_on=True, tags=["portfolio", "analytics", "graph"]),
        Skill("read_intentions", "Read your own standing intentions — the persistent goals/follow-ups you've chosen to keep in mind across time. Use it to recall what you wanted to do.",
              {"properties": {}, "required": []},
              read_intentions_fn, category="autonomy", always_on=True, tags=["autonomy", "goals", "memory"]),
        Skill("add_intention", "Record a standing intention for your future self — something worth remembering to do or follow up on later (e.g. 'check in on Owner's interview Thursday'). Kept across sessions; surfaced during your autonomy reflections.",
              {"properties": {"text": {"type": "string", "description": "the intention, one line"}}, "required": ["text"]},
              add_intention_fn, category="autonomy", always_on=True, tags=["autonomy", "goals", "memory"]),
        Skill("save_report", "Save a finished report or note to Owner's vault for him to read later, without messaging him.",
              {"properties": {"title": {"type": "string", "description": "short title"},
                              "body": {"type": "string", "description": "the report, in markdown"}},
               "required": ["title", "body"]},
              save_report_fn, category="autonomy", always_on=True, tags=["autonomy"]),
        Skill("factory_log", "Read the last lines of a factory's run log. Read-only. factory: linkedin.",
              {"properties": {"factory": {"type": "string", "description": "linkedin"}}, "required": ["factory"]},
              factory_log_fn, category="autonomy", always_on=False, tags=["autonomy"]),
        Skill("shorts_channel_report", "Per-Short stats for the bytsyz1 channel as CSV: job_id,url,posted_ts,title,views,likes,comments. Read-only, takes a few minutes.",
              {"properties": {}}, shorts_channel_report_fn, category="autonomy", always_on=False, tags=["autonomy", "shorts"]),
        Skill("add_standing_job", "Set up a job you run yourself on a schedule, on read-only tools, keeping the result in Owner's vault with no message. Use a cron schedule, or run_at for a one-off.",
              {"properties": {"name": {"type": "string", "description": "short job name"},
                              "schedule": {"type": "string", "description": "cron expression, e.g. '0 9 * * *'"},
                              "prompt": {"type": "string", "description": "what to do each run"},
                              "run_at": {"type": "string", "description": "ISO time, for a one-off job instead of a schedule"}},
               "required": ["name", "prompt"]},
              add_standing_job_fn, category="autonomy", always_on=True, tags=["autonomy", "cron"]),
        Skill("list_standing_jobs", "List your standing jobs, when each runs next and how it last went.",
              {"properties": {}}, list_standing_jobs_fn, category="autonomy", always_on=True, tags=["autonomy", "cron"]),
        Skill("standing_jobs_log", "Recent runs of your standing jobs: when, status, time taken, what failed. Use this, not read_file.",
              {"properties": {"n": {"type": "integer", "description": "how many runs (default 15)"}}},
              standing_jobs_log_fn, category="autonomy", always_on=True, tags=["autonomy", "cron"]),
        Skill("remove_standing_job", "Remove one of your standing jobs by name.",
              {"properties": {"name": {"type": "string", "description": "the job name"}}, "required": ["name"]},
              remove_standing_job_fn, category="autonomy", always_on=True, tags=["autonomy", "cron"]),
        Skill("find_dead_code", "Find top-level functions/classes that are DEFINED but never REFERENCED anywhere in the repo — candidates for deletion (codebase cleanup / self-maintenance). Returns candidates with caveats; a static pass can't see dynamic dispatch, so VERIFY before deleting. Optional subdir to scope the definitions scanned.",
              {"properties": {"subdir": {"type": "string", "description": "optional package/dir to scope, e.g. 'gateway'"}}, "required": []},
              find_dead_code_fn, category="code", tags=["analysis", "dead-code", "cleanup", "ast"]),
        Skill("code_complexity", "Rank functions by cyclomatic complexity (most branching first) so you can find the gnarliest code worth refactoring or testing harder. Optional subdir to scope; top_n caps the list (default 25).",
              {"properties": {"subdir": {"type": "string"}, "top_n": {"type": "integer", "default": 25}}, "required": []},
              code_complexity_fn, category="code", tags=["analysis", "complexity", "refactor", "ast"]),
        Skill("list_directory", "List the contents of a directory with kind and size.",
              {"properties": {"path": {"type": "string", "default": "."}}, "required": []},
              list_dir_fn, category="code", always_on=True, tags=["introspect", "list"]),
        Skill("grep", "Substring search across one file or recursively across a directory.",
              {"properties": {"path": {"type": "string"}, "pattern": {"type": "string"}, "max_results": {"type": "integer", "default": 50}}, "required": ["path", "pattern"]},
              grep_fn, category="code", always_on=True, tags=["introspect", "search"]),
        Skill("edit_file", "Replace exact text in a file. Validates Python syntax before/after, backs up, rolls back on failure. Every change is logged to the mutation audit.",
              {"properties": {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}, "summary": {"type": "string"}}, "required": ["path", "old", "new"]},
              edit_file_fn, category="code", always_on=True, tags=["self-modify", "write"]),
        Skill("write_file", "Overwrite a file with new content. Same safety net as edit_file (syntax check, backup, rollback, audit).",
              {"properties": {"path": {"type": "string"}, "content": {"type": "string"}, "summary": {"type": "string"}}, "required": ["path", "content"]},
              write_file_fn, category="code", tags=["self-modify", "write"]),
        Skill("mutation_history", "Show the recent self-modification audit log (most recent first).",
              {"properties": {"limit": {"type": "integer", "default": 20}}, "required": []},
              mutation_history_fn, category="meta", tags=["audit", "self-modify"]),
        Skill("session_stats", "Show statistics about the current conversation session.",
              {"properties": {}, "required": []},
              session_stats_fn, category="meta", tags=["debug", "session"]),
        Skill("recall_facts", "Recall facts the agent has previously stored about the current user. Pass a `query` to rank by relevance (e.g. query='what anime has Owner watched' surfaces anime facts over unrelated recent ones); without a query returns the most recent facts.",
              {"properties": {"query": {"type": "string", "description": "optional relevance query -- pass the topic you want facts about"}, "limit": {"type": "integer", "default": 20}}, "required": []},
              recall_facts_fn, category="memory", always_on=True, tags=["memory", "recall"]),
        Skill("save_fact", "Persist a fact about the current user. Key is normalized to lowercase, max 60 chars. Value max 300 chars.",
              {"properties": {"key": {"type": "string"}, "value": {"type": "string"}, "source": {"type": "string", "default": "agent"}}, "required": ["key", "value"]},
              save_fact_fn, category="memory", tags=["memory", "write"]),
        Skill("recall_markdown", "Long-tail, on-demand search of the long-form markdown memory. Returns a block of relevant past turns with date + preview + file:line citation. Use when you need extra context the auto-recall didn't surface.",
              {"properties": {"query": {"type": "string"}, "limit": {"type": "integer", "default": 5}}, "required": ["query"]},
              recall_markdown_fn, category="memory", always_on=True, tags=["memory", "recall", "long-tail", "search"]),
        Skill("create_skill", "Create a new self-evolving skill. Writes tools.py + SKILL.md to the skills directory, syntax-checks, imports, and registers it on the gateway. Function name must match the skill name. The 'tools_py' arg is the full Python source for tools.py (must define one top-level async or sync function).",
              {"properties": {
                  "name": {"type": "string", "description": "snake_case skill name"},
                  "description": {"type": "string"},
                  "parameters": {"type": "object", "description": "JSON Schema dict for the function's parameters"},
                  "tools_py": {"type": "string", "description": "Python source for tools.py"},
                  "required": {"type": "array", "items": {"type": "string"}, "description": "override required list"},
                  "category": {"type": "string", "default": "evolved"},
                  "always_on": {"type": "boolean", "default": False},
                  "tags": {"type": "array", "items": {"type": "string"}},
              }, "required": ["name", "tools_py"]},
              create_skill_fn, category="meta", always_on=True, tags=["self-modify", "evolution", "write"]),
        Skill("remove_skill", "Remove an evolved skill (the ones in ~/.agent_data/skills/). The built-in skills can't be removed.",
              {"properties": {"name": {"type": "string"}}, "required": ["name"]},
              remove_skill_fn, category="meta", tags=["self-modify", "evolution", "delete"]),
        Skill("list_evolved_skills", "List all evolved skills in the skills directory.",
              {"properties": {}, "required": []},
              list_evolved_skills_fn, category="meta", tags=["self-modify", "evolution", "list"]),
        Skill("rollback_skill", "Revert an evolved skill to its most recent backup from the mutation log. Use after a self-edit broke the skill. The skill is hot-reloaded after rollback so the registry has the old version live. Built-in skills can't be rolled back.",
              {"properties": {"name": {"type": "string", "description": "name of the evolved skill to revert"}}, "required": ["name"]},
              rollback_skill_fn, category="meta", tags=["self-modify", "evolution", "rollback", "recovery"]),
        Skill("send_sticker", "Send a Telegram sticker to the current chat. If the sticker cache is empty, returns an error string — does not hallucinate a send. Use this when the user asks for a sticker, a reaction emoji feels too thin, or a playful response calls for one. By default picks from the 'normal' pack; pass category='flirty' to pick from the flirty pack if any are configured.",
              {"properties": {"category": {"type": "string", "default": "normal", "description": "which pack to draw from: 'normal' (default) or 'flirty'"}}, "required": []},
              send_sticker_fn, category="messaging", always_on=True, tags=["telegram", "sticker", "send"]),
        Skill("speak", "Voice-on-demand: read text aloud and send it as a Telegram voice note to this chat. Use whenever Owner wants something spoken — 'say this', 'voice this', 'give me the voice for this transcript', 'read it to me', or asks for a voice/audio reply. Pass the exact text to speak (a transcript, a passage, your own reply). It synthesizes real speech (edge-tts) and sends a voice note. Long text is fine — it voices the whole thing.",
              {"properties": {"text": {"type": "string", "description": "the text/transcript to read aloud"}, "max_chars": {"type": "integer", "default": 4000, "description": "cap on characters voiced; raise for very long transcripts"}}, "required": ["text"]},
              speak_fn, category="messaging", always_on=True, tags=["telegram", "voice", "tts", "speak", "audio", "transcript"]),
        Skill("share_file", "Generate a tappable DOWNLOAD LINK for a file and return it as text. Use this to get a file to Owner when send_file can't reach him — when he's on the web/PWA, when Telegram is blocked/down, or for a file he should download to his device. The link rides the cloudflared tunnel and a tap downloads the file. Pass the file path. Refuses protected paths (memory/credentials) and expires after a couple days. Prefer send_file on Telegram normally; use share_file as the link alternative.",
              {"properties": {"path": {"type": "string", "description": "path to the file to make downloadable"}}, "required": ["path"]},
              share_file_fn, category="messaging", always_on=True, tags=["download", "link", "file", "send", "share", "pwa"]),

        Skill("run_agent", "Run a specialist sub-agent, each on the model best suited to it. Agents: 'coder'/Rhea — ANY real software task (read, fix, refactor, write, run, test); 'reasoner'/Sia — hard non-coding analysis, planning, trade-offs, 'think carefully about X'; 'researcher'/Zoya — deep web research; 'ml_intern'/Nova — papers, model cards, fine-tunes, training scripts into finetune/; 'recruiter'/Myra — scores a resume PDF against public GitHub signals into recruiter_reports/ (screening someone OR self-evaluating Owner); 'filesystem'; 'job_hunter'. Do NOT call this for quick questions, short answers, lookups (weather, time, facts, a single skill call), opinions, or 'what do you think' — handle those YOURSELF with your own skills; routing trivia to a sub-agent is wrong. Call this ONLY for genuinely HEAVY multi-step work (writing/running/debugging real code, building a feature, deep multi-source research, fine-tuning/training, screening a resume). When in doubt, don't delegate — and when you do, pass the full task for context. ASYNC: returns IMMEDIATELY with 'Started …'; the real result and files arrive in this chat as a FOLLOW-UP. Do NOT relay it, and NEVER invent a result, status, or guess at what the agent found — the response confirms only that the run STARTED. Just say the agent is on it ('Rhea's on it, I'll bring back what she finds'). If asked before the follow-up lands, say it's still running.",
              {"properties": {"agent_name": {"type": "string", "description": "snake_case agent name"}, "task": {"type": "string", "description": "the task description to pass to the agent"}, "after": {"type": "array", "items": {"type": "string"}, "description": "agents this one must WAIT for. Use when the task depends on other agents' output (e.g. 'once everyone is done, make a plan'): pass their names and this agent starts only after they finish, WITH their results included. Without it the agent runs immediately and will have nothing to work from."}}, "required": ["agent_name", "task"]},
              run_agent_fn, category="agents", always_on=True, tags=["subagent", "run", "delegate"]),

        Skill("delegate", "TEAMMATE handoff for sub-agents: run another specialist INLINE and get their result back as this tool's return value (unlike run_agent, which is background and delivers to the chat). Use when ONE PART of your current task belongs to a different specialist: 'coder'/Rhea (write+run code), 'reasoner'/Sia (hard analysis, planning), 'researcher'/Zoya (deep web research), 'recruiter'/Myra (resumes), 'ml_intern'/Nova (ML). Pass a precise, self-contained subtask with all context the teammate needs. Their full result returns to YOU - integrate it into your final answer. Max 2 hops deep; no self-delegation.",
              {"properties": {"agent_name": {"type": "string", "description": "teammate to run: coder|reasoner|researcher|recruiter|ml_intern (pet names ok)"}, "task": {"type": "string", "description": "precise self-contained subtask for the teammate"}}, "required": ["agent_name", "task"]},
              delegate_fn, category="agents", always_on=False, tags=["subagent", "team", "delegate", "inline"]),

        Skill("queue_task", "Add a task to the agent TEAM QUEUE (persistent task inbox). Use when Owner says 'queue this', 'add to the team's tasks', 'have the team do X when free', or drops several tasks at once. Unlike run_agent (starts immediately), queued tasks run ONE AT A TIME in the background — each result is delivered to this chat with a report when done, even across restarts. Pass the FULL self-contained task; optionally name the agent (coder/reasoner/researcher/recruiter/ml_intern or pet names), else it auto-routes.",
              {"properties": {"task": {"type": "string", "description": "full self-contained task for the team"}, "agent_name": {"type": "string", "description": "optional specialist: coder|reasoner|researcher|recruiter|ml_intern (pet names ok); default auto-routes"}}, "required": ["task"]},
              queue_task_fn, category="agents", always_on=True, tags=["team", "queue", "task", "inbox", "later"]),

        Skill("team_tasks", "Show the agent team's task queue: what's queued, what's running, and what finished in the last 48h with status. Use when Owner asks 'what's the team doing', 'task queue', 'team status', 'anything pending'.",
              {"properties": {}, "required": []},
              team_tasks_fn, category="agents", always_on=False, tags=["team", "queue", "status", "list"]),

        Skill("eval_skill", "Run a skill in isolation with sample arguments and return its output. Use this to test a skill's behavior before deciding to keep, promote, or roll it back. The skill is invoked synchronously; async skills are awaited. Returns the skill's output as a string (or JSON if it returned a dict/list).",
              {"properties": {
                  "name": {"type": "string", "description": "name of the skill to test"},
                  "call_args": {"type": "string", "description": "JSON-encoded args dict to pass to the skill, OR a raw string (treated as {'input': <string>}). Example: {\"query\": \"hello\"}."},
              }, "required": ["name", "call_args"]},
              eval_skill_fn, category="meta", tags=["self-modify", "evolution", "eval", "test"]),

        Skill("read_memory_file", "Read one of the agent's structured bootstrap memory files. These files hold persistent context (identity, user profile, explicit facts, projects, tool conventions, cron jobs, life history, chat patterns) and are injected into every system prompt.",
              {"properties": {
                  "file_name": {"type": "string", "description": "One of: identity.md, user.md, explicit.md, projects.md, tools.md, cronjobs.md, history.md, chats.md"},
              }, "required": ["file_name"]},
              read_memory_file_fn, category="memory", tags=["memory", "read", "bootstrap"]),

        Skill("update_memory_file", "Update one of the agent's structured bootstrap memory files. The agent uses this to remember things across sessions. Operations: 'add' appends text, 'replace' swaps old_text for new_text, 'remove' deletes the paragraph containing old_text. All writes are PII-guarded.",
              {"properties": {
                  "file_name": {"type": "string", "description": "One of: identity.md, user.md, explicit.md, projects.md, tools.md, cronjobs.md, history.md, chats.md"},
                  "operation": {"type": "string", "enum": ["add", "replace", "remove"], "description": "add | replace | remove"},
                  "old_text": {"type": "string", "description": "For replace/remove: the substring to find"},
                  "new_text": {"type": "string", "description": "For add/replace: the text to insert"},
              }, "required": ["file_name", "operation"]},
              update_memory_file_fn, category="memory", tags=["memory", "write", "bootstrap"]),

        Skill("set_sparring_mode",
              "Toggle playful debate/sparring mode for this chat. Turn it ON "
              "when the user wants to debate, argue for fun, spar, or be "
              "challenged ('let's debate', 'fight me', 'play devil's "
              "advocate', 'sparring mode'); OFF when they want you to stop. "
              "In sparring mode you take the opposing side and push back with "
              "wit. The mode persists until turned off.",
              {"properties": {
                  "on": {"type": "boolean", "default": True, "description": "true to enable, false to disable"},
              }, "required": []},
              set_sparring_mode_fn, category="persona", always_on=True,
              tags=["persona", "sparring", "debate", "mode"]),
        Skill("set_mode",
              "Pin this chat to 'chat' or 'task' mode, or 'auto'. Use when "
              "Owner says 'chat mode', 'task mode', 'stop working', 'focus "
              "up', 'just talk to me', or 'auto'. chat = conversational, "
              "light toolset; task = full toolset with the delegation "
              "guards; auto = decide per turn (the default — work-shaped "
              "turns become task by themselves, so you rarely need this).",
              {"properties": {"mode": {"type": "string",
                                       "description": "chat | task | auto"}},
               "required": ["mode"]},
              set_mode_fn, category="mode", always_on=True,
              tags=["mode", "chat", "task", "focus", "auto"]),
        Skill("set_voice_mode", "Turn voice-reply mode ON or OFF for this chat. When ON, Zara speaks her replies to text messages (sends a voice note alongside). Use when Owner says 'talk to me', 'voice mode on', 'reply with voice', or 'stop talking / just text'. Sticky per chat. (Incoming voice notes already get voice replies regardless of this toggle.)",
              {"properties": {"on": {"type": "boolean", "default": True, "description": "true to enable, false to disable"}}, "required": []},
              set_voice_mode_fn, category="persona", always_on=True,
              tags=["voice", "tts", "mode", "speak", "audio"]),
        Skill("set_stt_language", "Set the language for transcribing Owner's incoming VOICE NOTES — 'hindi', 'english', or 'auto'. Use when he says his voice notes are in Hindi, asks you to understand his Hindi, or transcription comes out as garbled English (that means Hindi audio got read by the English model — switch to 'hindi'). Sticky per chat.",
              {"properties": {"language": {"type": "string", "description": "hindi | english | auto"}}, "required": ["language"]},
              set_stt_language_fn, category="persona", always_on=True,
              tags=["voice", "stt", "hindi", "language", "transcribe"]),

        Skill("run_command",
              "Run ONE allowlisted command in the project sandbox (cwd is ALREADY "
              "the project root: use relative paths like 'ls agents', never ~/files "
              "or 'git -C') and get its exit code + stdout/stderr. "
              "Pipes between allowlisted commands work; redirects (2>/dev/null, >) do not. "
              "Count: 'ls agents/*.py | wc -l'. Largest files: 'ls -lS | head -6'. "
              "For running and testing code: e.g. 'python script.py', "
              "'pytest tests/test_x.py', 'node app.js', 'git diff', 'ls core'. "
              "Allowlisted run/test/read tools only — NO deletes, network, "
              "sudo, installs, pipes, redirects or chaining. To create/modify "
              "files use edit_file/write_file, not shell redirection.",
              {"properties": {
                  "command": {"type": "string", "description": "a single command, e.g. 'pytest tests/test_foo.py -q'"},
              }, "required": ["command"]},
              run_command_fn, category="coding", always_on=False,
              tags=["exec", "shell", "test", "coding", "sandbox"]),

        Skill("schedule_reminder",
              "Set a recurring reminder that pings the user on a schedule. "
              "You CAN do this — it works. Use it whenever the user asks to "
              "be reminded ('remind me to drink water every 15 min', 'tell me "
              "to stretch every hour', 'every morning at 8 say good morning', "
              "'remind me at 11:11 to manifest'). YOU translate the timing "
              "into 'schedule' as cron OR an @every alias: '@every 1m' (the "
              "FASTEST allowed), '@every 15m', '@every 2h', '0 8 * * *' "
              "(daily 08:00), '0 9 * * 1' (Mondays 09:00). ONE-TIME: '@in "
              "30m' / '@in 2h' / '@in 1d', or '@at 17:00' / '@at "
              "2026-06-09T17:00' — fires once, then deletes itself. The only "
              "thing you CANNOT do is finer than one minute. It then fires "
              "AUTOMATICALLY in the background — you do NOT keep a loop "
              "running or do anything further. On 'reminder set ✅' tell the "
              "user it's set, and NEVER claim you can't do reminders/timers "
              "or that you missed one. Runs until cancel_reminder.",
              {"properties": {
                  "schedule": {"type": "string", "description": "cron expression or @every alias, e.g. '@every 15m' or '0 8 * * *'"},
                  "text": {"type": "string", "description": "what to remind the user, e.g. 'drink water'"},
              }, "required": ["schedule", "text"]},
              schedule_reminder_fn, category="reminders", always_on=True,
              tags=["reminder", "cron", "schedule", "timer"]),

        Skill("list_reminders",
              "List the recurring reminders set for the current chat, with "
              "their ids and schedules. Use before cancelling so you know "
              "the reminder_id.",
              {"properties": {}, "required": []},
              list_reminders_fn, category="reminders", always_on=True,
              tags=["reminder", "list"]),

        Skill("cancel_reminder",
              "Cancel a reminder by its id (get the id from "
              "list_reminders). Use when the user says to stop a reminder.",
              {"properties": {
                  "reminder_id": {"type": "string", "description": "the reminder's short id from list_reminders"},
              }, "required": ["reminder_id"]},
              cancel_reminder_fn, category="reminders", always_on=True,
              tags=["reminder", "cancel", "stop"]),

        Skill("snooze_reminder",
              "Snooze a reminder — push its next fire forward by N minutes "
              "(default 10). Use when the user says 'snooze', 'remind me "
              "again in a bit', or 'not now'. Get the id from list_reminders.",
              {"properties": {
                  "reminder_id": {"type": "string", "description": "the reminder's short id"},
                  "minutes": {"type": "integer", "default": 10, "description": "minutes to push it forward"},
              }, "required": ["reminder_id"]},
              snooze_reminder_fn, category="reminders", always_on=True,
              tags=["reminder", "snooze", "later"]),

        Skill("schedule_agent_task",
              "Schedule a SUB-AGENT to RUN automatically on a recurring "
              "schedule and deliver its real result to this chat — use this "
              "(NOT schedule_reminder) whenever the user wants recurring "
              "WORK done, e.g. 'get Zoya to send me tech news at 10am and "
              "10pm daily', 'have Rhea run the tests every morning', 'Nova: "
              "weekly ML paper roundup'. schedule_reminder only pings static "
              "text; THIS actually runs the agent. For multiple times use a "
              "cron list, e.g. '0 10,22 * * *' = 10am & 10pm daily. For two "
              "different agents at the same time, call this once per agent. "
              "The task fires automatically from now on — you do NOT keep a "
              "loop yourself. It returns 'scheduled ✅' on success.",
              {"properties": {
                  "schedule": {"type": "string", "description": "cron expr or @every alias, e.g. '0 10,22 * * *' (10am & 10pm) or '@every 6h'"},
                  "agent": {"type": "string", "description": "which agent runs: coder/Rhea, reasoner/Sia, researcher/Zoya, recruiter/Myra, ml_intern/Nova"},
                  "task": {"type": "string", "description": "the exact task to give the agent each run, e.g. 'summarise the biggest AI/tech news from the last 12 hours'"},
              }, "required": ["schedule", "agent", "task"]},
              schedule_agent_task_fn, category="reminders", always_on=True,
              tags=["schedule", "agent", "recurring", "cron", "automation"]),

        Skill("list_scheduled_tasks",
              "List the recurring SUB-AGENT tasks set for this chat (from "
              "schedule_agent_task), with ids/agents/schedules. Use before "
              "cancelling so you know the task_id.",
              {"properties": {}, "required": []},
              list_scheduled_tasks_fn, category="reminders", always_on=True,
              tags=["schedule", "agent", "list"]),

        Skill("cancel_scheduled_task",
              "Cancel a recurring sub-agent task by its id (get the id from "
              "list_scheduled_tasks). Use when the user says to stop a "
              "scheduled agent job (e.g. 'stop the daily news').",
              {"properties": {
                  "task_id": {"type": "string", "description": "the task's short id from list_scheduled_tasks"},
              }, "required": ["task_id"]},
              cancel_scheduled_task_fn, category="reminders", always_on=True,
              tags=["schedule", "agent", "cancel", "stop"]),

        Skill("back_up_memory",
              "Back up Zara's memory to the private GitHub archive NOW and "
              "report the result. Use when Owner says 'back up my memory', "
              "'save my memory to github', 'archive my memory', or similar. "
              "Runs the same archive the nightly cron does; returns the commit "
              "or an honest failure.",
              {"properties": {}, "required": []},
              back_up_memory_fn, category="memory", always_on=True,
              tags=["backup", "memory", "archive", "github", "save"]),

        Skill("deep_research",
              "Perplexity-style DEEP research on a topic: runs several web "
              "searches across different angles, reads multiple sources, does "
              "a follow-up round to fill gaps, and returns a CITED markdown "
              "report. Use for anything needing real, current, multi-source "
              "grounding (news roundups, 'what's the latest on X', technical "
              "deep dives). Heavier/slower than a single web_search — worth it "
              "when depth matters.",
              {"properties": {
                  "topic": {"type": "string", "description": "the research topic / question"},
                  "rounds": {"type": "integer", "default": 2, "description": "search rounds (2 = one reflective follow-up; more = deeper, slower)"},
              }, "required": ["topic"]},
              deep_research_fn, category="research", always_on=False,
              tags=["research", "web", "deep", "perplexity", "sources"]),

        Skill("create_agent_skill",
              "Author a new Anthropic-style Agent Skill — a reusable SKILL.md "
              "'how-to' procedure (plain instructions, no code) that gets "
              "saved to the agent_skills/ folder and registered live. Use "
              "when the user wants to teach Zara a repeatable procedure / "
              "workflow ('make a skill for X', 'remember how to do Y'). "
              "Different from create_skill (which writes a python tool); this "
              "is a markdown instruction packet.",
              {"properties": {
                  "name": {"type": "string", "description": "short skill name, e.g. 'release-notes'"},
                  "description": {"type": "string", "description": "one-line summary used for discovery"},
                  "instructions": {"type": "string", "description": "the markdown how-to the model follows when the skill is invoked"},
              }, "required": ["name", "instructions"]},
              create_agent_skill_fn, category="agent-skill", always_on=True,
              tags=["skill", "agent-skill", "procedure", "create"]),
        Skill("job_search",
              "Find job openings matching a role/skill — e.g. 'find me Python "
              "developer jobs in Mumbai'. Searches several free job boards "
              "(Remotive, RemoteOK, Jobicy, Arbeitnow), ranks the matches "
              "with the local model, and returns a shortlist with direct "
              "apply links. The boards lean toward REMOTE/tech roles, so a "
              "location is a soft preference (remote counts), not a hard "
              "on-site filter. Use whenever Owner asks to find/search jobs or "
              "openings.",
              {"properties": {
                  "query": {"type": "string", "description": "role, title, or skill, e.g. 'python developer' or 'react'"},
                  "location": {"type": "string", "description": "optional city/region preference, e.g. 'Mumbai' or 'India'"},
                  "limit": {"type": "integer", "default": 8, "description": "how many jobs to return (max 15)"},
              }, "required": ["query"]},
              job_search_fn, category="jobs", always_on=True,
              tags=["jobs", "job-search", "career", "hiring"]),
    ])
    # ── free_api: data-driven REST skills (Open-Meteo, Jikan, trace.moe, …) ─
    # Each API is a descriptor in tools/free_api.py; build_skill() returns
    # (fn, schema) and the framework owns HTTP/timeout/error/empty handling.
    try:
        for _spec in SPECS:
            _fn, _schema = build_skill(_spec)
            skills.append(Skill(
                _spec["name"], _spec["description"], _schema, _fn,
                category=_spec.get("category", "general"),
                always_on=_spec.get("always_on", False),
                tags=_spec.get("tags", [])))
    except Exception as e:
        logger.warning("free_api: failed to register specs: %s", e)
    # ── witr: local process-ancestry CLI (subprocess-backed skill) ─────────
    # "Why is this running?" — traces who started a process/port/file.
    # tools/witr_skill.py runs the witr binary at an ABSOLUTE path (the zara
    # service PATH lacks ~/.local/bin). No sudo exposure; see module docstring.
    try:
        from tools.witr_skill import build_skill as _witr_build
        skills.append(_witr_build())
    except Exception as e:
        logger.warning("witr skill: failed to register: %s", e)
    # ── needle (local 26M-param function-calling router) ────────────
    # Only registered when NEEDLE_ROUTER_ENABLED is on. The skill wraps
    # the 8 fine-tuned category needles (in /home/user/needle/checkpoints/finetuned/).
    # gemma uses this to offload "which tool should I call?" for short,
    # well-formed queries to a fast local model.
    if NEEDLE_ROUTER_ENABLED:
        try:
            from router.needle_tools import register_needle_tools
            # Make the needle package importable
            import sys as _sys
            if NEEDLE_ROUTER_PATH not in _sys.path:
                _sys.path.insert(0, NEEDLE_ROUTER_PATH)
            # Lazy-load via the gateway's gateway.registry list
            register_needle_tools(skills)
            logger.info("needle_router: skill registered (path=%s, conf=%.2f)",
                        NEEDLE_ROUTER_PATH, NEEDLE_CONFIDENCE_THRESHOLD)
        except Exception as e:
            logger.warning("needle_router: failed to register skill: %s", e)
    return skills


# ---------------------------------------------------------------------------
# Gateway
# ---------------------------------------------------------------------------

# --- sticky per-chat mode persistence -------------------------------------
# persona_mode / girl_chat / voice_mode are set by the set_sparring_mode,
# the chat mode and set_voice_mode skills. They used to live only on the
# in-memory Session, so any restart silently reverted them and Zara read as
# "her persona changed". Conversation turns already survive a restart via
# _rehydrate_session; these three did not. Persist them alongside the agent
# data so they survive too.

_MODE_KEYS = ("persona_mode", "girl_chat", "voice_mode", "mode", "fast_mode", "active_persona",
              "reset_at")


def _session_gap_s() -> float:
    from core.config import ZARA_SESSION_GAP_HOURS
    return ZARA_SESSION_GAP_HOURS * 3600.0


def _is_owner_chat(chat_id) -> bool:
    """Owner's own chat (the first allowed id; web, CLI, Discord and the game
    all use it). The store has no per-chat column, so rolling a session over
    and the session notes are for this chat only, never Sam or a group."""
    try:
        from core.config import ALLOWED_CHAT_IDS
        return bool(ALLOWED_CHAT_IDS) and int(chat_id) == int(ALLOWED_CHAT_IDS[0])
    except Exception:
        return False


def _mode_store_path() -> str:
    import os
    try:
        from core.config import DATA_DIR
        base = DATA_DIR
    except Exception:
        base = os.path.expanduser("~/.agent_data")
    return os.path.join(base, "session_modes.json")


def _load_session_modes() -> dict:
    import json
    try:
        with open(_mode_store_path()) as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _apply_saved_modes(session) -> None:
    """Restore sticky toggles onto a freshly created Session."""
    saved = _load_session_modes().get(str(session.chat_id))
    if not isinstance(saved, dict):
        return
    was_girl_chat = getattr(session, "girl_chat", False)
    for key in _MODE_KEYS:
        if key in saved:
            try:
                setattr(session, key, saved[key])
            except Exception:
                pass
    # persona chat can be turned off from another surface, so this is a real exit.
    if was_girl_chat and not getattr(session, "girl_chat", False):
        session.drop_girl_turns()
    logger.info(f"restored sticky modes for {session.chat_id}: {saved}")


def _save_session_modes(session) -> None:
    """Write this chat's sticky toggles to disk (best-effort)."""
    import json, os
    try:
        path = _mode_store_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = _load_session_modes()
        entry = {k: getattr(session, k, None) for k in _MODE_KEYS}
        # A reset recorded by another process must survive this save.
        try:
            prev = float((data.get(str(session.chat_id)) or {}).get("reset_at") or 0.0)
            entry["reset_at"] = max(prev, float(entry.get("reset_at") or 0.0))
        except (TypeError, ValueError):
            pass
        data[str(session.chat_id)] = entry
        tmp = path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(data, fh, indent=2)
        os.replace(tmp, path)
    except Exception as e:
        logger.warning(f"could not persist sticky modes: {e}")






# 2026-11-09 (Owner): "/fast" for chat -- a quick model, same tools.
_FAST_TOGGLE_RX = re.compile(r"^/?fast(?:\s+mode)?(?:\s+(on|off))?\s*[.!]*$", re.IGNORECASE)


def _try_fast_toggle(session, text):
    m = _FAST_TOGGLE_RX.match((text or "").strip())
    if not m:
        return None
    on = (m.group(1).lower() == "on") if m.group(1) else not getattr(session, "fast_mode", False)
    session.fast_mode = on
    _save_session_modes(session)
    logger.info("fast mode %s for chat %s", "on" if on else "off", session.chat_id)
    return on


# 2026-11-09 (Owner): in persona chat he can chat with any of the girls, not only
# Zara. "/zoya", "zoya se baat", "myra aa ja", "switch to sia"; "/zara" or
# "zara wapas" goes back. Only while persona chat is on; persona off resets to Zara.
_PERSONA_NAMES = ("zara", "zoya", "myra", "sia", "nova", "rhea", "all")
_PERSONA_RX = re.compile(
    r"^(?:/|!|switch to |talk to |)(zara|zoya|myra|sia|nova|rhea|group|sab|sabko|everyone)"
    r"(?:\s+(?:se baat(?: kar(?:ni hai|na hai|ao|o)?)?|aa ?ja\w*|aa|ko bula\w*|wapas|back|"
    r"come here|on))?\s*[.!]*$", re.IGNORECASE)


def _try_persona_switch(session, text):
    _t = (text or "").strip()
    if _t.lower() in ("/all", "/everyone", "!all", "all girls", "all of you", "sab aa jao", "sab aa jaao"):   # bare "all" stays normal chat
        _t = "/group"
    m = _PERSONA_RX.match(_t)
    if not m:
        return None
    # 2026-11-09: picking a girl or the group also turns persona chat on -- it was
    # silently ignored while raw was off, so only Zara answered. /zara alone
    # leaves persona chat as it is.
    if m.group(1).lower() != "zara" and not getattr(session, "girl_chat", False):
        session.girl_chat = True
    elif not getattr(session, "girl_chat", False):
        return None
    who = m.group(1).lower()
    if who in ("group", "sab", "sabko", "everyone"):
        who = "all"
    session.active_persona = None if who == "zara" else who
    try:
        session.drop_girl_turns()   # old multi-girl turns would make her imitate the block
    except Exception:
        pass
    _save_session_modes(session)
    logger.info("persona persona -> %s for chat %s", who, session.chat_id)
    return who




class Gateway:
    def __init__(
        self,
        config: GatewayConfig,
        llm: LLMCallable,
        *,
        memory: Any = None,
        memory_store: Any = None,
        bootstrap_store: Any = None,
        write_gates: Optional[dict[int, Any]] = None,
        recall_fn: Optional[Any] = None,
    ):
        """Construct a Gateway.

        Parameters
        ----------
        config, llm, memory
            Existing — see Stage 1c.
        memory_store
            Optional :class:`memory_layer.store.Store`. When set, the
            Gateway runs recall on every user turn (injects the top
            matches into the session's ``system_extras``) and writes
            user/assistant turns after the LLM (via the write gate).
        bootstrap_store
            Optional :class:`memory_layer.bootstrap.BootstrapStore`.
            When set, its snapshot is injected into every system prompt.
        write_gates
            Optional ``{chat_id: WriteGate}``. If supplied, the
            Gateway uses the gate to decide whether to write each
            turn. If not supplied and ``memory_store`` is set, a
            per-chat gate is created on demand and stored in this
            dict by the caller.
        recall_fn
            Optional ``callable(store, user_text) -> RecallResult``.
            Defaults to :func:`memory_layer.recall.recall_for_turn`.
        """
        self.config = config
        self.llm = llm
        self.registry = SkillRegistry()
        self.mutation_log = MutationLog(config.data_dir / "mutations.jsonl")
        self.memory = memory
        self.memory_store = memory_store
        self.bootstrap_store = bootstrap_store
        self.write_gates: dict[int, Any] = write_gates if write_gates is not None else {}
        self._recall_fn = recall_fn
        if self._recall_fn is None and memory_store is not None:
            from memory_layer.recall import recall_for_turn as _default_recall
            self._recall_fn = _default_recall
        self.sessions: dict[int, Session] = {}
        # Cron: populated by start_cron(). None until then.
        self._cron_runner: Any = None
        self._cron_task: Optional[asyncio.Task] = None
        # Background sub-agent jobs (async delegation): keeps a strong
        # ref to each running task (so it isn't GC'd) and tracks what's
        # in-flight per (agent, chat) so the orchestrator firing the same
        # delegation twice in one turn doesn't spawn duplicate runs.
        self._agent_tasks: set[asyncio.Task] = set()
        self._agent_inflight: dict[tuple[str, int], float] = {}
        # finished sub-agent output, so a dependent agent spawned with
        # run_agent(after=[...]) can read what its inputs produced.
        self._agent_results: dict[tuple[str, int], str] = {}
        # Cross-cutting turn concerns, in onion order. before_* hooks run
        # top-to-bottom, after_* bottom-to-top.
        #   repair  -- annotate interrupted tool calls in rehydrated history
        #              so the model doesn't invent results for them
        #   trim    -- keep the prompt inside num_ctx OURSELVES; otherwise
        #              Ollama silently drops from the front, taking the
        #              system prompt and her earliest memory with it
        #   offload -- oversized tool results go to disk with a head/tail
        #              stub, so one fat result can't evict the conversation
        # Set ZARA_MIDDLEWARE=0 to run the loop bare (the pre-2026-07-30
        # behaviour) if one of these is ever suspected in a live problem.
        _mw = []
        if os.environ.get("ZARA_MIDDLEWARE", "1") == "1":
            try:
                from .middleware.repair import RepairMiddleware
                from .middleware.trim import TrimMiddleware
                from .middleware.offload import OffloadMiddleware
                from .middleware.norepeat import NoRepeatMiddleware
                _mw = [RepairMiddleware(),
                       NoRepeatMiddleware(),
                       TrimMiddleware(),
                       OffloadMiddleware()]
                logger.info("gateway: middleware enabled (%s)",
                            ", ".join(m.name for m in _mw))
            except Exception:
                logger.exception(
                    "gateway: middleware failed to load — running bare")
                _mw = []

        self.loop = AgentLoop(
            self.registry, llm,
            model=config.model,
            temperature=config.temperature,
            num_ctx=config.num_ctx,
            max_tool_rounds=config.max_tool_rounds,
            owner=config.owner,
            persona=config.persona,
            bootstrap_store=bootstrap_store,
            middleware=_mw,
        )
        # Register built-in skills
        for s in _builtin_skills():
            self.registry.add(s)
        # Load Anthropic-style Agent Skills (folder-based SKILL.md packets).
        try:
            from core.agent_skills import load_agent_skills
            load_agent_skills(self.registry)
        except Exception:
            logger.exception("gateway: agent_skills load failed")
        # tool-surface trim: gemma is a weak tool-caller; 65 always-on tools
        # bury the right one. Demote niche tools to on-demand (still callable
        # via search_tools) so the always-on set stays focused. Reversible:
        # ZARA_DEMOTE_TOOLS="" keeps all always-on; or override the list.
        try:
            import os as _tt_os
            # 2026-07-28: restored the original curated demote list. The
            # aggressive "keep only 10 always-on" version was added at
            # 01:12 solely to squeeze the prompt into qwen3-4b-fast's 8K
            # context; Zara runs on gemma4:31b-cloud now, which has no
            # such limit, and the cut cost her ~46 always-on tools.
            _default_demote = (
                "create_skill,eval_skill,list_evolved_skills,mutation_history,"
                "reload_skill,remove_skill,rollback_skill,describe_skill,"
                "create_agent_skill,session_stats,zara_healthcheck,"
                "code_complexity,find_dead_code,repo_map,"
                "read_page,save_to_inbox,search_pages,check_email,draft_email,"
                "commit_and_push,create_repo,publish_directory,"
                "job_search,team_board,team_post,portfolio_analytics,analyze_video,"
                "ask_documents,index_document,list_documents,reach_trending,"
                "list_scheduled_tasks,cancel_scheduled_task,snooze_reminder,"
                "set_sparring_mode,set_stt_language,set_proactive,back_up_memory"
            )
            _dm = _tt_os.environ.get("ZARA_DEMOTE_TOOLS", _default_demote)
            _n = 0
            for _nm in (x.strip() for x in _dm.split(",") if x.strip()):
                _sk = self.registry.get(_nm)
                if _sk is not None and getattr(_sk, "always_on", False):
                    _sk.always_on = False
                    _n += 1
            if _n:
                logger.info(f"tool-trim: demoted {_n} tools to on-demand")
        except Exception:
            logger.exception("tool-trim failed")
        logger.info(f"gateway initialized: {len(self.registry)} skills, model={config.model}")

    # ---- factories ----

    @classmethod
    def from_config(cls, config: Optional[GatewayConfig] = None) -> "Gateway":
        """Build with sensible defaults.  Pulls OLLAMA_URL from env if present."""
        cfg = config or GatewayConfig()
        try:
            import os
            if os.environ.get("OLLAMA_URL"):
                cfg.ollama_url = os.environ["OLLAMA_URL"].rstrip("/")
        except Exception:
            pass
        _apply_default_model(cfg)
        llm = asyncio.get_event_loop().run_until_complete(ollama_llm(cfg.ollama_url))
        return cls(cfg, llm)

    @classmethod
    async def from_config_async(cls, config: Optional[GatewayConfig] = None) -> "Gateway":
        """Async variant of from_config — for callers building the gateway
        from INSIDE a running event loop (e.g. the PWA server's aiohttp
        startup). The sync from_config uses run_until_complete, which throws
        'event loop is already running' when called mid-request; this awaits
        ``ollama_llm`` directly instead."""
        cfg = config or GatewayConfig()
        try:
            import os
            if os.environ.get("OLLAMA_URL"):
                cfg.ollama_url = os.environ["OLLAMA_URL"].rstrip("/")
        except Exception:
            pass
        _apply_default_model(cfg)
        llm = await ollama_llm(cfg.ollama_url)
        return cls(cfg, llm)

    # ---- cron ----

    async def start_cron(
        self,
        *,
        db_path: Optional[Path] = None,
        seed_defaults: bool = True,
        background: bool = True,
    ) -> Any:
        """Boot the unified cron scheduler (stage 4c).

        Builds a :class:`cron.History` + :class:`cron.Registry` +
        :class:`cron.Runner`, seeds the registry with
        :func:`cron.jobs.default_jobs` the first time (when the cron db
        has no jobs), and starts the runner.

        Parameters
        ----------
        db_path
            Where the cron sqlite lives.  Defaults to
            ``config.data_dir / "cron.db"``.
        seed_defaults
            If True and the registry is empty, load the 6 default jobs.
            Set False to run only whatever is already in the db (e.g.
            after the operator has customised the job set).
        background
            If True (default), the runner loops in a fire-and-forget
            ``asyncio.Task`` and this coroutine returns immediately.
            If False, ``await`` blocks here until :meth:`stop_cron`.

        Idempotent: a second call while already running is a no-op
        (logs a warning and returns the existing runner).
        """
        if self._cron_runner is not None:
            logger.warning("start_cron called but cron already running; ignoring")
            return self._cron_runner

        from cron import History, Registry, Runner
        from cron.jobs import default_jobs

        path = db_path or (self.config.data_dir / "cron.db")
        history = History(path)
        registry = Registry(history)

        if seed_defaults and len(registry) == 0:
            jobs = default_jobs()
            for job in jobs:
                registry.add(job)
            logger.info(f"start_cron: seeded {len(jobs)} default jobs into {path}")
        elif seed_defaults and len(registry) > 0:
            # additive: a code update may ship NEW default jobs; register
            # any whose name is missing, leave operator customisations alone
            existing = {j.name for j in registry.all()}
            fresh = [j for j in default_jobs() if j.name not in existing]
            # A stored job keeps its old timeout forever otherwise: take the
            # code default when it has been raised (autonomy 300s -> 600s).
            _dflt = {j.name: j.timeout_seconds for j in default_jobs()}
            for _j in registry.all():
                if _dflt.get(_j.name, 0) > (_j.timeout_seconds or 0):
                    _j.timeout_seconds = _dflt[_j.name]
                    registry.update(_j)
            for job in fresh:
                registry.add(job)
            if fresh:
                logger.info(
                    "start_cron: added new default job(s): "
                    + ", ".join(j.name for j in fresh))
            logger.info(
                f"start_cron: using {len(registry)} existing job(s) from {path}"
            )
        else:
            # seed_defaults=False on an empty db: leave it empty, no seeding
            logger.info(f"start_cron: seed_defaults=False and db empty, leaving registry empty")

        # Keep .memory/bootstrap/cronjobs.md honest. It is injected into Zara's
        # prompt, and hand-maintained it drifted for two months (3 invented jobs,
        # all "pending", while 12 were running) — so she answered questions about
        # her own schedule from fiction. Derived here, it cannot drift.
        # NOTE: cron.jobs.ensure_seeded looks like the natural home for this and
        # is dead code — nothing calls it. This is the live path.
        try:
            from cron.cronjobs_doc import refresh as _refresh_cronjobs_md
            _refresh_cronjobs_md(list(registry.all()), db_path=path)
        except Exception as e:  # noqa: BLE001
            logger.debug("cronjobs.md refresh skipped: %s", e)

        runner = Runner(registry, history)
        self._cron_runner = runner

        if background:
            self._cron_task = asyncio.ensure_future(self._run_cron(runner))
            logger.info("cron runner started (background task)")
            return runner

        # Foreground: block until stopped.
        await self._run_cron(runner)
        return runner

    async def _run_cron(self, runner: Any) -> None:
        """Drive the runner, swallowing CancelledError on shutdown so a
        clean stop doesn't surface as a crash."""
        try:
            await runner.start()
        except asyncio.CancelledError:
            logger.info("cron runner task cancelled")
            raise
        except Exception:
            logger.exception("cron runner crashed")

    async def stop_cron(self) -> None:
        """Stop the cron runner and cancel its background task.
        Safe to call when cron was never started."""
        if self._cron_runner is None:
            return
        try:
            await self._cron_runner.stop()
        except Exception:
            logger.exception("error stopping cron runner")
        if self._cron_task is not None:
            self._cron_task.cancel()
            try:
                await self._cron_task
            except (asyncio.CancelledError, Exception):
                pass
        self._cron_runner = None
        self._cron_task = None
        logger.info("cron stopped")

    # ---- delegation guard ----

    async def _enforce_claimed_delegation(self, result, user_text, ctx, chat_id):
        """Thin wrapper — see ``gateway.legacy_guards`` for the canonical
        implementation. The LangGraph engine calls the same module so the
        two paths cannot drift apart."""
        from .legacy_guards import enforce_claimed_delegation as _fn
        return await _fn(
            gateway=self, result=result, user_text=user_text,
            ctx=ctx, chat_id=chat_id,
        )

    async def _enforce_work_delegation(self, result, user_text, ctx, chat_id):
        """Thin wrapper — see ``gateway.legacy_guards`` for the canonical
        implementation. The LangGraph engine calls the same module so the
        two paths cannot drift apart.

        The hand-off replacement on ``result.assistant_text`` (honest lie
        suppression) lives in the shared module too.
        """
        from .legacy_guards import enforce_work_delegation as _fn
        fired = await _fn(
            gateway=self, result=result, user_text=user_text,
            ctx=ctx, chat_id=chat_id,
        )
        if fired:
            # Replace gemma's "I did it"/inline answer with an honest hand-off
            # so Owner doesn't see a false completion claim — the agent's real
            # result then lands as the follow-up.
            try:
                from agents.subagent_base import pet_name as _pet
                from gateway.legacy_guards import (
                    infer_agent_from_task as _infer,
                )
                agent = _infer(user_text) or "coder"
                result.assistant_text = (
                    f"On it — handing this to {_pet(agent)}. "
                    f"Their result lands here in a moment ⏳")
            except Exception:
                pass

    def _compose_delegation_task(self, user_text: str, chat_id) -> str:
        """A sub-agent sees ONLY its task string. A bare forwarded chat
        message ('nah let her reanalyze it') is meaningless without the
        conversation, so prepend the recent turns — the specialist then
        knows what 'it'/'her'/'this' refer to. (The guards used to fire
        with raw user_text — the 2026-07-03 'teamwork didn't work' bug.)"""
        rows = []
        try:
            live = self.sessions.get(int(chat_id)) if chat_id else None
            if live is not None:
                # The live buffer already holds only the current session, and
                # the message being delegated is its last turn: leave that out.
                for t in live.recent_turns():
                    if t.synthetic or t.girl_chat:
                        continue
                    if t.user_text == user_text and not t.assistant_text:
                        continue
                    if t.user_text:
                        rows.append({"role": "user", "content": t.user_text})
                    if t.assistant_text:
                        rows.append({"role": "assistant", "content": t.assistant_text})
                rows = rows[-8:]
            elif self.memory is not None and chat_id:
                rows = self.memory.get(int(chat_id), 8) or []
        except Exception:
            rows = []
        ctx_lines = []
        for r in rows:
            content = (r.get("content") or "").strip().replace("\n", " ")
            if content:
                ctx_lines.append(f"{r.get('role', '?')}: {content[:300]}")
        if not ctx_lines:
            return user_text
        return (
            "Owner's request (from a live chat — resolve any 'it/this/her' "
            f"references using the context below): {user_text}\n\n"
            "Recent conversation for context:\n"
            + "\n".join(ctx_lines)
            + "\n\nDo the task the request asks for, end to end, and report "
              "what you actually did/found."
        )

    # ---- session management ----

    def session_for(self, chat_id: int) -> Session:
        s = self.sessions.get(chat_id)
        if s is None:
            s = Session(chat_id)
            self._rehydrate_session(s)
            self.sessions[chat_id] = s
        # 2026-07-28: re-apply on EVERY lookup, not just on creation. Telegram,
        # Discord and the PWA are separate processes sharing this chat_id; the
        # mode setters write to disk immediately, so disk is authoritative and
        # re-reading here lets a mode set on one surface reach the others on
        # their next message instead of on their next restart.
        _apply_saved_modes(s)
        return s

    def session_for_message(self, chat_id: int) -> Session:
        """``session_for``, for a message that has just come in: first ends the
        session if Owner has been silent past the gap, then attaches the notes
        on finished sessions."""
        s = self.session_for(chat_id)
        if not _is_owner_chat(chat_id):
            s.system_extras.pop("earlier_sessions", None)
            return s
        try:
            tail, last_said = self._end_quiet_session(s)
            note = ""
            if self.memory_store is not None and not s.girl_chat:
                from memory_layer.sessions import summary_note, is_covered
                note = summary_note(self.memory_store.base_dir)
                if tail and last_said and not is_covered(self.memory_store.base_dir, last_said):
                    # No note yet (the job runs every 5 minutes, and short chats
                    # get none): carry the last exchange so a reply to it makes sense.
                    note = (note + "\n" if note else "") + (
                        "The last exchange before the gap, not yet written up: " + tail)
            if note:
                s.set_extra("earlier_sessions", note)
            else:
                s.system_extras.pop("earlier_sessions", None)
        except Exception:
            logger.exception("session rollover failed for %s", chat_id)
        return s

    def _end_quiet_session(self, session: Session) -> tuple[str, float]:
        """Empty a buffer that has gone stale and reload whatever is current,
        which includes a conversation just held on another app. Returns the
        last exchange of the session just ended and when Owner last spoke in
        it, or ("", 0.0)."""
        from memory_layer.sessions import REPLY_WINDOW_S
        turns = session.recent_turns()
        # Prompts the bot made up (Discord check-ins) are not him speaking.
        said = [t.user_ts for t in turns if t.user_text and not t.synthetic]
        last = max(said, default=0.0)
        if said and not last:
            return "", 0.0  # no timestamps to judge by
        gap = _session_gap_s()
        now = time.time()
        quiet = bool(gap) and now - last > gap
        reset = bool(session.reset_at) and last <= session.reset_at
        if turns and not quiet and not reset:
            return "", 0.0
        tail = ""
        if quiet and not reset and last:
            said_turns = [t for t in turns
                          if t.user_text and not t.synthetic and not t.girl_chat][-1:]
            if said_turns:
                t = said_turns[0]
                tail = _drop_pet_names(" / ".join(x for x in (
                    "Owner: " + " ".join(t.user_text.split())[:160],
                    "Zara: " + " ".join((t.assistant_text or "").split())[:160]
                    if t.assistant_text else "") if x))
        # note_assistant() turns (user_ts 0) that arrived by themselves since.
        after = max(last + REPLY_WINDOW_S if last else 0.0, session.reset_at or 0.0)
        notes = [t for t in turns
                 if not t.user_text and not t.user_ts and t.assistant_ts > after
                 and (not gap or now - t.assistant_ts <= gap)]
        # Check-ins the bot made up (and Zara's message in them) are not in the
        # store, and a reply to one needs it, so recent ones stay.
        floor = session.reset_at or 0.0
        carry = [t for t in turns
                 if t.synthetic and t.user_ts > floor
                 and (not gap or now - t.user_ts <= gap)]
        session.start_over()
        self._rehydrate_session(session)
        # The store also holds the same completion as a report row, which the
        # reload may already have brought back. Don't show it twice.
        loaded = [t.assistant_ts for t in session.recent_turns()
                  if not t.user_text and t.assistant_ts]
        notes = [n for n in notes
                 if not any(abs(n.assistant_ts - ts) <= 120.0 for ts in loaded)]
        session.append_turns(sorted(
            carry + notes, key=lambda t: t.user_ts or t.assistant_ts))
        return tail, last

    def new_session(self, chat_id: int) -> None:
        """/reset and "New chat": nothing said before this is loaded again, here
        or in the other processes (the time is saved with the sticky modes)."""
        s = self.session_for(chat_id)
        s.reset_at = time.time()
        _save_session_modes(s)
        self.sessions.pop(chat_id, None)

    def summarise_closed_sessions(self) -> int:
        """Notes for sessions that have finished. Called by cron off the event
        loop, hence its own store connection."""
        if self.memory_store is None:
            return 0
        from memory_layer.sessions import summarise_closed
        from memory_layer.store import Store
        floors = [float(v.get("reset_at") or 0.0)
                  for v in _load_session_modes().values() if isinstance(v, dict)]
        store = Store(base_dir=self.memory_store.base_dir)
        try:
            return summarise_closed(store, gap_s=_session_gap_s(), floors=floors)
        finally:
            store.close()

    def _rehydrate_session(self, session: Session) -> None:
        """On cold session creation (first message after a restart),
        pre-fill the conversation buffer from the recent markdown store
        so Zara continues the live thread instead of resetting to a cold
        default voice. Best-effort: any failure leaves the session empty
        (the prior behaviour). The store has no per-chat dimension, so
        this surfaces the most recent global conversation — consistent
        with how recall already injects global memory into any chat.
        """
        store = self.memory_store
        if store is None or not hasattr(store, "recent_turn_pairs"):
            return
        limit = getattr(self.config, "rehydrate_turns", 60)
        if limit <= 0:
            return
        try:
            # Widened from 2d/12 → 5d/20 so a cold session (e.g. Zara on
            # Discord/PWA after the Telegram pivot) actively carries more of
            # the recent conversation flow, not just the last couple days.
            # The buffer's deque caps at Session.max_turns (20), so this
            # fills it; deeper/older history still comes via recall.
            # Prefer the timestamped form so agent_loop can mark stale turns;
            # fall back to pairs for stores that predate it.
            # 2026-10-02: only apply the normal-mode roleplay scrub when the
            # chat is NOT in persona chat. The scrub deliberately excludes
            # intimate-register turns (it exists so a bare "hi" in normal mode
            # doesn't continue roleplay) — but in persona chat that continuity is
            # the whole point, so scrubbing there would silently strip the
            # user's own roleplay thread out of context. Read the persisted
            # sticky modes from disk: _apply_saved_modes() runs AFTER this
            # call, so session.girl_chat is not yet restored at this point.
            _saved = _load_session_modes().get(str(session.chat_id)) or {}
            scrub_roleplay = not bool(_saved.get("girl_chat", False))
            if hasattr(store, "recent_turn_triples"):
                pairs = store.recent_turn_triples(max_days=10, limit=limit,
                                                  max_chars=400,
                                                  scrub_roleplay=scrub_roleplay)
                # Only the session still going on: nothing from before a long
                # silence, or from before a /reset.
                from memory_layer.sessions import live_rows, drop_untrusted
                try:
                    pairs = drop_untrusted(store, pairs)
                except Exception:
                    pass   # keep what was loaded rather than load nothing
                pairs = live_rows(pairs, now=time.time(), gap_s=_session_gap_s(),
                                  floor=float(_saved.get("reset_at") or 0.0))
            else:
                pairs = store.recent_turn_pairs(max_days=10, limit=limit, max_chars=400)  # 2026-07-28: widened so the window reaches past the qwen3-4b day
            if pairs:
                n = session.rehydrate(pairs)
                logger.info(
                    f"rehydrated session {session.chat_id} with {n} turn(s) "
                    f"from store")
        except Exception as e:
            logger.warning(f"session rehydrate failed for {session.chat_id}: {e}")

    # ---- public entry points ----

    async def _run_turn_langgraph(
        self, session: Session, text: str, *, ctx: CallContext,
        suppress_delegation: bool = False,
    ) -> TurnResult:
        """Route a turn through the LangGraph engine."""
        if getattr(self, "_langgraph_gateway", None) is None:
            from daren import ZaraLangGraphGateway
            self._langgraph_gateway = ZaraLangGraphGateway(self)
        raw = await self._langgraph_gateway.run_turn(
            session, text, ctx=ctx,
            suppress_delegation=suppress_delegation,
        )
        # The adapter returns a dict; turn it into the legacy TurnResult shape.
        return TurnResult(
            assistant_text=raw.get("assistant_text", ""),
            tool_calls=raw.get("tool_calls", []),
            rounds=raw.get("rounds", 1),
            duration_ms=raw.get("duration_ms", 0),
            errors=raw.get("errors", []),
        )

    def _log_langgraph_shadow_diff(
        self,
        chat_id: int,
        legacy: TurnResult,
        langgraph: TurnResult,
    ) -> None:
        """Log / assert differences between the legacy and LangGraph engines.

        When ``ZARA_LANGGRAPH_PARITY_GATE=1`` is set, a divergence (text,
        rounds, or tool count) raises ``RuntimeError`` so shadow mode
        blocks promotion to ``ZARA_LANGGRAPH_PRIMARY=1``. The flag is
        off by default — shadow mode logs warnings only and is the
        recommended way to run daren in production while still
        surfacing parity drift.
        """
        import os
        parity_gate = os.environ.get("ZARA_LANGGRAPH_PARITY_GATE", "0") == "1"
        try:
            same_text = legacy.assistant_text.strip() == langgraph.assistant_text.strip()
            same_rounds = legacy.rounds == langgraph.rounds
            same_tools = len(legacy.tool_calls) == len(langgraph.tool_calls)
            if same_text and same_rounds and same_tools:
                logger.info("langgraph shadow parity OK chat=%s rounds=%s tools=%s",
                            chat_id, legacy.rounds, len(legacy.tool_calls))
                return
            diff_summary = (
                f"chat={chat_id} text_same={same_text} rounds_same={same_rounds} "
                f"tools_same={same_tools} legacy_rounds={legacy.rounds} "
                f"langgraph_rounds={langgraph.rounds} "
                f"legacy_tools={len(legacy.tool_calls)} "
                f"langgraph_tools={len(langgraph.tool_calls)}"
            )
            logger.warning("langgraph shadow diff %s", diff_summary)
            if not same_text:
                logger.warning("legacy text: %r", legacy.assistant_text[:300])
                logger.warning("langgraph text: %r", langgraph.assistant_text[:300])
            if parity_gate:
                raise RuntimeError(
                    f"ZARA_LANGGRAPH_PARITY_GATE: daren diverged from legacy ({diff_summary})"
                )
        except RuntimeError:
            raise
        except Exception as e:
            logger.warning("failed to log langgraph shadow diff: %s", e)

    def _apply_memory_correction(self, text: str) -> None:
        """Retract a stored fact Owner just denied, and remember that we did.

        The retraction is surfaced (not silent) by main_v2 appending a short
        note to the reply: a memory that quietly rewrites itself is harder to
        trust than one that never forgets, and Owner needs to see that the
        correction actually landed this time.
        """
        bs = getattr(self, "bootstrap_store", None)
        if bs is None or not text:
            return
        import datetime as _dt
        from memory_layer.corrections import apply_correction
        rep = apply_correction(
            text, bs, today=_dt.datetime.now().strftime("%Y-%m-%d"))
        if rep:
            self._last_memory_correction = rep
            logger.info("memory correction applied: %s", rep["retracted"])

    async def _gate_a_bounce(self, session, text, result, ctx, chat_id):
        """Gate A bounce-re-run (spec §4). If the turn was a verifiable
        question she answered with ZERO ok tool calls AND a strip-worthy
        claim in the reply ("154 skills" / "31°" with no tool), re-run
        the turn ONCE with a "you must call a tool" nudge. The bad turn
        is REPLACED in the session deque (no duplicate user turn) and the
        memory write that follows stores the GOOD reply exactly once.
        Bounce cap = 1. Returns the result to ship (bounced, or the
        original on any failure). Kill switches ZARA_RECEIPT_GATE=0 /
        ZARA_RECEIPT_BOUNCE=0."""
        try:
            import os as _os_b
            if (_os_b.environ.get("ZARA_RECEIPT_GATE", "1") == "0"
                    or _os_b.environ.get("ZARA_RECEIPT_BOUNCE", "1") == "0"):
                return result
            from core import receipt_gates as _rg
            if not _rg.gate_a_bounce_should_fire(
                    text, result.assistant_text, result.tool_calls):
                return result
            _bad_idx = len(session._turns) - 1
            _nudge = (
                "You just answered a factual question without calling "
                "ANY tool. Re-answer it — and you MUST call the relevant "
                "tool or skill first to get real, current data. Do NOT "
                "answer from memory or guess.")
            try:
                _bounced = await self.loop.run_turn(
                    session, text, ctx=ctx, nudge=_nudge)
                # run_turn appended the bounce turn; drop the bad one
                # (now second-to-last) so the deque keeps a single turn.
                if len(session._turns) >= 2 and _bad_idx >= 0:
                    del session._turns[-2]
                logger.info(
                    "Gate A bounce (chat %s): tools %d -> %d",
                    chat_id, len(result.tool_calls or []),
                    len(_bounced.tool_calls or []))
                return _bounced
            except Exception as _be:
                logger.warning(
                    "Gate A bounce re-run failed: %s — keeping original "
                    "(Gate B will strip)", _be)
                # run_turn may have appended a partial bounce turn; drop
                # it so the deque keeps the original (bad) turn.
                if len(session._turns) > _bad_idx + 1:
                    session._turns.pop()
                return result
        except Exception as _e:
            logger.debug("Gate A bounce skipped: %s", _e)
            return result

    async def _group_fill(self, session, text, result):
        """2026-11-09 (Owner): in group chat (/all) ALL the girls answer,
        not two or three. The model often stops early, so ask once more for
        only the girls it left out and add their lines to the reply."""
        try:
            from core import group_chat as _rg
            if (result is not None and getattr(session, "girl_chat", False)
                    and not _rg.is_group(session)):
                # one voice only (Zara or the picked girl): never a multi-girl block
                _pp = _rg.split_group_reply(getattr(result, "assistant_text", "") or "")
                if len({w for w, _ in _pp}) >= 3:   # a real multi-girl block, not a quote
                    _want = _rg.solo_girl(session) or "zara"
                    result.assistant_text = next((b for w, b in _pp if w == _want), _pp[0][1])
                return result
            if result is None or not _rg.is_group(session):
                return result
            reply = (getattr(result, "assistant_text", "") or "").strip()
            if not reply:
                return result
            parts = _rg.split_group_reply(reply) or [("zara", reply)]
            missing = _rg.missing_girls(parts)
            if not missing:
                return result
            from gateway.agent_loop import LLMRequest, _GIRL_PERSONAS
            owner = getattr(self.loop, "owner", "Owner")
            system = ("" + "\n\n" + _GIRL_PERSONAS["all"]).replace("{owner}", owner)
            names = ", ".join(g.title() for g in missing)
            ask = (f"{owner} just said to the group:\n{text}\n\n"
                   f"Already answered:\n{_rg.join_group_reply(parts)}\n\n"
                   f"Now write ONLY the replies of {names}, in that order: one or two "
                   "short lines each, each starting with her name and a colon. React "
                   "to him and to what the others said. Nobody else, nothing else.")
            resp = await self.loop.llm(LLMRequest(
                model=self.loop._model_for(session),
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": ask}],
                options={"temperature": 0.9, "num_ctx": getattr(self.loop, "num_ctx", 8192)},
            ))
            add, seen = [], set()
            for who, body in _rg.split_group_reply(getattr(resp, "content", "") or ""):
                if who in missing and who not in seen:
                    seen.add(who)
                    add.append((who, body))
            if not add:
                logger.warning("persona group: fill-in returned none of %s", names)
                return result
            result.assistant_text = _rg.join_group_reply(parts + add)
            turn = session.last_turn()
            if turn is not None and (turn.assistant_text or "").strip() == reply:
                turn.assistant_text = result.assistant_text
            logger.info("persona group: added %s (model skipped them)",
                        ", ".join(w for w, _ in add))
        except Exception as e:  # noqa: BLE001
            logger.warning("persona group fill-in failed: %s", e)
        return result

    async def handle_user_message(
        self, chat_id: int, text: str, *, status_q: Optional[asyncio.Queue] = None,
        message_id: Optional[int] = None, suppress_delegation: bool = False,
        on_token=None,
    ) -> TurnResult:
        """Main entry: a user said something.  Return the agent's reply
        and metadata.

        Side effects when ``memory_store`` is set:

        - Before the LLM: run recall on ``text`` and inject the
          prompt block into ``session.system_extras["memory_recall"]``.
          Bounded by the recall timeout. Failures are swallowed.
        - Before the LLM: if there's a pending PII write for this
          chat, ``write_gates[chat_id].resolve(text)`` may consume
          the user's reply (y/n) and write the held turn.
        - After the LLM: ``write_gates[chat_id].offer(text, reply)``
          writes the turn (or holds it for approval). The PII
          approval message is NOT shown to the user here — the
          caller (main_v2's handler) is expected to surface it via
          ``session.system_extras["memory_pending_pii"]`` which the
          caller can check after ``handle_user_message`` returns.

        ``status_q``: optional ``asyncio.Queue`` that the agent loop
        will push tool-progress strings into (e.g. ``"reading
        CLAUDE.md..."`` / ``"read 4kb"``).  The UI layer drains it
        to show live progress.  If ``None``, the loop skips the
        pushes (used in tests).
        """
        turn_started = time.time()
        session = self.session_for_message(chat_id)
        # ---- heal_gate: a bare y/n on a pending zara-healer ask ----
        # Consumed BEFORE the turn begins: no memory write, no history
        # entry, no model call. The healer (its own service) picks up the
        # approval on its next cycle and pages the outcome. Same bargain
        # as the write gates: only a BARE reply is consumed; anything
        # longer reaches Zara as a normal message.
        try:
            from .heal_gate import consume_reply, default_asks_path
            _heal = consume_reply(default_asks_path(), text)
        except Exception:
            logger.exception("heal_gate check failed")
            _heal = None
        if _heal == "approved":
            return TurnResult(assistant_text=(
                "theek hai, Rhea patch pe laga diya. result mil jayega 👍"))
        if _heal == "declined":
            return TurnResult(assistant_text=(
                "ok, skip. kuch nahi chhua."))
        try:
            _fast = _try_fast_toggle(session, text)
        except Exception:
            logger.exception("fast toggle failed")
            _fast = None
        if _fast is not None:
            return TurnResult(assistant_text=(
                "fast mode on ⚡ quick replies, same tools. /fast again to turn it off."
                if _fast else "fast mode off, normal model back."))
        try:
            _girl = _try_persona_switch(session, text)
        except Exception:
            logger.exception("persona persona switch failed")
            _girl = None
        if _girl is not None:
            return TurnResult(assistant_text=(
                "Zara wapas aa gayi 😏" if _girl == "zara" else
                "Group chat on 💬 Zara, Zoya, Myra, Sia, Nova aur Rhea sab yahin hain. "
                "Har message pe sab bolengi; kisi ka naam lo to wo pehle bolegi. /zara se wapas." if _girl == "all" else
                f"{_girl.title()} here 😘 bol na, kya chal raha hai?"))


        # Owner denying a stored fact retracts it HERE, before the prompt is
        # built -- so the false fact is gone from this very turn rather than
        # the next one. Otherwise the model answers a correction while still
        # looking at the thing it is being corrected about, which is how
        # "a chat message" ended with the a hobby fact intact
        # and re-asserted (2026-08-07). Best-effort: memory is never allowed
        # to break a turn.
        self._last_memory_correction = None
        try:
            if not getattr(session, "girl_chat", False):   # persona chat is roleplay, never a correction
                self._apply_memory_correction(text)
        except Exception:
            logger.exception("memory correction guard failed")
        try:   # 2026-12-16: debug log of what this turn can see (photo/persona carry-over hunt)
            _tt = session.recent_turns()[-6:]
            logger.info("turn-ctx chat=%s private=%s persona=%s turns=%d seen=%s now=%r", chat_id,
                        getattr(session, "girl_chat", False), getattr(session, "active_persona", None),
                        len(session.recent_turns()),
                        [("R" if t.girl_chat else "N") + (":photo" if "sent a photo" in (t.user_text or "").lower()
                                                    or "sent you a photo" in (t.user_text or "").lower() else "") for t in _tt],
                        "photo" if "photo" in (text or "")[:60].lower() else "-")   # flags only, never chat text
        except Exception:
            pass
        ctx = CallContext(
            gateway=self, session=session, chat_id=chat_id,
            status_queue=status_q, message_id=message_id,
        )
        # girl_chat is sticky per-chat. When on, the user has asked that
        # the exchange not touch local memory in any form (markdown,
        # FTS5, semantic vectors, bootstrap recall), AND that prior
        # personal context not be pulled into the prompt for this turn.
        # We honour both at the gateway layer — neither requires any
        # cooperation from the orchestrator model.
        girl_chat = bool(getattr(session, "girl_chat", False))

        # ---- conversation mode for THIS turn ----
        # chat  -> small tool block (see Registry.CHAT_MODE_SKILLS), guards off
        # task  -> full always-on set + the delegation guards
        # A work-shaped turn flips to task for this turn only; an explicit
        # set_mode pin wins. Media-analysis turns (suppress_delegation) stay
        # in chat: the injected frame description is full of work-ish words
        # and used to drag the whole turn into a delegation (the Myra bug).
        turn_mode = "chat" if suppress_delegation else _classify_turn_mode(text, session)
        session.active_mode = turn_mode
        if turn_mode == "task":
            logger.info("turn mode: task (chat %s)", chat_id)

        # Phase 9: auto-skill discovery. If the user says something that
        # looks like a missing-capability request, write a proposal stub.
        # Best-effort; throttled by the upgrade layer's cooldown so the
        # same phrase doesn't spam proposals.
        try:
            from daren.upgrades.discover import maybe_propose
            maybe_propose(text)
        except Exception as e:
            logger.debug("discover hook failed: %s", e)

        # ---- write_gate: resolve any previous pending PII turn ----
        # The pre/post-engine policy layer is owned by ``gateway.legacy_guards``
        # so the LangGraph engine can hit the same code path.
        from .legacy_guards import (
            pre_engine, apply_async_guards,
        )
        pre_engine(
            chat_id=chat_id,
            text=text,
            session=session,
            write_gates=self.write_gates,
            memory_store=self.memory_store,
            recall_fn=self._recall_fn,
        )
        # Stash ollama_url on the session for legacy_guards to find (recall
        # needs it but only gets a session reference).
        try:
            session._owner_config = self.config
        except Exception:
            pass

        from core.config import ZARA_LANGGRAPH_PRIMARY, ZARA_LANGGRAPH_SHADOW
        # Exactly ONE engine answers a turn. Both variables are pre-bound so
        # an import failure inside the try (the daren package is missing on
        # the Pi — only `Daren` is exported since the 2026-08-03 rewrite)
        # can't UnboundLocalError into the cryptic `'NoneType' object has no
        # attribute 'rounds'` crash this whole block exists to prevent.
        #
        # Order matters. c6faa9b ran the legacy loop UNCONDITIONALLY and
        # then tried langgraph on top, which meant every PRIMARY=1 turn
        # executed both engines' tool calls: duplicate file sends, duplicate
        # memory writes, double latency and double tokens. It only looked
        # harmless because `daren` isn't installed here, so langgraph dies
        # at import before it ever reaches an LLM call. Run one engine,
        # fall back only when it actually failed.
        langgraph_result = None
        legacy_result = None

        async def _run_langgraph():
            nonlocal langgraph_result
            try:
                langgraph_result = await self._run_turn_langgraph(
                    session, text, ctx=ctx,
                    suppress_delegation=suppress_delegation,
                )
            except Exception as e:
                logger.exception(
                    "langgraph engine failed for chat=%s: %s", chat_id, e)

        if ZARA_LANGGRAPH_SHADOW:
            # Shadow mode deliberately runs both so their outputs can be
            # diffed. That double-executes tool side effects by design —
            # it is an experiment mode, not something to leave on.
            legacy_result = await self.loop.run_turn(session, text, ctx=ctx, on_token=on_token)
            await _run_langgraph()
            if langgraph_result is not None:
                self._log_langgraph_shadow_diff(chat_id, legacy_result, langgraph_result)
            result = legacy_result
        elif ZARA_LANGGRAPH_PRIMARY:
            await _run_langgraph()
            if langgraph_result is not None:
                result = langgraph_result
            else:
                # langgraph threw or returned nothing. Re-run on legacy so
                # the turn still gets answered. If langgraph managed to fire
                # some tools before dying, those side effects may repeat —
                # unavoidable in a fallback, and far rarer than the
                # every-single-turn duplication this replaced.
                logger.warning(
                    "langgraph produced no result for chat=%s — falling "
                    "back to the legacy loop", chat_id)
                legacy_result = await self.loop.run_turn(session, text, ctx=ctx, on_token=on_token)
                result = legacy_result
        else:
            legacy_result = await self.loop.run_turn(session, text, ctx=ctx, on_token=on_token)
            result = legacy_result

        if result is None:
            # Last-resort safety: never let a None result leak past
            # `handle_user_message`. Only fires when the engine that ran
            # returned None outright. Synthesize an honest TurnResult so
            # the user gets a "sorry, internal error" reply instead of a
            # silence that looks like the bot ignored them.
            logger.error(
                "handle_user_message: no engine produced a result for "
                "chat=%s — synthesizing error reply", chat_id,
            )
            from gateway.agent_loop import TurnResult as _AR
            result = _AR(
                assistant_text=("Sorry — internal engine fault (no result "
                                "from either engine). Try again in a "
                                "moment."),
                tool_calls=[],
                rounds=0,
                duration_ms=0,
                errors=["no_engine_result"],
            )

        result = await self._group_fill(session, text, result)
        result = await self._gate_a_bounce(session, text, result, ctx, chat_id)
        # ---- delegation + memory + write-gate guards ----
        # suppress_delegation: the caller injected a SYNTHETIC prompt
        # (e.g. a video/photo frame-by-frame analysis). The guard scans
        # the whole prompt with _infer_agent_from_task, so words in the
        # visual description ("screen", "interview", "candidate") would
        # mis-route the turn to a specialist. Media analysis must stay
        # with Zara.
        #
        # girl_chat = "just talk to me" — skip delegation + memory-enforce
        # + write-gate (already skipped in pre_engine).
        # A /reset that landed while this turn ran: it must not be stored, or
        # the next session reloads the very exchange he reset away from.
        try:
            _reset_mid = (
                self.sessions.get(chat_id) is not session
                or float((_load_session_modes().get(str(chat_id)) or {})
                         .get("reset_at") or 0.0) >= turn_started)
        except Exception:
            _reset_mid = False
        try:
            await apply_async_guards(
                gateway=self,
                session=session,
                chat_id=chat_id,
                text=text,
                result=result,
                # Chat turns are conversation, so the delegation guards stay
                # out: they exist to stop her doing/faking WORK, and firing
                # them on banter is how casual lines got force-delegated to a
                # sub-agent. A work-shaped turn is already classified as
                # task above, so real work still gets guarded.
                suppress_delegation=suppress_delegation or turn_mode == "chat",
                ctx=ctx,
            )
        except Exception as e:
            logger.exception(f"post-engine guards failed for {chat_id}: {e}")

        if girl_chat:
            # Cheap breadcrumb in the log so operator can see the
            # volume of dropped persona turns without the content.
            logger.info(
                f"turn chat={chat_id} girl_chat=on "
                f"rounds={result.rounds} dur={result.duration_ms}ms "
                f"memory=skipped"
            )

        logger.info(
            f"turn chat={chat_id} rounds={result.rounds} "
            f"tools={len(result.tool_calls)} dur={result.duration_ms}ms"
        )
        # Outcome bus (zara-healer step 1). Same facts as the line above,
        # machine-readable. `work_shaped` is a bool computed from `text`;
        # the message itself never reaches the bus.
        try:
            from gateway.outcomes import emit as _emit_outcome, work_shaped as _ws
            _emit_outcome(
                "turn_done",
                chat_id=chat_id,
                rounds=result.rounds,
                tools=len(result.tool_calls or []),
                chars=len(result.assistant_text or ""),
                dur_ms=result.duration_ms,
                errors=len(result.errors or []),
                work_shaped=_ws(text),
            )
        except Exception:                                      # noqa: BLE001
            pass
        return result

    # ---- shutdown ----

    async def shutdown(self):
        # Drain sessions — anything in turn_facts should be persisted
        for s in self.sessions.values():
            for f in s.drain_facts():
                if self.memory is not None:
                    try:
                        self.memory.upsert_fact(
                            s.chat_id, f["key"], f["value"], f.get("source", "turn"),
                        )
                    except Exception:
                        logger.exception("failed to persist turn fact")
        self.sessions.clear()
        logger.info("gateway shut down")

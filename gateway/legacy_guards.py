"""Shared policy-layer guards used by both the legacy AgentLoop and the
LangGraph engine.

Anything in here is observable behaviour; the live bot depends on it.
Owning one copy here means the LangGraph cutover cannot silently drop a
guard when the day comes that ``ZARA_LANGGRAPH_PRIMARY=1`` ships.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Iterable, Optional

from memory_layer.scaffold import (
    _REPLY_WRAPPER_RX,
    _strip_media_preamble,
    extract_user_message,
)

logger = logging.getLogger(__name__)


# canonical (kept in sync with subagent_base._AGENT_ALIASES).
DELEGATABLE_AGENTS = {
    "rhea": "coder", "coder": "coder",
    "sia": "reasoner", "reasoner": "reasoner",
    "myra": "recruiter", "recruiter": "recruiter",
    "zoya": "researcher", "researcher": "researcher",
    "nova": "ml_intern", "ml_intern": "ml_intern", "ml intern": "ml_intern",
}

# Phrases that mean "an agent is handling this" — gemma narrating a
# hand-off. Paired with a named agent, this signals a delegation she
# should have made with run_agent.
DELEGATION_CLAIM_RX = re.compile(
    r"\b(on it|i'?ve asked|i'?ll (?:bring|have|get|ask|let|loop|look|dig|check|figure|work)|"
    r"bring(?:ing)? back|working on (?:it|this)|delegat|handed (?:it|this|that)|is on it|"
    r"she'?s on|he'?s on|they'?re on|running (?:it|now)|get back to you|look into (?:it|this|that)|"
    r"dig(?:ging)? into|figure (?:it|this|that) out|look at (?:it|this|that)|"
    r"as soon as (?:she|he|they|it)|let me (?:get|have|put|loop|look|dig|check|figure|work|take))\b",
    re.IGNORECASE,
)

# Task-shape → specialist routing, used when gemma claims a hand-off but
# names NO agent ("I'll look into it"). Keyword signals are deliberately
# conservative and ordered by priority below.
AGENT_TASK_SIGNALS = {
    "recruiter": (
        "resume", "cv", "candidate", "applicant", "interview", "hire", "hiring",
        "screen", "shortlist", "job description",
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

# Builder tools = gemma DOING deliverable work itself instead of routing
# it to a specialist.
BUILDER_TOOLS = {
    "write_file", "edit_file", "run_command",
    "create_skill", "create_tool", "remove_skill",
}

# Tighter "this is a real work request" cue.
WORK_REQUEST_RX = re.compile(
    r"\b(write|build|create|implement|code|program|fix|debug|refactor|"
    r"optimi[sz]e|design|architect|analy[sz]e|review|research|look up|"
    r"find out|investigate|fine[- ]?tune|finetune|train|screen|evaluate|"
    r"benchmark|profile|migrate|generate|script|"
    r"should i|should we|trade[- ]?offs?|pros and cons|recommend)",
    re.IGNORECASE,
)

#: Diagnostic questions carry no work VERB — "why does the morning briefing
#: fire twice?" has none of the words above — but they are exactly the turns
#: that need the coder and its repo_map. Answered inline she wandered through
#: 20 read_file calls and produced nothing (2026-08-05).
DIAGNOSTIC_RX = re.compile(
    r"\b(why (is|are|does|did|do|was|were)|what'?s wrong|whats wrong|"
    r"how come|not working|does ?n'?t work|is ?n'?t working|broken|"
    r"failing|keeps? (failing|crashing|breaking)|traceback|stack ?trace)\b",
    re.IGNORECASE,
)

#: An explicit "you do it" from Owner. BOTH delegation guards stand down on
#: this, and it outranks every other signal including a builder tool.
#:
#: Needed because WORK_REQUEST_RX's very first alternative is "write", so
#: "write it yourself" MATCHED the delegate-to-the-coder cue — the trigger
#: word was also the escape phrase, and the instruction could not be obeyed.
#: Observed twice in a row, 2026-08-18 04:44 and 04:45: Owner asked her to
#: write it herself and got "On it — handing this to Rhea" both times.
#:
#: Standing down is the safe direction: the worst case is that she answers
#: inline, which is what was asked for.
SELF_DIRECTIVE_RX = re.compile(
    r"\b(your\s?self|ur\s?self|"
    r"you (?:do|write|make|build|handle|answer|fix) (?:it|this|that)|"
    r"do(?:n'?t| not) delegate|no delegation|without delegating|"
    r"do(?:n'?t| not) (?:hand|pass) (?:it|this|that) (?:off|on|over|to)|"
    r"khud\s?(?:se\s?)?(?:karo|kar|karna|likho|likh|likhna|banao|bana)|"
    r"tum\s?khud|tu\s?khud|khudse)\b",
    re.IGNORECASE,
)

#: "What is the CURRENT state of X?" -- the question class that must never be
#: answered from training data. English + Hinglish, because the live misses
#: were "what is the latest episode" and "when did it come out".
#:
#: Deliberately about RECENCY, not about topics: it asks when/what-now, so a
#: factual question with a stable answer ("who wrote Bleach") does not match
#: and does not pay for a search.
RECENCY_RX = re.compile(
    r"\b(latest|newest|most recent|currently|right now|so far|"
    r"up to date|as of now|this (?:week|month|year)|"
    r"today'?s?|new(?:est)? (?:episode|chapter|version|release)|"
    r"kab (?:aa?ya|aayega|release|nikla)|kaunsa|konsa|kaun sa|"
    r"abhi tak|ab tak|naya|nayi|latest wala)\b",
    re.IGNORECASE,
)

#: Only fires on a question ABOUT something that moves. Paired with
#: RECENCY_RX so "i want a new laptop" (a want, not a lookup) is ignored.
#: How many result pages the recency guard actually reads. Two is enough to
#: cross-check a date and cheap enough for a chat turn.
_RECENCY_FETCH_N = 2

_RECENCY_URL_RX = re.compile(r"https?://[^\s)\]\"'>]+")

RECENCY_SUBJECT_RX = re.compile(
    r"\b(episode|ep|chapter|ch|season|cour|volume|release|update|version|"
    r"news|score|price|rate|weather|match|patch|model|launch|trailer|"
    r"anime|manga|manhwa|movie|film|series)\b",
    re.IGNORECASE,
)


#: The structured text-reply wrapper and the media-preamble stripper now live
#: in memory_layer/scaffold.py — imported at the top of this module, because
#: the memory store needs the same split and memory_layer must not import
#: gateway. Re-exported under their original names so the delegation guards
#: (and tests/test_guard_wrapper_and_self.py) are unchanged.


# Tools that mean "this turn scheduled work for later" — neither guard
# should fire an immediate run on top of one of these.
HANDLED_TOOLS = {
    "schedule_agent_task", "schedule_reminder",
    "cancel_scheduled_task", "cancel_reminder",
    "list_scheduled_tasks", "list_reminders", "snooze_reminder",
}


def infer_agent_from_task(text: str) -> Optional[str]:
    """Best-effort specialist pick from the user's task text."""
    low = text.lower()
    best, best_score = None, 0
    for agent, signals in AGENT_TASK_SIGNALS.items():
        score = sum(1 for s in signals if s in low)
        if score > best_score:
            best, best_score = agent, score
    return best


def _tool_names(tool_calls: Iterable[Any]) -> set:
    out: set = set()
    for tc in tool_calls or []:
        nm = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", None)
        if nm:
            out.add(nm)
    return out


def pre_engine(
    *,
    chat_id: int,
    text: str,
    session: Any,
    skip_memory: bool,
    write_gates: dict,
    memory_store: Any,
    recall_fn: Any,
) -> None:
    """Side effects BEFORE the engine runs.

    - Resolves any pending PII write-gate for this chat (consumes a y/n reply)
    - Injects recent reaction preferences into the session
    - Injects the recall prompt block (skipped when skip_memory)
    All failures are swallowed with a debug/exception log.
    """
    if (memory_store is not None and not skip_memory
            and chat_id in write_gates):
        try:
            write_gates[chat_id].resolve(text)
        except Exception as e:
            logger.exception(f"write_gate.resolve failed for {chat_id}: {e}")

    if not skip_memory:
        try:
            from core.reactions import recent_reaction_prefs
            prefs = recent_reaction_prefs(limit=8)
            if prefs and hasattr(session, "set_extra"):
                session.set_extra(
                    "owner_reaction_signals",
                    "Recent things Owner reacted to (his taste — let it "
                    "subtly inform your tone/choices, don't mention it "
                    "unless relevant):\n" + prefs)
        except Exception as e:
            logger.debug(f"reaction prefs inject failed: {e}")

    if (memory_store is not None and recall_fn is not None
            and not skip_memory):
        try:
            _url = getattr(getattr(session, "_owner_config", None),
                           "ollama_url", None)
            try:
                rr = recall_fn(memory_store, text, ollama_url=_url,
                               chat_id=chat_id)
            except TypeError:
                # An injected recall_fn (tests, or an older signature) that
                # does not know about chat_id. Facts need it; recall does
                # not, so degrade rather than lose the whole recall block.
                rr = recall_fn(memory_store, text, ollama_url=_url)
            _apply_recall(session, rr, chat_id)
        except Exception as e:
            logger.exception(f"recall failed for {chat_id}: {e}")


def _recall_ledger(session: Any):
    """The per-chat record of which memories were already served.

    Held on the Session, which lives as long as the process: cooling then
    survives across turns but not across a restart — and across a restart the
    conversation buffer is empty, so re-serving is right there anyway.
    """
    try:
        ledger = getattr(session, "recall_ledger", None)
        if ledger is not None:
            return ledger
        from memory_layer.assembly import RecallLedger
        ledger = RecallLedger()
        session.recall_ledger = ledger
        return ledger
    except Exception:
        # A session that cannot hold the ledger (a stub in a test, a frozen
        # dataclass) still gets an un-deduped block rather than no block.
        return None


def _apply_recall(session: Any, rr: Any, chat_id: int) -> None:
    """Decide what a recall result becomes in the prompt.

    Two paths:
      - ``ZARA_ASSEMBLY`` off (the default): the block recall rendered,
        verbatim — the behaviour of every turn before 2026-09-21.
      - on: reassembled with a character budget, per-category quotas and
        cross-turn cooling (``memory_layer.assembly``).

    One behaviour belongs to both: the block is CLEARED when there is nothing
    to show. The old ``if rr.prompt_block`` guard only ever set it, so a turn
    that recalled nothing kept serving the previous turn's memory word for
    word — and cooling could never have worked on top of a block that never
    clears.
    """
    try:
        block = rr.prompt_block or ""
    except Exception:
        block = ""

    if _assembly_on():
        try:
            from memory_layer.assembly import assemble_recall
            ledger = _recall_ledger(session)
            assembled = assemble_recall(
                rr, ledger=ledger,
                num_ctx=getattr(getattr(session, "_owner_config", None),
                                "num_ctx", None))
            if assembled is None:
                # Nothing for the assembler to work with: an injected
                # recall_fn from before the candidate fields, or the
                # ZARA_MAG_FUSION=0 rollback. Keep what recall rendered.
                pass
            else:
                if ledger is not None:
                    ledger.commit(assembled)
                block = assembled.block
                logger.info("recall assembled (chat %s): %s",
                            chat_id, assembled.summary())
        except Exception as e:
            # Assembly must never cost a turn its memory.
            logger.exception(f"assembly failed for {chat_id}: {e}")

    if not hasattr(session, "set_extra"):
        return
    if block:
        session.set_extra("memory_recall", block)
        return
    try:
        session.system_extras.pop("memory_recall", None)
    except Exception:
        try:
            session.set_extra("memory_recall", "")
        except Exception:
            pass


def _assembly_on() -> bool:
    try:
        from memory_layer.assembly import enabled
        return enabled()
    except Exception:
        return False


async def enforce_claimed_delegation(
    *,
    gateway: Any,
    result: Any,
    user_text: str,
    ctx: Any,
    chat_id: int,
) -> bool:
    """If gemma's reply CLAIMS a named sub-agent is handling the task
    but it never actually called run_agent this turn, fire the delegation
    now. Returns True if it fired."""
    if not chat_id:
        return False
    tool_calls = getattr(result, "tool_calls", None) or []
    tool_names = _tool_names(tool_calls)
    if "run_agent" in tool_names:
        return False
    if tool_names & HANDLED_TOOLS:
        return False

    # She must not sneak the hand-off back in by narrating one, either.
    if SELF_DIRECTIVE_RX.search(extract_user_message(user_text or "")):
        logger.info(
            f"delegation guard: standing down, Owner asked her to do it "
            f"herself for chat {chat_id}")
        return False

    text = getattr(result, "assistant_text", "") or ""
    low = text.lower()
    if not DELEGATION_CLAIM_RX.search(low):
        return False

    agent = None
    for token, canonical in DELEGATABLE_AGENTS.items():
        if re.search(r"\b" + re.escape(token) + r"\b", low):
            agent = canonical
            break
    inferred = False
    if agent is None:
        agent = infer_agent_from_task(user_text)
        inferred = agent is not None
    if agent is None:
        return False

    skill = gateway.registry.get("run_agent")
    if skill is None:
        return False
    task = gateway._compose_delegation_task(user_text, chat_id)
    logger.info(
        f"delegation guard: gemma claimed a hand-off "
        f"({'inferred' if inferred else 'named'} '{agent}') without "
        f"calling run_agent — firing it now for chat {chat_id}")
    await skill.call({"agent_name": agent, "task": task}, ctx=ctx)
    return True


async def enforce_work_delegation(
    *,
    gateway: Any,
    result: Any,
    user_text: str,
    ctx: Any,
    chat_id: int,
) -> bool:
    """Owner's rule: gemma must not DO deliverable work itself, only route it.

    Fires when (a) no run_agent this turn AND (b) gemma used a builder tool
    OR the message was a work request. On fire, rewrites
    ``result.assistant_text`` to an honest hand-off so Owner doesn't see a
    false "Done, I did it" claim.
    """
    if not chat_id:
        return False
    tool_calls = getattr(result, "tool_calls", None) or []
    tool_names = _tool_names(tool_calls)
    if "run_agent" in tool_names:
        return False
    if tool_names & HANDLED_TOOLS:
        return False
    # Two ways this is "real work she should have routed":
    #   (a) she used a builder tool herself, or
    #   (b) the message was a work request she answered inline.
    #
    # (b) was documented in the docstring above and in CLAUDE.md, but the
    # code only ever checked (a) — WORK_REQUEST_RX sat defined and unused
    # after the legacy_guards refactor. So an ANALYSIS or DEBUG question
    # ("why does the morning briefing fire twice?") never routed: she
    # answered it herself, badly. Measured 2026-08-05 — she spent all 20
    # rounds on read_file and returned nothing, while the coder (which has
    # repo_map, the tool built for exactly this) was never asked.
    did_build = bool(tool_names & BUILDER_TOOLS)
    # Scan ONLY what Owner typed. Everything we inject around it — the
    # reply wrapper, the media preambles — is our own prose and is full of
    # work verbs; matching it delegated on trivial acks. See
    # extract_user_message.
    scan_txt = extract_user_message(user_text or "")
    # An explicit "write it yourself" outranks every other signal, builder
    # tool included: he asked her to do it herself, so let her.
    if SELF_DIRECTIVE_RX.search(scan_txt):
        logger.info(
            f"work-delegation guard: standing down, Owner asked her to do "
            f"it herself ({scan_txt[:60]!r}) for chat {chat_id}")
        return False
    work_shaped = bool(WORK_REQUEST_RX.search(scan_txt)
                       or DIAGNOSTIC_RX.search(scan_txt))
    if not (did_build or work_shaped):
        return False
    # 2026-11-10: a small job she ALREADY finished with tool evidence is not
    # handed off. "latest git commit subject?" was answered correctly in one
    # command, then replaced by "handing this to Zoya" and re-done by an agent.
    # Stand down when the turn was short, its last tool call succeeded, no
    # builder call failed, and there is a real answer. Big or failed work
    # still routes to the specialist.
    try:
        _last_ok = bool(tool_calls) and tool_calls[-1].get("status") == "ok"
        # a builder call that failed but was then retried successfully is fine:
        # only the LAST call of each builder tool has to have worked
        _last_by = {c.get("name"): c.get("status") for c in tool_calls
                    if c.get("name") in BUILDER_TOOLS}
        _build_failed = any(st != "ok" for st in _last_by.values())
        if (_last_ok and not _build_failed and len(tool_calls) <= 6
                and len((getattr(result, "assistant_text", "") or "").strip()) >= 2):
            logger.info(f"work-delegation guard: standing down, she finished it "
                        f"herself in {len(tool_calls)} call(s) for chat {chat_id}")
            return False
    except Exception:  # noqa: BLE001
        pass
    # Infer from the extracted text too: the preamble's own words skewed
    # routing ("analyze" in the file-reply preamble is why 04:46 went to
    # the reasoner rather than anywhere sensible).
    agent = infer_agent_from_task(scan_txt) or infer_agent_from_task(user_text) or "coder"
    skill = gateway.registry.get("run_agent")
    if skill is None:
        return False
    task = gateway._compose_delegation_task(user_text, chat_id)
    _why = ("used a builder tool itself" if did_build
            else "answered a work request inline")
    logger.info(
        f"work-delegation guard: orchestrator {_why} "
        f"instead of delegating — routing to '{agent}' for chat {chat_id}")
    await skill.call({"agent_name": agent, "task": task}, ctx=ctx)
    # Lie suppression: replace the false "I did it" with an honest hand-off.
    try:
        from agents.subagent_base import pet_name as _pet
        if hasattr(result, "assistant_text"):
            result.assistant_text = (
                f"On it — handing this to {_pet(agent)}. "
                f"Their result lands here in a moment ⏳")
    except Exception:
        pass
    return True


def _recency_citation(urls: list) -> str:
    """A one-line receipt for a re-answered turn.

    The guard's synthesis is not reliable enough to stand unattributed --
    three prompt versions gave three different answers on the same sources,
    which mix per-cour and overall episode numbering. Showing the page it
    read turns a silent wrong answer into a checkable one.

    Appended in code rather than requested in the prompt: asking the model
    to cite is asking the same component that got the fact wrong.
    """
    if not urls:
        return ""
    try:
        from urllib.parse import urlparse
        hosts = []
        for u in urls[:2]:
            h = (urlparse(u).netloc or "").replace("www.", "")
            if h and h not in hosts:
                hosts.append(h)
        if not hosts:
            return ""
        return "\n\n_(abhi " + " + ".join(hosts) + " se dekha)_"
    except Exception:                                          # noqa: BLE001
        return ""


async def enforce_recency(
    *,
    gateway: Any,
    result: Any,
    user_text: str,
    ctx: Any,
    chat_id: int,
) -> bool:
    """A "what's the latest X" answered with ZERO tools is not an answer.

    Searches, then re-answers from the result. Returns True if it fired.

    Narrow on purpose -- it only fires when NOTHING ran this turn. If she
    used any tool at all she was doing something, and second-guessing that
    would throw away real work.
    """
    if not chat_id:
        return False
    if _tool_names(getattr(result, "tool_calls", None) or []):
        return False                      # she used tools; leave her alone

    scan = extract_user_message(user_text or "")
    if not (RECENCY_RX.search(scan) and RECENCY_SUBJECT_RX.search(scan)):
        return False

    skill = gateway.registry.get("web_search")
    if skill is None:
        return False

    try:
        found = await skill.call({"query": scan, "max_results": 5}, ctx=ctx)
    except Exception as e:                                     # noqa: BLE001
        logger.warning("recency guard: web_search failed (%s: %s)",
                       type(e).__name__, e)
        return False
    found = (str(found) if found is not None else "").strip()
    if not found or found.startswith("[error]"):
        logger.warning("recency guard: no usable results (query %d chars)", len(scan))
        return False

    logger.info("recency guard: a %d-char query was answered with 0 tools — searched and "
                "re-answering for chat %s", len(scan), chat_id)

    # Snippets are not enough. web_search returns title + source + CRAWL
    # date and almost no body, and answering from that produced air dates a
    # week off -- the model read "GamesRadar schedule (17 Aug)" as an air
    # date when it was an indexing date. Read the actual pages.
    bodies = []
    read_urls: list[str] = []
    for url in _RECENCY_URL_RX.findall(found)[:_RECENCY_FETCH_N]:
        fetch = gateway.registry.get("web_fetch")
        if fetch is None:
            break
        try:
            page = await fetch.call({"url": url}, ctx=ctx)
        except Exception as e:                                 # noqa: BLE001
            logger.debug("recency guard: fetch failed for %s (%s)", url, e)
            continue
        page = (str(page) if page is not None else "").strip()
        if page and not page.startswith("[error]"):
            bodies.append("SOURCE " + url + "\n" + page[:2500])
            read_urls.append(url)
    if bodies:
        found = found + "\n\nPAGE CONTENT:\n" + "\n\n".join(bodies)
    else:
        logger.info("recency guard: no page body fetched — answering from "
                    "snippets only, which is less reliable")

    llm = getattr(getattr(gateway, "loop", None), "llm", None)
    old = getattr(result, "assistant_text", "") or ""
    if llm is None:
        # No model to rewrite with: append the facts rather than silently
        # leaving the stale answer standing.
        if hasattr(result, "assistant_text"):
            result.assistant_text = (
                old + "\n\n— ruko, ye abhi search kiya —\n" + found[:1200])
        return True

    try:
        from .agent_loop import LLMRequest
        import datetime as _dt
        _today = _dt.datetime.now().strftime("%A, %d %B %Y")
        prompt = (
            "TODAY IS " + _today + ".\n\n"
            "Owner asked: " + scan + "\n\n"
            "You answered this from memory, without searching, and your "
            "training data is out of date. Here is what is actually on the "
            "web right now:\n\n" + found[:9000] + "\n\n"
            "Answer using ONLY the above. Rules:\n"
            "- A date AFTER today means it has NOT happened yet. Never call "
            "that the latest.\n"
            "- The latest is the most recent thing dated ON or BEFORE "
            "today.\n"
            "- Prefer dates stated in the PAGE CONTENT. A date next to a "
            "search result is when the crawler saw the page, NOT when the "
            "thing happened — do not read it as an air/release date.\n"
            "- Sources mix numbering schemes (per-cour vs overall count). "
            "Say which one you mean and give the date, so it is "
            "unambiguous.\n"
            "- A release date on or before today means it IS out. Do "
            "not hedge that you cannot confirm it happened just "
            "because no page says so afterwards — a passed release "
            "date is the answer, unless a source says it slipped.\n"
            "- If the sources do not clearly say, tell him you could not "
            "confirm it. Do NOT guess.\n"
            "Same voice as always — casual Hinglish, short. Do NOT mention "
            "that you searched again or that you were wrong."
        )
        resp = await llm(LLMRequest(
            model=getattr(gateway.config, "model", "") or "",
            messages=[{"role": "user", "content": prompt}]))
        fixed = (getattr(resp, "content", "") or "").strip()
    except Exception as e:                                     # noqa: BLE001
        logger.warning("recency guard: re-answer failed (%s: %s)",
                       type(e).__name__, e)
        fixed = ""

    if fixed and hasattr(result, "assistant_text"):
        result.assistant_text = fixed + _recency_citation(read_urls)
    elif hasattr(result, "assistant_text"):
        result.assistant_text = (
            old + "\n\n— ruko, ye abhi search kiya —\n" + found[:1200])
    return True


def enforce_memory_intent(
    *,
    chat_id: int,
    text: str,
    result: Any,
    bootstrap_store: Any,
    ollama_url: str,
    model: str,
) -> Optional[str]:
    """If the user gave a clear remember/forget instruction but no memory
    tool fired, force the write. Mirrors the delegation guards."""
    if bootstrap_store is None:
        return None
    tool_calls = getattr(result, "tool_calls", None) or []
    try:
        from memory_layer import memory_enforce as _me
        intent = _me.detect_memory_intent(text)
        if intent and not _me.already_handled(tool_calls):
            cls = (lambda b: _me.classify_quiet(b, ollama_url, model)) \
                if intent.op == "remember" else None
            outcome = _me.apply(intent, bootstrap_store, classify=cls)
            logger.info(f"memory-enforce chat={chat_id} {outcome}")
            return outcome
    except Exception as e:
        logger.exception(f"memory-enforce failed for {chat_id}: {e}")
    return None


def offer_memory_write(
    *,
    chat_id: int,
    user_text: str,
    assistant_text: str,
    skip_memory: bool,
    write_gates: dict,
    memory_store: Any,
    session: Any,
) -> Optional[str]:
    """Write-gate offer. Skipped when skip_memory is set. Returns any PII-approval
    message that the caller should surface to the chat."""
    if memory_store is None or skip_memory:
        return None
    try:
        if chat_id not in write_gates:
            from memory_layer.write_gate import WriteGate
            write_gates[chat_id] = WriteGate(memory_store, chat_id)
        blocked, msg = write_gates[chat_id].offer(user_text, assistant_text)
        if blocked and hasattr(session, "set_extra"):
            session.set_extra("memory_pending_pii", msg)
            return msg
    except Exception as e:
        logger.exception(f"write_gate.offer failed for {chat_id}: {e}")
    return None


def apply_guards(
    *,
    gateway: Any,
    session: Any,
    chat_id: int,
    text: str,
    result: Any,
    skip_memory: bool,
    suppress_delegation: bool = False,
) -> dict:
    """Synchronous wrapper around everything we know how to do without I/O.

    Returns a small report that the caller can log/observe.

    Note: the delegation guards require an async context (CallContext).
    Use ``apply_async_guards`` for those — `apply_guards` handles the
    entirely-synchronous part: memory-enforce + write-gate offer.
    """
    report: dict = {}
    if not skip_memory and (bootstrap_store := getattr(gateway, "bootstrap_store", None)):
        outcome = enforce_memory_intent(
            chat_id=chat_id, text=text, result=result,
            bootstrap_store=bootstrap_store,
            ollama_url=getattr(gateway.config, "ollama_url", ""),
            model=getattr(gateway.config, "model", ""),
        )
        if outcome:
            report["memory_enforce"] = outcome

    pending = offer_memory_write(
        chat_id=chat_id,
        user_text=text,
        assistant_text=getattr(result, "assistant_text", "") or "",
        skip_memory=skip_memory,
        write_gates=getattr(gateway, "write_gates", {}),
        memory_store=getattr(gateway, "memory_store", None),
        session=session,
    )
    if pending:
        report["pii_pending"] = True
    return report


async def apply_async_guards(
    *,
    gateway: Any,
    session: Any,
    chat_id: int,
    text: str,
    result: Any,
    skip_memory: bool,
    suppress_delegation: bool = False,
    ctx: Any = None,
) -> dict:
    """Async wrapper: runs delegation guards + memory-enforce + write-gate.

    Returns a small report that the caller can log/observe.
    """
    report: dict = {}
    if ctx is None:
        ctx = getattr(gateway, "loop", None)

    if not skip_memory and not suppress_delegation:
        # Import lazily so unit tests of just-enforce-helpers don't need
        # the full gateway.
        try:
            claimed = await enforce_claimed_delegation(
                gateway=gateway, result=result, user_text=text,
                ctx=ctx, chat_id=chat_id,
            )
            if claimed:
                report["delegation_fired"] = "claim"
            else:
                from .legacy_guards import enforce_work_delegation
                did_work = await enforce_work_delegation(
                    gateway=gateway, result=result, user_text=text,
                    ctx=ctx, chat_id=chat_id,
                )
                if did_work:
                    report["delegation_fired"] = "work"
        except Exception as e:
            logger.exception(f"delegation guard wrapper failed: {e}")

    # After delegation: if that fired, the reply is already an honest
    # hand-off and there is nothing stale to correct.
    if not skip_memory and not report.get("delegation_fired"):
        try:
            if await enforce_recency(
                gateway=gateway, result=result, user_text=text,
                ctx=ctx, chat_id=chat_id,
            ):
                report["recency_fired"] = True
        except Exception as e:
            logger.exception(f"recency guard wrapper failed: {e}")

    if not skip_memory and (bootstrap_store := getattr(gateway, "bootstrap_store", None)):
        try:
            outcome = enforce_memory_intent(
                chat_id=chat_id, text=text, result=result,
                bootstrap_store=bootstrap_store,
                ollama_url=getattr(gateway.config, "ollama_url", ""),
                model=getattr(gateway.config, "model", ""),
            )
            if outcome:
                report["memory_enforce"] = outcome
        except Exception as e:
            logger.exception(f"memory-enforce wrapper failed: {e}")

    try:
        pending = offer_memory_write(
            chat_id=chat_id,
            user_text=text,
            assistant_text=getattr(result, "assistant_text", "") or "",
            skip_memory=skip_memory,
            write_gates=getattr(gateway, "write_gates", {}),
            memory_store=getattr(gateway, "memory_store", None),
            session=session,
        )
        if pending:
            report["pii_pending"] = True
    except Exception as e:
        logger.exception(f"write_gate wrapper failed: {e}")

    return report

"""memory_layer/consolidation.py — sleep/dream memory consolidation.
# Row 4 C-boot: consolidator remove + facts decay

Runs during quiet hours (the "dream" cycle) to:

  1. Read the last N days of per-day markdown.
  2. Extract durable facts using a small local LLM.
  3. Propose updates to bootstrap files (explicit.md, projects.md, chats.md).
  4. Apply updates through BootstrapStore (which runs PII guard).
  5. Log changes to the audit log.

The consolidation is intentionally lightweight: it uses a small model
(qwen2.5:0.5b) and caps the number of days scanned so it finishes in a
few seconds on a phone CPU.
"""
from __future__ import annotations

import json
import logging
import re
import time
from typing import Optional
from urllib.parse import urljoin
from urllib.request import Request, urlopen

from .bootstrap import BootstrapStore, BOOTSTRAP_FILES

# The ONLY files the nightly dream cycle may write, and — not coincidentally —
# the exact set it is shown the current contents of. These must stay the same
# tuple: showing the extractor a file is what lets it skip what is already
# recorded and emit `replace` instead of a contradicting `add`. A target it
# cannot see can only be blind-appended to.
#
# BOOTSTRAP_FILES is wider (it also has tools.md, chats.md, identity.md,
# cronjobs.md) and is right for the store; it was wrong here. tools.md is
# operational documentation and the largest single chunk of her prompt,
# cronjobs.md is now generated, and identity.md is not the dream cycle's to
# rewrite.
_CONSOLIDATION_TARGETS = ("user.md", "explicit.md", "projects.md", "history.md")
from .store import Store


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------

def consolidate(
    store: Store,
    bootstrap: BootstrapStore,
    *,
    ollama_url: str,
    model: str | None = None,
    days_back: int = 3,
    # 2026-07-30: was 200, which covered roughly the first fifth of a busy day
    # (the daily logs run 40KB+). Consolidation was extracting 0-1 facts a night
    # because most of the day never reached the model.
    max_lines_per_day: int = 800,
    timeout_seconds: float = 60.0,
    memory=None,  # Row 4 C: optional ConversationMemory for the facts decay sweep
) -> dict:
    """Run one consolidation pass.

    Returns a summary dict with keys:
        ``duration_ms``, ``days_scanned``, ``facts_extracted``,
        ``updates_applied``, ``updates_blocked``.

    Any exception is swallowed and returned as ``error`` in the dict.
    """
    t0 = time.perf_counter()
    if model is None:
        # Default to the main chat model.  The old default
        # (qwen2.5:0.5b) was never installed, so fact extraction
        # silently returned [] on every dream cycle.  These transcripts
        # already go to the chat model during normal conversation, so
        # this adds no new data exposure.
        #
        # 2026-10-03: but the main chat model is a REASONING model, and
        # fact extraction is a strict emit-JSON-only task. On a reasoning
        # model the token budget is spent inside the reasoning trace and
        # `content` comes back EMPTY -> 0 facts, silently, every night.
        # Prefer a non-reasoning model for this job (same reasoning as the
        # note in job_pipeline.llm_rerank, which uses MODEL and hits the
        # same wall). gemma4:31b is verified live on the shim and is the
        # designated non-reasoning emitter.
        try:
            from core.config import CONSOLIDATION_MODEL as _cm
            model = _cm
        except Exception:
            try:
                from core.config import MODEL as _chat_model
                model = _chat_model
            except Exception:
                model = "qwen2.5:0.5b"
    try:
        return _consolidate_unsafe(
            store, bootstrap,
            ollama_url=ollama_url,
            model=model,
            days_back=days_back,
            max_lines_per_day=max_lines_per_day,
            timeout_seconds=timeout_seconds,
            t0=t0,
            memory=memory,
        )
    except Exception as e:
        logger.exception("consolidation failed")
        return {
            "duration_ms": int((time.perf_counter() - t0) * 1000),
            "error": str(e),
            "days_scanned": 0,
            "facts_extracted": 0,
            "updates_applied": 0,
            "updates_blocked": 0,
        }


# ---------------------------------------------------------------------------
# internals
# ---------------------------------------------------------------------------

def _consolidate_unsafe(
    store: Store,
    bootstrap: BootstrapStore,
    *,
    ollama_url: str,
    model: str,
    days_back: int,
    max_lines_per_day: int,
    timeout_seconds: float,
    t0: float,
    memory=None,
) -> dict:
    # 1. gather recent days
    days = list(store.iter_days(descending=True))[:days_back]
    if not days:
        return {
            "duration_ms": int((time.perf_counter() - t0) * 1000),
            "days_scanned": 0,
            "facts_extracted": 0,
            "updates_applied": 0,
            "updates_blocked": 0,
        }

    # Topics he has told us never to turn into permanent facts. Applied at the
    # line level so the extractor never sees them — you cannot un-extract a
    # fact, and widening the reading window (2026-07-30) made everything he
    # ever mentioned in passing fair game.
    try:
        from memory_layer.redact import (
            load_patterns, filter_lines, is_redacted)
        _redact = load_patterns(store.base_dir)
    except Exception as e:  # noqa: BLE001
        logger.debug("consolidation: redact unavailable: %s", e)
        _redact, filter_lines, is_redacted = [], None, None
    _dropped = 0

    # 2. build a condensed transcript (only user + assistant lines, truncated)
    transcript_parts = []
    for day in days:
        text = store.read_day(day)
        lines = text.splitlines()
        # Label every line with who said it. This used to keep the blockquoted
        # lines and DROP the "## HH:MM:SS — user/assistant" headings, so the
        # extractor received an undifferentiated stream of quotes with no way
        # to tell Owner's words from Zara's -- and duly attributed hers to him.
        #
        # 2026-08-07: the only two times "a sports team" ever appeared in 62 days of
        # transcripts were Zara's own turns of phrase ("cool skills to add to
        # my a sports team"). explicit.md ended up asserting "Owner supports
        # a sports team", which then sat in every system prompt as fact. Zero
        # mentions of football anywhere in the history.
        #
        # Zara's lines are kept, because dropping them loses the context that
        # makes his answers legible ("do you like X?" / "yeah"). They are just
        # no longer anonymous.
        content_lines = _label_speakers(lines)
        if _redact and filter_lines is not None:
            content_lines, _d = filter_lines(content_lines, _redact)
            _dropped += _d
        if len(content_lines) > max_lines_per_day:
            # Keep the TAIL, not the head. The head of a day log is morning
            # small talk; the substance — what he decided, built, or told her —
            # lands later. Truncating from the front threw away the half worth
            # remembering.
            content_lines = content_lines[-max_lines_per_day:]
        if content_lines:
            transcript_parts.append(f"--- {day} ---\n" + "\n".join(content_lines))
    transcript = "\n\n".join(transcript_parts)

    if not transcript.strip():
        return {
            "duration_ms": int((time.perf_counter() - t0) * 1000),
            "days_scanned": len(days),
            "facts_extracted": 0,
            "updates_applied": 0,
            "updates_blocked": 0,
        }

    # 3. ask the small model to extract facts
    facts = _extract_facts(transcript, bootstrap, ollama_url=ollama_url,
                           model=model, timeout=timeout_seconds)

    # Backstop: a fact the model paraphrased out of nearby context can still
    # name a redacted topic even though the source line was withheld. Weaker
    # than the line filter (a paraphrase may share no keyword), which is why
    # the line filter is the primary defence and this only catches leakage.
    if _redact and is_redacted is not None:
        before = len(facts)
        facts = [f for f in facts
                 if not is_redacted(f"{f.get('text', '')} {f.get('old_text', '')}",
                                    _redact)]
        if len(facts) != before:
            logger.info("redact: blocked %d extracted fact(s)",
                        before - len(facts))

    # 4. apply facts to bootstrap files
    applied = 0
    blocked = 0
    for fact in facts:
        target = fact.get("file", "explicit.md")
        # _CONSOLIDATION_TARGETS, not BOOTSTRAP_FILES. The wider set let the
        # nightly job write tools.md and chats.md — files the extractor is
        # never shown, so those writes were blind appends with no dedup and no
        # supersede: exactly the bug fixed for the other four on 2026-07-29,
        # still live here because nothing had exercised those targets.
        # tools.md is operational documentation and the biggest single chunk
        # of her prompt; the dream cycle has no business editing it.
        if target not in _CONSOLIDATION_TARGETS:
            target = "explicit.md"
        operation = fact.get("operation", "add")
        old_text = fact.get("old_text", "")
        text = fact.get("text", "").strip()
        # Row 4 C-boot: retire a stale/superseded fact the transcript shows is
        # no longer true (a resolved transient like 'recently busy', a
        # superseded dated value). old_text is the existing line -- a close
        # paraphrase is fine, D1's fuzzy remove finds it. text is empty.
        if operation == "remove":
            if not old_text:
                blocked += 1
                continue
            ok = bootstrap.update_file(target, "remove", old_text, "")
            if ok:
                applied += 1
            else:
                blocked += 1
            continue
        if not text:
            continue
        # Date what the dream cycle writes. "Owner was busy this week" sat undated in user.md reading as present tense forever.
        if operation == "add" and "as of " not in text.lower():
            import datetime as _d
            text = f"{text} (as of {_d.date.today().isoformat()})"
        # Provenance. A fact about Owner should be traceable to a line OWNER
        # said; when it isn't, say so in the file itself rather than letting
        # it pass as established. "a chat message" survived for weeks
        # because nothing recorded where it came from, and the only way to
        # catch it was to go digging through 62 days of transcripts by hand.
        #
        # Marked, not dropped: a fact can legitimately come from several lines
        # at once, or from something he said before the transcripts begin, and
        # silently discarding those would trade one kind of wrong for another.
        if operation == "add" and target == "explicit.md":
            src = _best_source_line(text, transcript)
            text = f"{text} {src}" if src else f"{text} [UNVERIFIED: no line from Owner supports this]"
        ok = bootstrap.update_file(target, operation, old_text, text)
        if ok:
            applied += 1
        else:
            blocked += 1

    # Row 4 C: retire stale auto-extracted facts from memory.db. Runs once
    # per day (decay_facts is idempotent via a meta sentinel); never touches
    # user-saved (agent/manual) facts.
    decayed = {"pruned": 0}
    if memory is not None:
        try:
            decayed = memory.decay_facts()
        except Exception as e:  # noqa: BLE001
            logger.warning("consolidation: fact decay failed: %s", e)
            decayed = {"pruned": 0, "error": str(e)}
    return {
        "duration_ms": int((time.perf_counter() - t0) * 1000),
        "days_scanned": len(days),
        "facts_extracted": len(facts),
        "updates_applied": applied,
        "updates_blocked": blocked,
        "facts_decayed": decayed.get("pruned", 0),
        # Visible on purpose: a silently-active filter is how you end up
        # wondering why she never remembers something.
        "lines_redacted": _dropped,
    }


_ROLE_HEADING_RX = re.compile(r"^##\s+\d{1,2}:\d{2}:\d{2}\s*[—\-]\s*(\w+)")


def _best_source_line(fact: str, transcript: str) -> str:
    """A short ``[src: "..."]`` tag naming the line of Owner's it came from.

    Only ``Owner:`` lines are candidates -- the whole point is that Zara's
    own words are not evidence about him. Returns "" when nothing supports
    the fact, which the caller marks UNVERIFIED rather than hiding.
    """
    try:
        from .fact_audit import _score
    except Exception:  # pragma: no cover - audit module is optional
        return ""
    best, best_score = "", 0
    for line in (transcript or "").splitlines():
        if not line.startswith("Owner: "):
            continue
        body = line[len("Owner: "):].strip()
        s = _score(fact, body)
        if s > best_score:
            best, best_score = body, s
    if best_score < 2 or not best:
        return ""
    quote = best[:90].replace('"', "'").rstrip()
    return f'[src: "{quote}"]'


def _label_speakers(lines: list[str]) -> list[str]:
    """Blockquoted content lines, each prefixed with who actually said it.

    Day files interleave ``## HH:MM:SS — user`` / ``— assistant`` headings
    with ``> quoted text``. Returning the quotes alone loses the attribution
    entirely, which is how Zara's own words became facts about Owner.

    Anything before the first heading is attributed to nobody rather than
    guessed at -- an unlabelled line is exactly the ambiguity this fixes.
    """
    out: list[str] = []
    role = None
    for ln in lines:
        m = _ROLE_HEADING_RX.match(ln)
        if m:
            role = m.group(1).strip().lower()
            continue
        if not ln.startswith(">"):
            continue
        body = ln.lstrip("> ").rstrip()
        if not body:
            continue
        who = {"user": "Owner", "assistant": "Zara"}.get(role or "", "unknown")
        out.append(f"{who}: {body}")
    return out


def _extract_facts(
    transcript: str,
    bootstrap,
    *,
    ollama_url: str,
    model: str,
    timeout: float,
) -> list[dict]:
    """Ask a small LLM to extract structured facts from the transcript.

    Expected output format (one JSON array):

        [
          {"file": "explicit.md", "operation": "add", "text": "Owner loves matcha."},
          {"file": "projects.md", "operation": "add", "text": "- Building voice pipeline | Status: in progress"}
        ]

    The model is instructed to be conservative — only extract facts that
    are durable and unlikely to change quickly.
    """
    # 2026-07-29: the extractor used to run BLIND — it never saw the files it
    # was writing into, so it could not skip what was already recorded or
    # supersede what had changed. Every run could only append. Showing it the
    # current contents is what makes `replace` and "skip, already known"
    # possible at all.
    existing_blocks = []
    for _name in _CONSOLIDATION_TARGETS:
        try:
            _body = (bootstrap.read_file(_name) or "").strip()
        except Exception:
            continue
        if _body:
            existing_blocks.append(f"----- {_name} -----\n{_body[:2500]}")
    existing = "\n\n".join(existing_blocks)

    prompt = (
        "Below are recent conversation transcripts between Owner and Zara. "
        "EVERY line is labelled with who said it: 'Owner:' or 'Zara:'.\n"
        "A fact about Owner may come ONLY from a line Owner said. Zara's "
        "lines are there for context -- to make his replies legible -- and "
        "are NEVER evidence about him. She is an AI: her figures of speech, "
        "her guesses about him, and things she merely suggested are not "
        "facts. If only a 'Zara:' line supports a fact, do not record it.\n"
        "Extract durable facts, observations, and project updates. "
        "Return ONLY a JSON array. Each item must have:\n"
        f"  file: one of [{', '.join(_CONSOLIDATION_TARGETS)}]\n"
        "  operation: 'add', 'replace', or 'remove'\n"
        "  text: the text to add or replace with (empty for remove)\n"
        "  old_text: (for replace/remove) the existing line to find -- a\n"
        "    close paraphrase is fine, the matcher is fuzzy\n\n"
        "Only extract things that are true and unlikely to change. "
        "Do not include greetings, small talk, or ephemeral details.\n\n"
        "A normal active day contains several worth recording: what he is "
        "building and its status, decisions he made and why, tools or services "
        "he set up, people he mentioned, preferences he stated, and things that "
        "changed about an ongoing project. If you genuinely find none, return "
        "[] — but returning [] for a busy day means you were not looking.\n\n"
        "\n\nWHAT IS ALREADY RECORDED (do not repeat any of this):\n"
        f"{existing[:6000]}\n\n"
        "RULES, in order:\n"
        "1. If a fact is ALREADY in the file above, in any wording, do NOT "
        "emit it again. Say nothing rather than restate.\n"
        "2. If the transcript shows an existing line is now WRONG or out of "
        "date, emit operation='replace' with old_text set to the existing "
        "line (a close paraphrase is fine -- the matcher is fuzzy) and text "
        "set to the corrected one. If the line is simply no longer true and "
        "has no replacement (a resolved transient like 'recently busy', a "
        "superseded dated value), emit operation='remove' with old_text set "
        "to the existing line and text empty. Do NOT add a contradicting "
        "line and leave the old one in place.\n"
        "3. Only use operation='add' for something genuinely new.\n"
        "4. Never record a question, an instruction Owner gave, or something "
        "you are unsure of. Facts only.\n\n"
        f"TRANSCRIPTS:\n{transcript[:40000]}\n\n"
        "JSON array:"
    )

    # OLLAMA_URL in config is the full CHAT url (…/api/chat).  The old
    # code naively appended api/generate to it, producing
    # …/api/chat/api/generate → 404 → silent [].  Handle both shapes.
    base = ollama_url.rstrip("/")
    if base.endswith("/api/chat"):
        url = base
        payload = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            # num_ctx MUST be set. Without it Ollama applies its small default
            # window, and a prompt of existing-facts + transcript overflows it —
            # the transcript sits at the end, so it is what gets dropped. The
            # model was being asked to extract facts from rules it could still
            # see and a conversation it could not. That is the 0-facts-a-night
            # bug. num_predict 512 also capped it at ~4 facts.
            "options": {"num_predict": 1536, "temperature": 0.0,
                        "num_ctx": 32768},
        }).encode("utf-8")
    else:
        url = urljoin(base + "/", "api/generate")
        payload = json.dumps({
            "model": model,
            "prompt": prompt,
            "stream": False,
            # num_ctx MUST be set. Without it Ollama applies its small default
            # window, and a prompt of existing-facts + transcript overflows it —
            # the transcript sits at the end, so it is what gets dropped. The
            # model was being asked to extract facts from rules it could still
            # see and a conversation it could not. That is the 0-facts-a-night
            # bug. num_predict 512 also capped it at ~4 facts.
            "options": {"num_predict": 1536, "temperature": 0.0,
                        "num_ctx": 32768},
        }).encode("utf-8")
    req = Request(url, data=payload, headers={"Content-Type": "application/json"})

    try:
        with urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
    except Exception:
        logger.warning("consolidation: llm call failed (%s)", url)
        return []

    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        return []

    text = (data.get("response")
            or data.get("message", {}).get("content", "")
            or data.get("message", {}).get("reasoning_content", "")
            or data.get("thinking", "")).strip()
    # 2026-10-03: the 0-facts-a-night bug was silent. Default model here is
    # MODEL = a REASONING model; with a tight token budget it spends the
    # whole allowance inside its reasoning trace and returns an EMPTY
    # `content`, so `[]` fell out of the parse below with no explanation
    # anywhere in the log. Report it, and read the reasoning field as a
    # fallback, so "0 facts" is never indistinguishable from "model failed".
    if not text:
        _fin = ""
        try:
            _fin = str(data.get("done_reason")
                       or data.get("message", {}).get("finish_reason") or "")
        except Exception:
            pass
        logger.warning(
            "consolidation: model returned EMPTY text (model=%s, done_reason=%r)"
            " — likely reasoning-token exhaustion; raise num_predict or use a "
            "non-reasoning model for extraction", model, _fin)
        return []
    # extract JSON array from possibly-chatty output
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return []
    try:
        arr = json.loads(text[start:end + 1])
        if not isinstance(arr, list):
            return []
        return [item for item in arr if isinstance(item, dict)]
    except json.JSONDecodeError:
        return []

"""memory_layer/consolidation.py — sleep/dream memory consolidation.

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
import time
from typing import Optional
from urllib.parse import urljoin
from urllib.request import Request, urlopen

from .bootstrap import BootstrapStore, BOOTSTRAP_FILES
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
    max_lines_per_day: int = 200,
    timeout_seconds: float = 60.0,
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

    # 2. build a condensed transcript (only user + assistant lines, truncated)
    transcript_parts = []
    for day in days:
        text = store.read_day(day)
        lines = text.splitlines()
        # keep only the blockquoted content lines (skip headings)
        content_lines = [ln for ln in lines if ln.startswith(">")]
        if len(content_lines) > max_lines_per_day:
            content_lines = content_lines[:max_lines_per_day]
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
    facts = _extract_facts(transcript, ollama_url=ollama_url, model=model, timeout=timeout_seconds)

    # 4. apply facts to bootstrap files
    applied = 0
    blocked = 0
    for fact in facts:
        target = fact.get("file", "explicit.md")
        if target not in BOOTSTRAP_FILES:
            target = "explicit.md"
        text = fact.get("text", "").strip()
        if not text:
            continue
        operation = fact.get("operation", "add")
        old_text = fact.get("old_text", "")
        ok = bootstrap.update_file(target, operation, old_text, text)
        if ok:
            applied += 1
        else:
            blocked += 1

    return {
        "duration_ms": int((time.perf_counter() - t0) * 1000),
        "days_scanned": len(days),
        "facts_extracted": len(facts),
        "updates_applied": applied,
        "updates_blocked": blocked,
    }


def _extract_facts(
    transcript: str,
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
    prompt = (
        "Below are recent conversation transcripts between Owner and Zara. "
        "Extract durable facts, observations, and project updates. "
        "Return ONLY a JSON array. Each item must have:\n"
        "  file: one of [explicit.md, user.md, projects.md, tools.md, history.md, chats.md]\n"
        "  operation: 'add' or 'replace'\n"
        "  text: the text to add or replace with\n"
        "  old_text: (only for replace) the substring to find\n\n"
        "Be conservative. Only extract things that are true and unlikely to change. "
        "Do not include greetings, small talk, or ephemeral details.\n\n"
        f"TRANSCRIPTS:\n{transcript[:9000]}\n\n"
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
            "options": {"num_predict": 512, "temperature": 0.0},
        }).encode("utf-8")
    else:
        url = urljoin(base + "/", "api/generate")
        payload = json.dumps({
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"num_predict": 512, "temperature": 0.0},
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
            or data.get("message", {}).get("content", "")).strip()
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

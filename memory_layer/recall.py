"""memory_layer/recall.py — keyword extract, search, and rank.

The recall path runs on every user turn before the LLM is called.
It must be:

  - **fast**: hard cap of ``timeout_seconds`` (default 0.8s). The
    bot's reply latency is the priority.
  - **safe**: any exception is swallowed and we return an empty
    ``prompt_block``. The reply path is never broken by a recall
    failure.
  - **PII-clean**: the rendered prompt block is re-scanned with
    ``memory_layer.pii.scan`` and redacted before being returned.

Algorithm:

  1. Extract keywords from ``user_text`` (lowercase, min 3 chars,
     drop ~30 stopwords, dedupe).
  2. ``store.keyword_search`` returns up to ``candidate_limit``
     (default 20) candidate entries.
  3. Call local ollama (``qwen2.5:0.5b``) to rank the candidates.
     Capped at ``timeout_seconds``; on timeout or any error, fall
     back to keyword-score ordering.
  4. Take the top ``final_limit`` (default 5) and render them as a
     ``## Relevant past conversations`` block with date + preview
     + file:line citation.
  5. Re-run PII guard, redact, return.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urljoin
from urllib.request import Request, urlopen
from urllib.error import URLError

from .pii import redact, scan
from .store import IndexEntry, Store


# ---------------------------------------------------------------------------
# stopwords (small, english-only; sufficient for our 1-user scope)
# ---------------------------------------------------------------------------

_STOPWORDS: frozenset[str] = frozenset({
    "the", "and", "for", "are", "but", "not", "you", "all", "can",
    "her", "was", "one", "our", "had", "has", "have", "this", "that",
    "with", "from", "they", "were", "been", "what", "when", "where",
    "why", "how", "who", "will", "would", "could", "should", "about",
    "into", "than", "then", "them", "these", "those", "some", "such",
})


# ---------------------------------------------------------------------------
# public types
# ---------------------------------------------------------------------------

@dataclass
class RecallResult:
    entries: list[IndexEntry]
    prompt_block: str
    duration_ms: float


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------

def recall_for_turn(
    store: Store,
    user_text: str,
    *,
    ollama_url: str,
    model: str = "qwen2.5:0.5b",
    candidate_limit: int = 20,
    final_limit: int = 5,
    timeout_seconds: float = 0.8,
) -> RecallResult:
    """Run the recall path for one user turn.

    Any exception is swallowed and we return a ``RecallResult`` with
    empty ``entries`` and ``prompt_block`` — the caller can treat
    that as "no recall available" and proceed normally.
    """
    t0 = time.perf_counter()
    try:
        return _recall_unsafe(
            store, user_text,
            ollama_url=ollama_url,
            model=model,
            candidate_limit=candidate_limit,
            final_limit=final_limit,
            timeout_seconds=timeout_seconds,
            t0=t0,
        )
    except Exception:  # noqa: BLE001
        return RecallResult(entries=[], prompt_block="",
                            duration_ms=(time.perf_counter() - t0) * 1000)


def _recall_unsafe(
    store: Store,
    user_text: str,
    *,
    ollama_url: str,
    model: str,
    candidate_limit: int,
    final_limit: int,
    timeout_seconds: float,
    t0: float,
) -> RecallResult:
    if not user_text or not user_text.strip():
        return RecallResult(entries=[], prompt_block="",
                            duration_ms=(time.perf_counter() - t0) * 1000)

    keywords = extract_keywords(user_text)
    if not keywords:
        return RecallResult(entries=[], prompt_block="",
                            duration_ms=(time.perf_counter() - t0) * 1000)

    # bm25 + recency ranking in pure sqlite — fast, deterministic, and
    # (unlike the old LLM re-rank) doesn't depend on a tiny local model
    # being installed.  OR-matching means long messages still recall.
    # Pull MORE than we need so the filter below still leaves enough.
    scored = store.relevance_search(" ".join(keywords),
                                    limit=max(candidate_limit, final_limit * 4))
    # semantic blend: if a SemanticIndex is attached to the store,
    # merge cosine hits in.  Any failure (cold model, timeout, no
    # index) silently degrades to keyword-only.
    sem = getattr(store, "semantic", None)
    if sem is not None:
        try:
            hits = sem.search(user_text, limit=final_limit * 3)
            if hits:
                scored = _merge_semantic(store, scored, hits)
        except Exception:  # noqa: BLE001
            pass
    scored = _filter_candidates(scored, user_text)
    if not scored:
        return RecallResult(entries=[], prompt_block="",
                            duration_ms=(time.perf_counter() - t0) * 1000)

    top = scored[:final_limit]
    block = render_prompt_block_rich(top)
    # re-scan and redact PII in the rendered block
    scan_result = scan(block)
    if not scan_result.clean:
        block = redact(block, scan_result)
    return RecallResult(entries=[e for e, _, _ in top], prompt_block=block,
                        duration_ms=(time.perf_counter() - t0) * 1000)


def _merge_semantic(
    store, scored: list, hits: list,
) -> list:
    """Blend semantic cosine hits into the keyword-scored list.

    Scale: keyword scores land roughly in 0..4 (3×coverage − bm25 +
    recency).  Cosine on nomic-embed runs ~0.45 (vaguely related) to
    ~0.9 (same topic), so 2.5×cos puts a strong semantic match on par
    with a strong keyword match.  Entries found by BOTH get the sum —
    exactly the ones we most want on top.
    """
    by_key = {(e.day, e.ts_iso, e.role): [e, content, score]
              for e, content, score in scored}
    for day, ts_iso, role, cos in hits:
        key = (day, ts_iso, role)
        bonus = 2.5 * cos
        if key in by_key:
            by_key[key][2] += bonus
            continue
        entry = store.get_entry(day, ts_iso, role)
        if entry is None:
            continue
        content = store.get_content(day, ts_iso, role)
        if not content:
            continue
        by_key[key] = [entry, content, bonus]
    merged = [tuple(v) for v in by_key.values()]
    merged.sort(key=lambda x: x[2], reverse=True)
    return merged


def _norm(s: str) -> str:
    return " ".join((s or "").lower().split())


def _filter_candidates(
    scored: list, user_text: str,
) -> list:
    """Strip the three garbage sources that made recall useless:

      1. Self-reference — the user's CURRENT message gets written to the
         store before recall runs, so it matches itself perfectly and
         lands on top.  Drop entries (near-)identical to the query.
      2. Self-reinforcing deflections — Zara's own past "you haven't set
         any reminders" / "I can't do that" answers get recalled and
         re-fed to her, so she parrots them forever.  We DON'T blanket-
         drop assistant turns (her past *answers* are useful), but we do
         drop the canned deflection patterns that create the loop.
      3. Raw tool plumbing — `<tool_response>{...}` / `<tool_call>` junk
         that should never have been in memory but is.
    """
    q = _norm(user_text)
    out = []
    for entry, content, score in scored:
        c = _norm(content)
        if not c:
            continue
        # 1. self-reference: identical, or the stored turn is just the
        #    query verbatim (the echo we saw on top).
        if c == q or (len(q) > 12 and (c in q or q in c)):
            continue
        # 3. tool plumbing
        if "<tool_response>" in c or "<tool_call>" in c or '{"ok"' in c:
            continue
        # 2. canned deflections (the loop-makers)
        if any(p in c for p in _DEFLECTION_PATTERNS):
            continue
        out.append((entry, content, score))
    return out


_DEFLECTION_PATTERNS = (
    "haven't set any reminders",
    "nothing in the active list",
    "nothing on my list",
    "i can't do automatic",
    "you'll have to set a reminder on your phone",
    "still nothing in",
    "didn't send a photo",
)


# ---------------------------------------------------------------------------
# keyword extraction
# ---------------------------------------------------------------------------

def extract_keywords(text: str, *, min_len: int = 3) -> list[str]:
    """Lowercase, alphanumeric, min length, drop stopwords, dedupe,
    preserve order."""
    seen: set[str] = set()
    out: list[str] = []
    for tok in re.findall(r"[A-Za-z0-9]+", text.lower()):
        if len(tok) < min_len:
            continue
        if tok in _STOPWORDS:
            continue
        if tok in seen:
            continue
        seen.add(tok)
        out.append(tok)
    return out


# ---------------------------------------------------------------------------
# ranking
# ---------------------------------------------------------------------------

def _rank(
    candidates: list[IndexEntry],
    user_text: str,
    *,
    ollama_url: str,
    model: str,
    timeout_seconds: float,
    keywords: list[str],
) -> list[IndexEntry]:
    """Try to rank via ollama. On any error/timeout, return
    ``candidates`` unchanged (FTS5 already gives us a rough order)."""
    if not candidates:
        return []
    try:
        scores = _ollama_rank(candidates, user_text,
                              ollama_url=ollama_url, model=model,
                              timeout_seconds=timeout_seconds)
    except Exception:
        return list(candidates)
    if not scores:
        return list(candidates)
    # attach scores, sort desc, drop scores
    by_id = {id(c): c for c in candidates}
    paired: list[tuple[float, IndexEntry]] = []
    for c in candidates:
        s = scores.get(c.ts_iso)
        if s is None:
            # ollama didn't return a score for this entry; keep it
            # with a neutral score so we don't drop it
            s = 0.0
        paired.append((s, c))
    paired.sort(key=lambda p: p[0], reverse=True)
    return [c for _, c in paired]


def _ollama_rank(
    candidates: list[IndexEntry],
    user_text: str,
    *,
    ollama_url: str,
    model: str,
    timeout_seconds: float,
) -> dict[str, float]:
    """Ask ollama to score each candidate on a 0-1 scale.

    Returns a map ``{ts_iso: score}`` for the entries ollama saw.
    Returns ``{}`` on any error.

    We use a tight prompt and a short max-tokens so the call stays
    inside ``timeout_seconds`` even on a slow CPU.
    """
    if not ollama_url:
        return {}
    # build a minimal prompt
    cands_text = "\n".join(
        f"{i+1}. [{c.day} {c.ts_iso[-8:]}] {c.role}: {c.preview}"
        for i, c in enumerate(candidates)
    )
    prompt = (
        "Rate each numbered line 0.0 to 1.0 by relevance to the "
        "QUERY. Output one number per line, nothing else.\n"
        f"QUERY: {user_text[:200]}\n"
        f"{cands_text}\n"
    )
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"num_predict": 16 + 4 * len(candidates),
                    "temperature": 0.0},
    }).encode("utf-8")
    # ollama_url is the full chat URL like http://localhost:11434/api/chat
    # or the base http://localhost:11434 — we accept either.
    if ollama_url.rstrip("/").endswith("/api/chat"):
        url = ollama_url
    else:
        url = urljoin(ollama_url.rstrip("/") + "/", "api/generate")
    req = Request(url, data=payload, headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=timeout_seconds) as resp:
            body = resp.read().decode("utf-8")
    except (URLError, TimeoutError, OSError):
        return {}
    try:
        d = json.loads(body)
    except json.JSONDecodeError:
        return {}
    text = d.get("response", "")
    # parse "0.8\n0.3\n..." — one number per line
    scores_raw = re.findall(r"[-+]?\d*\.?\d+", text)
    out: dict[str, float] = {}
    for i, c in enumerate(candidates):
        if i >= len(scores_raw):
            break
        try:
            out[c.ts_iso] = float(scores_raw[i])
        except ValueError:
            continue
    return out


# ---------------------------------------------------------------------------
# prompt block rendering
# ---------------------------------------------------------------------------

def render_prompt_block_rich(
    scored: list[tuple[IndexEntry, str, float]],
    *,
    max_chars_per_entry: int = 300,
) -> str:
    """Render scored (entry, full_content, score) results with REAL
    content, not the 80-char preview.  The model can't act on a
    truncated crumb — give it the actual past turn, capped so five
    entries stay well under ~1.5k chars of prompt."""
    if not scored:
        return ""
    lines = ["## Relevant past conversations", ""]
    for e, content, _score in scored:
        time_part = e.ts_iso[-8:] if len(e.ts_iso) >= 8 else e.ts_iso
        body = " ".join((content or e.preview).split())
        if len(body) > max_chars_per_entry:
            body = body[: max_chars_per_entry - 1] + "…"
        lines.append(f"- **{e.day} {time_part}** {e.role}: {body}")
    return "\n".join(lines) + "\n"


def render_prompt_block(entries: list[IndexEntry]) -> str:
    """Render the top-N entries as a markdown block to inject into
    the system prompt.

    The format is:

        ## Relevant past conversations

        - **2026-06-04 14:23** user — preview text (memory/2026-06-04.md:14)

    The ``memory/`` path is a hint to the operator reading the LLM
    trace; the actual file lives in ``.memory/``. We use the relative
    form so the same prompt works across hosts.
    """
    if not entries:
        return ""
    lines = ["## Relevant past conversations", ""]
    for e in entries:
        time_part = e.ts_iso[-8:] if len(e.ts_iso) >= 8 else e.ts_iso
        citation = f"memory/{e.day}.md:{e.start_line}"
        lines.append(
            f"- **{e.day} {time_part}** {e.role} — {e.preview} "
            f"({citation})"
        )
    return "\n".join(lines) + "\n"

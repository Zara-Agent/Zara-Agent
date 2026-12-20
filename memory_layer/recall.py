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

import datetime as _dt
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Optional
from urllib.parse import urljoin
from urllib.request import Request, urlopen
from urllib.error import URLError

from . import fusion as _fusion
from .provenance import coerce as _coerce_sc, label as _sc_label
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
    # The ranked ``(entry, body, fused score)`` triples and the structured
    # facts that produced ``prompt_block`` — for a caller that needs to decide
    # how much of them to spend rather than take the rendered block whole
    # (``memory_layer.assembly``). Re-reading the bodies from the store would
    # be a second trip to disk for bytes we are already holding.
    candidates: list = field(default_factory=list)
    facts: list = field(default_factory=list)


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
    chat_id: Optional[int] = None,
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
            chat_id=chat_id,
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
    chat_id: Optional[int] = None,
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
    # semantic arm: if a SemanticIndex is attached to the store, ask it too.
    # Any failure (cold model, missing embedding model, timeout) degrades to
    # keyword-only — which is exactly how semantic recall died unnoticed for
    # the 20 days after nomic-embed-text vanished from Ollama on 2026-07-29.
    sem_hits: list = []
    sem = getattr(store, "semantic", None)
    if sem is not None:
        try:
            sem_hits = sem.search(user_text, limit=final_limit * 3) or []
        except Exception:  # noqa: BLE001
            sem_hits = []

    # Filter BEFORE ranking. The old order filtered after merging, so junk
    # (self-echo, canned deflections, tool plumbing) still consumed candidate
    # slots and could be picked by the reranker.
    scored = _filter_candidates(scored, user_text)

    if _fusion_enabled():
        top = _fuse_arms(store, scored, sem_hits, user_text,
                         final_limit=final_limit)
    else:
        # Kill switch (ZARA_MAG_FUSION=0): the pre-2026-08-18 hand-tuned blend.
        if sem_hits:
            scored = _merge_semantic(store, scored, sem_hits)
        top = scored[:final_limit]

    if not top:
        return RecallResult(entries=[], prompt_block="",
                            duration_ms=(time.perf_counter() - t0) * 1000)

    block = render_prompt_block_rich(top)
    facts = _facts_rows(store, user_text, chat_id=chat_id)
    facts_block = _render_facts(facts)
    if facts_block:
        block = block + "\n" + facts_block
    # re-scan and redact PII in the rendered block
    scan_result = scan(block)
    if not scan_result.clean:
        block = redact(block, scan_result)
    return RecallResult(entries=[e for e, _, _ in top], prompt_block=block,
                        duration_ms=(time.perf_counter() - t0) * 1000,
                        candidates=list(top), facts=facts)


def _fusion_enabled() -> bool:
    """``ZARA_MAG_FUSION=0`` restores the pre-2026-08-18 blend.

    Same convention as ZARA_MIDDLEWARE / ZARA_SENTINEL: a live ranking
    change needs a switch that does not require a deploy to flip.
    """
    return (os.environ.get("ZARA_MAG_FUSION", "1") or "1").strip() != "0"


def _age_days(day: str, now: Optional[_dt.date] = None) -> float:
    """Age of a stored turn in days, from its ``YYYY-MM-DD`` day string."""
    try:
        d = _dt.date.fromisoformat(day)
    except (ValueError, TypeError):
        return 0.0
    today = now or _dt.date.today()
    return max(0.0, float((today - d).days))


def _fuse_arms(
    store, scored: list, sem_hits: list, user_text: str, *, final_limit: int,
) -> list:
    """Rank the keyword and vector arms with the MAG fusion stage.

    Returns the same ``[(entry, content, score)]`` shape the renderer wants,
    so this is a drop-in for the old ``_merge_semantic`` + slice.
    """
    key_of = lambda e: (e.day, e.ts_iso, e.role)  # noqa: E731

    contents: dict = {}
    entries: dict = {}
    ages: dict = {}

    kw_ranked: list = []
    for entry, content, _score in scored:
        k = key_of(entry)
        if k in entries:
            continue
        entries[k], contents[k], ages[k] = entry, content, _age_days(entry.day)
        kw_ranked.append(k)

    vec_ranked: list = []
    for day, ts_iso, role, _cos in sem_hits:
        k = (day, ts_iso, role)
        if k not in entries:
            # Only the vector arm found it — hydrate it, and run it through
            # the same filter the keyword candidates got.
            entry = store.get_entry(day, ts_iso, role)
            if entry is None:
                continue
            content = store.get_content(day, ts_iso, role)
            if not content:
                continue
            kept = _filter_candidates([(entry, content, 0.0)], user_text)
            if not kept:
                continue
            entries[k], contents[k], ages[k] = entry, content, _age_days(day)
        vec_ranked.append(k)

    arms = {}
    if kw_ranked:
        arms["keyword"] = kw_ranked
    if vec_ranked:
        arms["vector"] = vec_ranked
    if not arms:
        return []

    hits = _fusion.fuse(
        _fusion.FusionInput(ranked=arms, contents=contents, ages_days=ages),
        limit=final_limit,
    )
    return [(entries[h.key], contents[h.key], h.score) for h in hits]


def _facts_rows(store, user_text: str, *, limit: int = 3,
                chat_id: Optional[int] = None) -> list[tuple[str, str]]:
    """The structured-fact rows for this turn, unrendered.

    Split out from ``_facts_block`` so the assembler can quota and budget the
    facts rather than receive them as finished markdown. One provider call per
    turn either way.
    """
    provider = getattr(store, "facts_provider", None)
    if provider is None or chat_id is None:
        return []
    try:
        facts = provider(user_text, limit, chat_id) or []
    except Exception:  # noqa: BLE001
        return []
    return [(k, v) for k, v in facts if k and v][:limit]


def _render_facts(rows: list[tuple[str, str]]) -> str:
    if not rows:
        return ""
    lines = ["## Facts on file", ""]
    lines += [f"- **{k}**: {v}" for k, v in rows]
    return "\n".join(lines) + "\n"


def _facts_block(store, user_text: str, *, limit: int = 3,
                 chat_id: Optional[int] = None) -> str:
    """Render the structured-fact layer (MAG layer 4) as its own section.

    Facts are rendered separately from recalled turns rather than merged
    into them: a curated ``location: City`` is a different KIND of claim
    from "something Owner once said", and collapsing the two invites her to
    quote an old conversation as though it were an established fact.

    Wired by attaching a ``facts_provider(query, limit, chat_id)`` returning
    ``[(key, value)]`` to the store, the same duck-typed way
    ``store.semantic`` is attached. Absent provider, no chat_id, or any
    failure means no block — facts are per-chat, so without a chat_id there
    is nothing correct to show.
    """
    return _render_facts(_facts_rows(store, user_text, limit=limit,
                                     chat_id=chat_id))


def _merge_semantic(
    store, scored: list, hits: list,
) -> list:
    """Blend semantic cosine hits into the keyword-scored list.

    SUPERSEDED by memory_layer.fusion (2026-08-18); reachable only via
    ``ZARA_MAG_FUSION=0``. Kept as a rollback path, not as the design —
    the hand-tuned 2.5 below is precisely the scale-coupling that RRF
    exists to remove, and it silently re-weights itself whenever bm25
    scaling drifts.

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
        # 1. self-reference: identical, or one is a substring of the other.
        #    This catches the case where the user's current message gets
        #    written to the store BEFORE recall runs, so it matches itself
        #    (exact or as a substring). We filter both directions:
        #    - q in c: query is substring of stored content (short query, long content)
        #      Filter when:
        #        a) query is substantial (multi-word or > 10 chars) AND content > 50 chars
        #        b) query is substantial AND content is VERY long (> 4x query or > +40 chars)
        #           BUT only when content is ALSO substantial (> 50 chars absolute)
        #        c) query is a PREFIX of content AND content is substantially longer (> +20 chars)
        #        d) query is a PREFIX of substantially long content (> 50 chars) - this IS
        #           self-reference: user said "hello world..." now says "hello"
        #      Normal follow-ups like "hi" matching "hi there" (content 20 chars) pass.
        #    - c in q: stored content is substring of query (long query, short content)
        #      Always filter this direction - it means the user repeated/extended
        #      their previous message.
        if c == q:
            continue
        if q in c:
            is_substantial_query = " " in q or len(q) > 10
            is_substantial_content = len(c) > 50
            # is_very_long: content is > 4x query OR > query+40, BUT only matters
            # when content is ALSO substantial in absolute terms (> 50 chars).
            # This prevents filtering normal short follow-ups like "hi" -> "hi there"
            is_very_long = is_substantial_content and (len(c) > 4 * len(q) or len(c) > len(q) + 40)
            is_prefix = c.startswith(q) and len(c) > len(q) + 20
            is_prefix_long_content = c.startswith(q) and is_substantial_content
            if is_substantial_query and (is_substantial_content or is_very_long or is_prefix):
                continue
            if is_prefix_long_content:
                continue
        if c in q:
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
        # Provenance marker for UNTRUSTED classes only (external tool /
        # sub-agent output, and the pre-2026-08-18 backlog whose origin was
        # never recorded). Marking every line would cost ~40 tokens a recall
        # for no signal; an unmarked line IS the ordinary-conversation case.
        # Without this the model cannot tell its own words from a web page a
        # sub-agent pasted in — see memory_layer/provenance.py.
        mark = _sc_label(_coerce_sc(getattr(e, "source_class", None)))
        tag = f" _({mark})_" if mark else ""
        lines.append(f"- **{e.day} {time_part}** {e.role}:{tag} {body}")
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

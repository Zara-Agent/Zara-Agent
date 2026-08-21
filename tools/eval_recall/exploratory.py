"""Exploratory-query eval: the half known-item retrieval cannot see.

known_item.py builds its query from the target's own keywords, so it is
lexical by construction and bm25 is expected to win. That measures one
real use case ("find the turn I mean") and it is blind to the other one
("find what we discussed about X", where the user's words are not the
stored words). Fusion and the vector arm are supposed to earn their keep
precisely there -- so if we never measure it, switching fusion off on
known-item evidence alone is an argument, not a result.

Two shapes, deliberately different in how ground truth is established:

  adjacent   Query is built from an ASSISTANT reply; the target is the
             USER turn it answered. Model-free, deterministic, and
             lexically mismatched by nature (Zara answers in verbose
             Hinglish; the question is terse English). Ground truth is
             structural -- adjacency in the transcript -- so there is
             nothing to judge and nothing to hallucinate.

  paraphrase A model rewrites the target turn as a natural question in
             DIFFERENT words. This is the direct test of lexical
             robustness. Paraphrases are cached to disk, so the model is
             paid for once and every later config sweep is free and
             reproducible.

Both shapes report their own CEILING (was the target even in the
candidate pool?). A shape whose ceiling is near zero is unmeasurable and
gets reported as such rather than as a 0% score -- that is the specific
failure that made the previous attempt at a second shape worthless.

Read-only. Never writes to the store, never touches a service.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from known_item import (  # noqa: E402
    CONFIGS, FINAL_LIMIT, CAND_LIMIT, MEM, OLLAMA, SEED, SEM_TIMEOUT,
    age_bucket, make_query, rank_fusion,
)
from memory_layer import recall as _recall           # noqa: E402
from memory_layer.store import Store                 # noqa: E402
from memory_layer.semantic import SemanticIndex      # noqa: E402

PARA_CACHE = HERE / "paraphrase_cache.json"
PARA_MODEL = os.environ.get("EVAL_PARA_MODEL", "gemma4:31b-cloud")
CHAT_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat")


# ─────────────────────────────────────────────────────────────────────────
# shape 1: adjacent turn (model-free)
# ─────────────────────────────────────────────────────────────────────────
def build_adjacent(store, *, n_days=26, per_day=5):
    """Query from the assistant reply, target = the user turn it answered."""
    days = sorted(store.iter_days(descending=True))
    if not days:
        return []
    if len(days) <= n_days:
        chosen = days
    else:
        chosen = sorted({days[round(i * (len(days) - 1) / (n_days - 1))]
                         for i in range(n_days)})

    out = []
    for day in chosen:
        entries = sorted(store.iter_entries(day=day), key=lambda e: e.ts_iso)
        found = 0
        for i in range(len(entries) - 1):
            u, a = entries[i], entries[i + 1]
            if u.role != "user" or a.role != "assistant":
                continue
            uc = store.get_content(u.day, u.ts_iso, u.role)
            ac = store.get_content(a.day, a.ts_iso, a.role)
            if not uc or not ac:
                continue
            if len(uc) < 40 or len(ac) < 150 or len(ac) > 4000:
                continue
            if "<tool_response>" in ac or "<tool_call>" in ac:
                continue
            q = make_query(ac)          # query from the ANSWER
            if not q:
                continue
            out.append((u, uc, q))      # target is the QUESTION
            found += 1
            if found >= per_day:
                break
    return out


# ─────────────────────────────────────────────────────────────────────────
# shape 2: paraphrase (model-generated, cached)
# ─────────────────────────────────────────────────────────────────────────
_PROMPT = (
    "Rewrite the following message as a short natural question someone "
    "would later ask to find it again. Use DIFFERENT words than the "
    "original wherever possible -- synonyms and paraphrase, not the same "
    "vocabulary. Output ONLY the question, one line, no quotes, no "
    "preamble.\n\nMESSAGE:\n"
)


def _chat(model: str, prompt: str, *, timeout=90.0) -> str:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0.3},
    }).encode()
    req = urllib.request.Request(
        CHAT_URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode())
    msg = (data.get("message") or {}).get("content") or ""
    return msg.strip().splitlines()[0].strip() if msg.strip() else ""


def build_paraphrase(store, targets, *, limit=80):
    """Reuse the known-item targets, but query by paraphrase not keywords."""
    cache = {}
    if PARA_CACHE.exists():
        try:
            cache = json.loads(PARA_CACHE.read_text())
        except Exception:
            cache = {}

    out, made, failed = [], 0, 0
    for entry, content, _kwq in targets[:limit]:
        ck = f"{entry.day}|{entry.ts_iso}|{entry.role}"
        q = cache.get(ck)
        if q is None:
            try:
                q = _chat(PARA_MODEL, _PROMPT + content[:1500])
            except Exception:
                q = ""
            cache[ck] = q
            made += 1
            if made % 10 == 0:
                PARA_CACHE.write_text(json.dumps(cache, indent=1))
                print(f"    paraphrased {made}...", flush=True)
        if not q or len(q) < 12:
            failed += 1
            continue
        # A paraphrase that is still a substring of its source would be
        # eaten by the self-echo filter, exactly like the old shape B.
        nq, nc = _recall._norm(q), _recall._norm(content)
        if nq in nc or nc in nq:
            failed += 1
            continue
        out.append((entry, content, q))

    PARA_CACHE.write_text(json.dumps(cache, indent=1))
    print(f"  paraphrase: {len(out)} usable, {failed} unusable "
          f"(empty/too-short/self-echo), {made} newly generated")
    return out


# ─────────────────────────────────────────────────────────────────────────
def collect(store, targets):
    cache = []
    n_sem_empty = 0
    for entry, content, q in targets:
        kws = _recall.extract_keywords(q)
        if not kws:
            continue
        scored = store.relevance_search(
            " ".join(kws), limit=max(CAND_LIMIT, FINAL_LIMIT * 4))
        scored = _recall._filter_candidates(scored, q)
        try:
            # Must use the SAME generous timeout as the known-item ladder.
            # At the live 0.6s the vector arm is absent on 43% of queries
            # (sem_diag.py: 100% of those are the timeout), which would
            # measure fusion with one arm missing -- on the very shape
            # fusion is supposed to win.
            sem = store.semantic.search(
                q, limit=FINAL_LIMIT * 3, timeout=SEM_TIMEOUT) or []
        except Exception:
            sem = []
        if not sem:
            n_sem_empty += 1
        cache.append((q, scored, sem, (entry.day, entry.ts_iso, entry.role)))
    return cache, n_sem_empty


def score_shape(store, cache, label):
    n = max(1, len(cache))
    in_pool = sum(
        1 for _q, scored, sem, tgt in cache
        if tgt in [(e.day, e.ts_iso, e.role) for e, _, _ in scored]
        or tgt in [(d, t, r) for d, t, r, _ in sem]
    )
    ceiling = 100.0 * in_pool / n
    print(f"\n=== {label} ===")
    print(f"n={len(cache)}   CEILING (target in candidate pool) = "
          f"{in_pool}/{len(cache)} = {ceiling:.1f}%")
    if ceiling < 20:
        print("  UNMEASURABLE: the target is almost never retrievable at all, "
              "so this shape scores the candidate generator, not the ranker. "
              "Reporting as unmeasurable rather than as a 0%.")
        return {"ceiling": ceiling, "n": len(cache), "unmeasurable": True}

    hdr = (f"{'config':<26} {'recall@5':>9} {'MRR':>7} {'top1':>6} "
           f"{'%of ceiling':>12}")
    print(hdr)
    print("-" * len(hdr))

    results = {}
    for name, fn, params in CONFIGS:
        hit = top1 = 0
        rr = 0.0
        for q, scored, sem, tgt in cache:
            top = fn(scored, sem, store, q, **params)
            keys = [(e.day, e.ts_iso, e.role) for e, _, _ in top]
            if tgt in keys:
                hit += 1
                r = keys.index(tgt) + 1
                rr += 1.0 / r
                if r == 1:
                    top1 += 1
        r5 = 100.0 * hit / n
        results[name] = {"recall_at_5": r5, "mrr": rr / n,
                         "top1": 100.0 * top1 / n}
        of_ceil = (100.0 * r5 / ceiling) if ceiling else 0.0
        print(f"{name:<26} {r5:>8.1f}% {rr / n:>7.3f} "
              f"{100.0 * top1 / n:>5.1f}% {of_ceil:>11.1f}%")

    return {"ceiling": ceiling, "n": len(cache), "results": results}


def main():
    store = Store(base_dir=MEM)
    try:
        store.semantic = SemanticIndex(MEM, ollama_url=OLLAMA)
    except Exception as e:
        print(f"FATAL: semantic index unavailable: {e}")
        return 2

    out = {}

    # --- adjacent ------------------------------------------------------
    adj = build_adjacent(store)
    print(f"adjacent: {len(adj)} (assistant-reply -> user-turn) pairs")
    cache, empty = collect(store, adj)
    print(f"  empty vector arm: {empty}/{len(cache)}")
    out["adjacent"] = score_shape(store, cache, "SHAPE: adjacent (model-free)")

    # --- paraphrase ----------------------------------------------------
    from known_item import sample_targets
    base = sample_targets(store)
    print(f"\nparaphrase: generating from {min(80, len(base))} targets "
          f"via {PARA_MODEL} (cached at {PARA_CACHE.name})")
    para = build_paraphrase(store, base)
    if para:
        cache2, empty2 = collect(store, para)
        print(f"  empty vector arm: {empty2}/{len(cache2)}")
        out["paraphrase"] = score_shape(
            store, cache2, "SHAPE: paraphrase (lexical overlap removed)")
    else:
        print("  paraphrase shape produced no usable queries")
        out["paraphrase"] = {"unmeasurable": True, "reason": "no usable queries"}

    p = HERE / "exploratory_results.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

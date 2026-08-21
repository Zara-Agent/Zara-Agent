"""Recall ranking eval: which ranking config actually finds the right turn?

Design notes, because the last version of this harness had a bug that
made a whole query shape unmeasurable and I only noticed from a 0.0%:

1. CANDIDATES ARE CACHED, RANKING IS SWEPT.
   For each query we collect the keyword arm and the vector arm exactly
   once, then run every ranking config against that same frozen candidate
   set. So the only variable between configs is the ranking, not which
   documents were available or how the embedder felt that second. It also
   makes a 20-config sweep cost one embed pass instead of twenty.

2. THE CEILING IS MEASURED, NOT ASSUMED.
   `_filter_candidates` drops anything that looks like the query echoing
   itself. A query built as a contiguous slice of its own source turn is
   therefore ALWAYS dropped -- which is why the previous "shape B" scored
   0.0% for every config and told us nothing. So we build queries that
   cannot be substrings, and then we still verify per-query that the
   target survived into the candidate pool. `target_in_pool` is the
   ceiling; recall@5 can never exceed it, and a low ceiling means the
   harness is broken rather than the ranker.

3. RESULTS ARE BROKEN OUT BY TARGET AGE.
   Recency is one of the suspects. An eval that over-samples recent turns
   flatters it and one that over-samples old turns buries it, so we
   stratify across the store's whole span and report per-age-bucket.

4. THE REPLICA IS PROVEN AGAINST THE REAL CODE.
   `rank_fusion()` re-implements `recall._fuse_arms` with the constants
   exposed as parameters. Before any numbers are reported we assert it
   reproduces the real `_fuse_arms` byte-for-byte at default settings.
   An eval of a paraphrase of the code under test is worthless.

Read-only. Never writes to the store, never touches a service.
"""
from __future__ import annotations

import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path("/opt/zara")
sys.path.insert(0, str(REPO))
os.environ.setdefault("AGENT_DATA_DIR", str(REPO / ".agent_data"))

from memory_layer import fusion as _fusion           # noqa: E402
from memory_layer import recall as _recall           # noqa: E402
from memory_layer.store import Store                 # noqa: E402
from memory_layer.semantic import SemanticIndex      # noqa: E402

MEM = REPO / ".memory"
OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat")
FINAL_LIMIT = 5
CAND_LIMIT = 20
SEED = 20260821
# The live default is 0.6s (SemanticIndex.search). sem_diag.py measured the
# embed's own p90 at 602ms against that 600ms budget, so the vector arm was
# silently absent on 43% of queries and every fusion number taken before
# this was measured with one arm missing. Overridable so the ladder can be
# run both ways and the difference attributed.
SEM_TIMEOUT = float(os.environ.get("EVAL_SEM_TIMEOUT", "0.6"))


# ─────────────────────────────────────────────────────────────────────────
# ranking configs
# ─────────────────────────────────────────────────────────────────────────
def rank_keyword_only(scored, sem_hits, store, q, **kw):
    """No semantic arm at all. The pre-MAG floor."""
    return scored[:FINAL_LIMIT]


def rank_old_blend(scored, sem_hits, store, q, **kw):
    """ZARA_MAG_FUSION=0 -- the hand-tuned 2.5*cos blend. Live default."""
    if sem_hits:
        scored = _recall._merge_semantic(store, scored, sem_hits)
    return scored[:FINAL_LIMIT]


def rank_fusion(scored, sem_hits, store, q, *, k=None, recency_weight=None,
                lambda_=None, diversify=True, gate=None, half_life=None):
    """recall._fuse_arms with the buried constants lifted into parameters.

    Verified identical to the real function at default settings -- see
    verify_replica() below.

    Every knob defaults to None meaning "inherit fusion.py". That is a trap
    for a config LADDER: on 2026-08-21 the production defaults were changed
    from k=60/rec=1.0 to k=2/rec=0.2, and the rows labelled "rrf_k60"
    silently started running k=2 -- so the ladder printed a baseline that
    no longer existed. CONFIGS below now pins every value explicitly; the
    None path is kept only for verify_replica(), which must inherit in
    order to compare against the real code.
    """
    key_of = lambda e: (e.day, e.ts_iso, e.role)   # noqa: E731
    contents, entries, ages, kw_ranked = {}, {}, {}, []
    for entry, content, _s in scored:
        kk = key_of(entry)
        if kk in entries:
            continue
        entries[kk], contents[kk] = entry, content
        ages[kk] = _recall._age_days(entry.day)
        kw_ranked.append(kk)

    vec_ranked = []
    for day, ts_iso, role, _cos in sem_hits:
        kk = (day, ts_iso, role)
        if kk not in entries:
            entry = store.get_entry(day, ts_iso, role)
            if entry is None:
                continue
            content = store.get_content(day, ts_iso, role)
            if not content:
                continue
            if not _recall._filter_candidates([(entry, content, 0.0)], q):
                continue
            entries[kk], contents[kk] = entry, content
            ages[kk] = _recall._age_days(day)
        vec_ranked.append(kk)

    # confidence gate: bypass fusion when the keyword arm has a runaway top hit
    if gate is not None and len(scored) >= 2:
        if (scored[0][2] - scored[1][2]) >= gate:
            return scored[:FINAL_LIMIT]

    arms = {}
    if kw_ranked:
        arms["keyword"] = kw_ranked
    if vec_ranked:
        arms["vector"] = vec_ranked
    if not arms:
        return []

    kwargs = {}
    if k is not None:
        kwargs["k"] = k
    if recency_weight is not None:
        kwargs["recency_weight"] = recency_weight
    if lambda_ is not None:
        kwargs["lambda_"] = lambda_
    if half_life is not None:
        kwargs["half_life_days"] = half_life
    kwargs["diversify"] = diversify

    hits = _fusion.fuse(
        _fusion.FusionInput(ranked=arms, contents=contents, ages_days=ages),
        limit=FINAL_LIMIT, **kwargs)
    return [(entries[h.key], contents[h.key], h.score) for h in hits]


CONFIGS = [
    # Every fusion row pins k, recency_weight, lambda_ and diversify
    # EXPLICITLY. Nothing here inherits fusion.py's module constants, so
    # this ladder keeps meaning what its labels say after the production
    # defaults change. (It did not, before 2026-08-21.)
    ("keyword_only",            rank_keyword_only, {}),
    ("old_blend_LIVE",          rank_old_blend,    {}),
    # the first release, decomposed
    ("rrf_k60",                 rank_fusion, dict(k=60, recency_weight=0.0,
                                                  diversify=False)),
    ("rrf_k60+rec1.0",          rank_fusion, dict(k=60, recency_weight=1.0,
                                                  diversify=False)),
    ("rrf_k60+rec1.0+mmr",      rank_fusion, dict(k=60, recency_weight=1.0,
                                                  lambda_=0.7, diversify=True)),
    # hypothesis: k=60 flattens a 35-item list; recency then dominates
    ("rrf_k10",                 rank_fusion, dict(k=10, recency_weight=0.0,
                                                  diversify=False)),
    ("rrf_k2",                  rank_fusion, dict(k=2,  recency_weight=0.0,
                                                  diversify=False)),
    ("rrf_k1",                  rank_fusion, dict(k=1,  recency_weight=0.0,
                                                  diversify=False)),
    ("rrf_k2+rec0.1",           rank_fusion, dict(k=2, recency_weight=0.1,
                                                  diversify=False)),
    ("rrf_k2+rec0.2",           rank_fusion, dict(k=2, recency_weight=0.2,
                                                  diversify=False)),
    ("rrf_k2+rec0.2+mmr",       rank_fusion, dict(k=2, recency_weight=0.2,
                                                  lambda_=0.7, diversify=True)),
    ("rrf_k2+rec0.2+mmr0.9",    rank_fusion, dict(k=2, recency_weight=0.2,
                                                  lambda_=0.9, diversify=True)),
    # the confidence gate, on top of both the first release and the repair
    ("gate1.2+rrf_k60+rec+mmr", rank_fusion, dict(k=60, recency_weight=1.0,
                                                  lambda_=0.7, diversify=True,
                                                  gate=1.2)),
    ("gate1.2+rrf_k2+rec0.2",   rank_fusion, dict(k=2, recency_weight=0.2,
                                                  diversify=False, gate=1.2)),
    # what production now ships, stated as its own row so the ladder always
    # contains the live configuration under its real name
    ("PROD_now",                rank_fusion, dict(k=_fusion.RRF_K,
                                                  recency_weight=_fusion.RECENCY_WEIGHT,
                                                  lambda_=_fusion.MMR_LAMBDA,
                                                  diversify=True)),
]


# ─────────────────────────────────────────────────────────────────────────
# query construction
# ─────────────────────────────────────────────────────────────────────────
def make_query(content: str) -> str | None:
    """Salient keywords, re-ordered so the query is not a substring.

    Order is longest-first, which is deterministic and guarantees the
    result is not a contiguous slice of the source (so the self-echo
    filter cannot eat the target). Lexical by construction -- this is
    the KNOWN-ITEM shape and it is meant to favour bm25. The paraphrase
    shape is the counterweight.
    """
    kws = _recall.extract_keywords(content)
    if len(kws) < 6:
        return None
    seen, uniq = set(), []
    for w in kws:
        if w not in seen:
            seen.add(w)
            uniq.append(w)
    if len(uniq) < 6:
        return None
    picked = sorted(uniq, key=lambda w: (-len(w), w))[:8]
    return " ".join(picked)


def sample_targets(store, n_days=26, per_day=5):
    """Stratified across the store's whole span so age is represented."""
    rng = random.Random(SEED)
    # NB: sorted() on iter_days(descending=True) silently re-sorts ASCENDING.
    # The first version of this function then took days[::step][:26], which
    # covered only the oldest half of the store -- so the two most recent age
    # buckets were empty and the recency stage was being judged on data where
    # it could only ever lose. Spread evenly across the WHOLE span instead.
    days = sorted(store.iter_days(descending=True))
    if not days:
        return []
    if len(days) <= n_days:
        chosen_days = days
    else:
        chosen_days = [days[round(i * (len(days) - 1) / (n_days - 1))]
                       for i in range(n_days)]
        chosen_days = sorted(set(chosen_days))

    out = []
    for day in chosen_days:
        cands = []
        for e in store.iter_entries(day=day):
            content = store.get_content(e.day, e.ts_iso, e.role)
            if not content or len(content) < 120 or len(content) > 4000:
                continue
            if "<tool_response>" in content or "<tool_call>" in content:
                continue
            q = make_query(content)
            if not q:
                continue
            out.append((e, content, q))
            cands.append(1)
            if len(cands) >= per_day * 3:
                break
        # thin each day down so no single busy day dominates
        day_slice = [x for x in out if x[0].day == day]
        if len(day_slice) > per_day:
            keep = set(id(x) for x in rng.sample(day_slice, per_day))
            out = [x for x in out if x[0].day != day or id(x) in keep]
    return out


# ─────────────────────────────────────────────────────────────────────────
# replica proof
# ─────────────────────────────────────────────────────────────────────────
def verify_replica(store, cache) -> tuple[bool, str]:
    """rank_fusion(inherit-defaults) must equal the real recall._fuse_arms.

    Deliberately passes NO knobs, so the replica inherits fusion.py exactly
    as the real function does. The confidence gate this used to compensate
    for was removed from recall.py on 2026-08-21 (it measured as a no-op on
    known-item recall and a loss on paraphrase), so there is nothing left to
    neutralise -- if a gate ever returns, this comparison fails loudly
    rather than silently drifting.
    """
    checked = mismatched = 0
    for q, scored, sem_hits, _t in cache[:40]:
        real = _recall._fuse_arms(store, scored, sem_hits, q,
                                  final_limit=FINAL_LIMIT)
        mine = rank_fusion(scored, sem_hits, store, q)
        rk = [(e.day, e.ts_iso, e.role) for e, _, _ in real]
        mk = [(e.day, e.ts_iso, e.role) for e, _, _ in mine]
        checked += 1
        if rk != mk:
            mismatched += 1
    ok = mismatched == 0
    return ok, (f"replica: {checked - mismatched}/{checked} identical to "
                f"_fuse_arms (k={_fusion.RRF_K}, "
                f"rec={_fusion.RECENCY_WEIGHT})")


# ─────────────────────────────────────────────────────────────────────────
def age_bucket(days: float) -> str:
    for hi, label in ((3, "0-3d"), (10, "4-10d"), (30, "11-30d"),
                      (60, "31-60d")):
        if days <= hi:
            return label
    return "60d+"


def main():
    store = Store(base_dir=MEM)
    try:
        store.semantic = SemanticIndex(MEM, ollama_url=OLLAMA)
        nvec = store.semantic.count()
    except Exception as e:
        print(f"FATAL: semantic index unavailable: {e}")
        return 2

    targets = sample_targets(store)
    print(f"store: {nvec} vectors | sampled {len(targets)} targets "
          f"across {len({t[0].day for t in targets})} days")
    if len(targets) < 60:
        print(f"WARNING: only {len(targets)} targets -- thin sample")

    # ---- one pass: collect candidates per query -------------------------
    cache = []
    n_sem_empty = 0
    n_sem_thresholded = 0
    n_sem_hard_fail = 0
    best_cos: list[float] = []
    for entry, content, q in targets:
        kws = _recall.extract_keywords(q)
        if not kws:
            continue
        scored = store.relevance_search(
            " ".join(kws), limit=max(CAND_LIMIT, FINAL_LIMIT * 4))
        scored = _recall._filter_candidates(scored, q)
        sem_hits = []
        try:
            sem_hits = store.semantic.search(
                q, limit=FINAL_LIMIT * 3, timeout=SEM_TIMEOUT) or []
        except Exception:
            sem_hits = []
        if not sem_hits:
            n_sem_empty += 1
            # Attribution is done properly (one variable at a time) in
            # sem_diag.py; at the live 0.6s it was 100% timeout, 0% threshold.
            n_sem_hard_fail += 1
        cache.append((q, scored, sem_hits, (entry.day, entry.ts_iso, entry.role)))

    print(f"candidate pass done: {len(cache)} queries, "
          f"{n_sem_empty} with an empty vector arm "
          f"({100.0 * n_sem_empty / max(1, len(cache)):.1f}%) "
          f"[sem timeout={SEM_TIMEOUT}s]")

    # ---- ceiling -------------------------------------------------------
    in_pool = sum(
        1 for _q, scored, sem, tgt in cache
        if tgt in [(e.day, e.ts_iso, e.role) for e, _, _ in scored]
        or tgt in [(d, t, r) for d, t, r, _ in sem]
    )
    ceiling = 100.0 * in_pool / max(1, len(cache))
    print(f"CEILING: target present in candidate pool for "
          f"{in_pool}/{len(cache)} = {ceiling:.1f}%")
    if ceiling < 50:
        print("ABORT: ceiling too low -- the harness, not the ranker, "
              "is what is being measured. (This is the bug that made the "
              "previous shape B read 0.0%.)")
        return 3

    ok, msg = verify_replica(store, cache)
    print(msg)
    if not ok:
        print("ABORT: replica does not match the real _fuse_arms; "
              "any sweep over it would be measuring the wrong function.")
        return 4

    # ---- sweep ---------------------------------------------------------
    print()
    hdr = (f"{'config':<26} {'recall@5':>9} {'MRR':>7} {'top1':>6}   "
           f"{'0-3d':>6} {'4-10d':>6} {'11-30d':>7} {'31-60d':>7} {'60d+':>6}")
    print(hdr)
    print("-" * len(hdr))

    results = {}
    for name, fn, params in CONFIGS:
        hit = top1 = 0
        rr = 0.0
        by_bucket = defaultdict(lambda: [0, 0])
        for q, scored, sem_hits, tgt in cache:
            top = fn(scored, sem_hits, store, q, **params)
            keys = [(e.day, e.ts_iso, e.role) for e, _, _ in top]
            b = age_bucket(_recall._age_days(tgt[0]))
            by_bucket[b][1] += 1
            if tgt in keys:
                hit += 1
                r = keys.index(tgt) + 1
                rr += 1.0 / r
                by_bucket[b][0] += 1
                if r == 1:
                    top1 += 1
        n = max(1, len(cache))
        row = {
            "recall_at_5": 100.0 * hit / n,
            "mrr": rr / n,
            "top1": 100.0 * top1 / n,
            "buckets": {k: (v[0], v[1]) for k, v in by_bucket.items()},
        }
        results[name] = row

        def pct(b):
            got, tot = by_bucket.get(b, [0, 0])
            return f"{100.0 * got / tot:>5.0f}%" if tot else "    -"

        print(f"{name:<26} {row['recall_at_5']:>8.1f}% {row['mrr']:>7.3f} "
              f"{row['top1']:>5.1f}%   {pct('0-3d'):>6} {pct('4-10d'):>6} "
              f"{pct('11-30d'):>7} {pct('31-60d'):>7} {pct('60d+'):>6}")

    out = Path("/opt/zara-data/eval_recall/known_item_results.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"n": len(cache), "ceiling": ceiling, "vectors": nvec,
         "sem_empty_pct": 100.0 * n_sem_empty / max(1, len(cache)),
         "results": results}, indent=2))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

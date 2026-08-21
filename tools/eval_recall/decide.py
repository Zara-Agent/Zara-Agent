"""Decide: keep fusion, keep the gate, and at what settings.

Three things the first two runs left open.

1. SIGNIFICANCE. The paraphrase win is 15.0% vs 3.8%, which sounds
   decisive until you notice it is 12 hits versus 3 out of 80. Same
   queries both times, so the comparison is PAIRED and McNemar's exact
   test is the right one -- an unpaired proportion test would overstate
   the evidence by ignoring that most queries fail under both configs.

2. THE PRICE OF THE GATE. On known-item the gate helps MRR (+0.025); on
   paraphrase it costs recall (-3.8pts). Those are different units, so
   "net" needs stating explicitly rather than eyeballing.

3. A MECHANISM THAT MIGHT WIN ON BOTH. The gate is score-level: it
   suppresses one arm entirely when the other looks confident. Slot
   RESERVATION is rank-level: always give bm25's top hit a slot AND the
   vector arm's top hit a slot, then fuse for the remainder. That keeps
   the known-item answer (bm25 rank 1) without discarding the paraphrase
   answer (vector rank 1). If it works, the tension is a false choice.

Candidate caches are pickled, so re-runs are free and every config is
scored against byte-identical candidate sets.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = Path("/opt/zara")
sys.path.insert(0, str(REPO))
os.environ.setdefault("AGENT_DATA_DIR", str(REPO / ".agent_data"))

import known_item as KI                              # noqa: E402
import exploratory as EX                             # noqa: E402
from memory_layer import fusion as _fusion            # noqa: E402
from memory_layer import recall as _recall            # noqa: E402
from memory_layer.semantic import SemanticIndex       # noqa: E402
from memory_layer.store import Store                  # noqa: E402

FINAL_LIMIT = KI.FINAL_LIMIT


# ─────────────────────────────────────────────────────────────────────────
# new mechanism: slot reservation
# ─────────────────────────────────────────────────────────────────────────
def rank_reserve(scored, sem_hits, store, q, *, k=2, recency_weight=0.2,
                 n_kw=1, n_vec=1, diversify=False):
    """Reserve the top slot for each arm, fuse for the rest.

    Rank-level rather than score-level: the two arms cannot silence each
    other, so a confident-but-wrong bm25 hit costs one slot instead of
    all five, and a paraphrase whose only hope is the vector arm always
    gets seen.
    """
    out, seen = [], set()

    def push(entry, content, score):
        kk = (entry.day, entry.ts_iso, entry.role)
        if kk in seen:
            return
        seen.add(kk)
        out.append((entry, content, score))

    for entry, content, score in scored[:n_kw]:
        push(entry, content, score)

    taken = 0
    for day, ts_iso, role, cos in sem_hits:
        if taken >= n_vec:
            break
        kk = (day, ts_iso, role)
        if kk in seen:
            continue
        hit = next(((e, c, s) for e, c, s in scored
                    if (e.day, e.ts_iso, e.role) == kk), None)
        if hit is None:
            entry = store.get_entry(day, ts_iso, role)
            if entry is None:
                continue
            content = store.get_content(day, ts_iso, role)
            if not content:
                continue
            if not _recall._filter_candidates([(entry, content, 0.0)], q):
                continue
            hit = (entry, content, cos)
        push(*hit)
        taken += 1

    if len(out) < FINAL_LIMIT:
        rest = KI.rank_fusion(scored, sem_hits, store, q, k=k,
                              recency_weight=recency_weight,
                              diversify=diversify)
        for entry, content, score in rest:
            if len(out) >= FINAL_LIMIT:
                break
            push(entry, content, score)
    return out[:FINAL_LIMIT]


CONFIGS = list(KI.CONFIGS) + [
    ("reserve1+1_k2rec0.2", rank_reserve, dict()),
    ("reserve2+1_k2rec0.2", rank_reserve, dict(n_kw=2, n_vec=1)),
    ("reserve1+2_k2rec0.2", rank_reserve, dict(n_kw=1, n_vec=2)),
    ("reserve2+2_k2rec0.2", rank_reserve, dict(n_kw=2, n_vec=2)),
]


# ─────────────────────────────────────────────────────────────────────────
def build_cache(store, targets, timeout, path: Path):
    if path.exists():
        try:
            return pickle.loads(path.read_bytes())
        except Exception:
            pass
    cache = []
    for entry, content, q in targets:
        kws = _recall.extract_keywords(q)
        if not kws:
            continue
        scored = store.relevance_search(
            " ".join(kws), limit=max(KI.CAND_LIMIT, FINAL_LIMIT * 4))
        scored = _recall._filter_candidates(scored, q)
        try:
            sem = store.semantic.search(q, limit=FINAL_LIMIT * 3,
                                        timeout=timeout) or []
        except Exception:
            sem = []
        cache.append((q, scored, sem, (entry.day, entry.ts_iso, entry.role)))
    path.write_bytes(pickle.dumps(cache))
    return cache


def hits_vector(store, cache, fn, params):
    """Per-query 0/1 hit list -- needed for a PAIRED test."""
    v, ranks = [], []
    for q, scored, sem, tgt in cache:
        top = fn(scored, sem, store, q, **params)
        keys = [(e.day, e.ts_iso, e.role) for e, _, _ in top]
        if tgt in keys:
            v.append(1)
            ranks.append(keys.index(tgt) + 1)
        else:
            v.append(0)
            ranks.append(0)
    return v, ranks


def mcnemar(a, b):
    """Exact two-sided McNemar on paired 0/1 outcomes. Returns (b01, b10, p)."""
    b01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)   # b gained
    b10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)   # b lost
    n = b01 + b10
    if n == 0:
        return b01, b10, 1.0
    from math import comb
    k = min(b01, b10)
    tail = sum(comb(n, i) for i in range(0, k + 1))
    p = min(1.0, 2.0 * tail / (2.0 ** n))
    return b01, b10, p


def summarize(store, cache, label):
    n = max(1, len(cache))
    rows = {}
    for name, fn, params in CONFIGS:
        v, ranks = hits_vector(store, cache, fn, params)
        mrr = sum(1.0 / r for r in ranks if r) / n
        rows[name] = {
            "v": v,
            "recall": 100.0 * sum(v) / n,
            "hits": sum(v),
            "mrr": mrr,
            "top1": 100.0 * sum(1 for r in ranks if r == 1) / n,
        }
    print(f"\n=== {label}  (n={len(cache)}) ===")
    print(f"{'config':<26} {'recall@5':>9} {'hits':>5} {'MRR':>7} {'top1':>6}")
    print("-" * 58)
    for name in rows:
        r = rows[name]
        print(f"{name:<26} {r['recall']:>8.1f}% {r['hits']:>5} "
              f"{r['mrr']:>7.3f} {r['top1']:>5.1f}%")
    return rows


PAIRS = [
    ("old_blend_LIVE", "rrf_k2+rec0.2"),
    ("keyword_only", "rrf_k2+rec0.2"),
    ("rrf_k2+rec0.2", "gate1.2+rrf_k2+rec0.2"),
    ("rrf_k60+rec1.0+mmr", "rrf_k2+rec0.2"),
    ("rrf_k2+rec0.2", "reserve1+1_k2rec0.2"),
    ("old_blend_LIVE", "reserve1+1_k2rec0.2"),
]


def main():
    store = Store(base_dir=KI.MEM)
    store.semantic = SemanticIndex(KI.MEM, ollama_url=KI.OLLAMA)

    ki_targets = KI.sample_targets(store)
    para_targets = EX.build_paraphrase(store, ki_targets)

    shapes = {}
    # The 0.6s-vs-15s comparison must run in SEPARATE processes. Both caches
    # were once built in one process, and SemanticIndex now caches query
    # embeddings -- so the 0.6s pass hit vectors the 15s pass had already
    # embedded and the timeout appeared to cost nothing (+0.0%). It does not:
    # measured cold, the 0.6s budget costs 7.5 points of paraphrase recall.
    # Pass EVAL_ONE_TIMEOUT=0.6 (or 15) to run a single arm per process.
    only = os.environ.get("EVAL_ONE_TIMEOUT")
    variants = (("armPRESENT", 15.0), ("armLIVE0.6", 0.6))
    if only:
        want = float(only)
        variants = tuple(v for v in variants if v[1] == want)
        if not variants:
            raise SystemExit(f"EVAL_ONE_TIMEOUT={only!r} is not 0.6 or 15")
    for tname, timeout in variants:
        shapes[f"known-item/{tname}"] = build_cache(
            store, ki_targets, timeout, HERE / f"c_ki_{tname}.pkl")
        shapes[f"paraphrase/{tname}"] = build_cache(
            store, para_targets, timeout, HERE / f"c_para_{tname}.pkl")

    allrows = {}
    for label, cache in shapes.items():
        empty = sum(1 for _q, _s, sem, _t in cache if not sem)
        print(f"\n[{label}] empty vector arm: {empty}/{len(cache)} "
              f"({100.0 * empty / max(1, len(cache)):.0f}%)")
        allrows[label] = summarize(store, cache, label)

    print("\n" + "=" * 74)
    print("PAIRED SIGNIFICANCE (exact McNemar, same queries both sides)")
    print("=" * 74)
    for label in ("known-item/armPRESENT", "paraphrase/armPRESENT"):
        rows = allrows[label]
        print(f"\n{label}")
        for a, b in PAIRS:
            if a not in rows or b not in rows:
                continue
            g, l, p = mcnemar(rows[a]["v"], rows[b]["v"])
            sig = "***" if p < 0.01 else "**" if p < 0.05 else "ns"
            print(f"  {a:<24} -> {b:<24} "
                  f"gained {g:>2} lost {l:>2}  p={p:.4f} {sig}")

    print("\n" + "=" * 74)
    print("TRADE-OFF: known-item cost vs paraphrase gain (arm present)")
    print("=" * 74)
    ki, pa = allrows["known-item/armPRESENT"], allrows["paraphrase/armPRESENT"]
    base = "old_blend_LIVE"
    print(f"{'config':<26} {'known dR':>9} {'known dMRR':>11} "
          f"{'para dR':>9} {'para dMRR':>10}")
    print("-" * 70)
    for name in ki:
        print(f"{name:<26} "
              f"{ki[name]['recall'] - ki[base]['recall']:>+8.1f}% "
              f"{ki[name]['mrr'] - ki[base]['mrr']:>+11.3f} "
              f"{pa[name]['recall'] - pa[base]['recall']:>+8.1f}% "
              f"{pa[name]['mrr'] - pa[base]['mrr']:>+10.3f}")

    print("\n" + "=" * 74)
    print("COST OF THE 0.6s TIMEOUT (how much of the win it eats)")
    print("=" * 74)
    have_both = all(f"{s}/{t}" in allrows
                    for s in ("known-item", "paraphrase")
                    for t in ("armPRESENT", "armLIVE0.6"))
    if not have_both:
        print("  skipped: only one timeout arm was built in this process.")
        print("  Run each arm in its OWN process (EVAL_ONE_TIMEOUT=0.6 / =15)")
        print("  and compare the two outputs -- the query-embed cache is")
        print("  process-local, so building both here makes the slower arm")
        print("  look free. Measured cold in separate processes: the 0.6s")
        print("  budget leaves the vector arm empty on 21-57% of queries")
        print("  (load-dependent) and cost 1.2-7.5pts of paraphrase recall.")
    else:
        for shape in ("known-item", "paraphrase"):
            hi = allrows[f"{shape}/armPRESENT"]
            lo = allrows[f"{shape}/armLIVE0.6"]
            print(f"\n{shape}: {'config':<24} {'arm present':>12} "
                  f"{'live 0.6s':>11} {'lost':>8}")
            for name in ("old_blend_LIVE", "rrf_k2+rec0.2",
                         "reserve1+1_k2rec0.2"):
                if name in hi and name in lo:
                    print(f"{'':<9} {name:<24} {hi[name]['recall']:>11.1f}% "
                          f"{lo[name]['recall']:>10.1f}% "
                          f"{lo[name]['recall'] - hi[name]['recall']:>+7.1f}%")

    out = {k: {n: {kk: vv for kk, vv in r.items() if kk != "v"}
               for n, r in rows.items()} for k, rows in allrows.items()}
    (HERE / "decide_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nwrote {HERE / 'decide_results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

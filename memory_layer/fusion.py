"""memory_layer/fusion.py — the MAG fusion & rerank stage.

This is §6 of ``docs/mag_architecture.md``, which described the stage in
the present tense but was never actually built. What ran instead was
``recall._merge_semantic``: a single hand-tuned constant,

    score += 2.5 * cos

with the 2.5 chosen by eye because keyword scores "land roughly in 0..4".
That is the bug this module exists to remove. Each retrieval arm scores on
its own scale — bm25 is unbounded and lower-is-better, cosine is 0..1, fact
relevance is a token-overlap count — so adding raw numbers lets whichever
arm happens to have the widest numeric range dominate, no matter how
confident it actually is. Any drift in bm25 scaling silently re-weights the
entire memory system, with nothing to alert on.

Three stages, in order:

1. **Reciprocal Rank Fusion.** Throw the scores away, keep only the RANKS.
   An arm's 1st hit is worth the same wherever that arm's numbers happen to
   sit, so the arms become directly comparable and the fusion has no magic
   constant to drift. Agreement is what gets rewarded: a turn found 3rd by
   keyword and 2nd by vector outranks one found 1st by a single arm.

2. **Recency.** Two memories can be equally on-topic and the newer one is
   usually the one meant. Applied as a multiplicative factor over the RRF
   score.

3. **MMR.** Zara's history repeats itself — the same question gets asked
   across many days and each near-copy is an equally good keyword match, so
   an un-diversified top-5 can be five phrasings of one conversation and the
   context block says only one thing. Maximal Marginal Relevance trades a
   little relevance for coverage.

No numpy (the Pi install is lean) and no I/O — everything here is pure and
deterministic, so it is testable without Ollama, a store, or a network.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable, Hashable, Iterable, Mapping, Optional, Sequence

# Defaults come from the "Zara-Specific Tuning Knobs" table in
# docs/mag_architecture.md so the doc and the code cannot drift apart.
RRF_K = 60
MMR_LAMBDA = 0.7
RECENCY_HALF_LIFE_DAYS = 30.0
RECENCY_WEIGHT = 1.0


# ---------------------------------------------------------------------------
# 1. reciprocal rank fusion
# ---------------------------------------------------------------------------

def reciprocal_rank_fusion(
    ranked_lists: Mapping[str, Sequence[Hashable]],
    *,
    k: int = RRF_K,
    weights: Optional[Mapping[str, float]] = None,
) -> dict[Hashable, float]:
    """Fuse several ranked lists into one score map.

    ``ranked_lists`` maps an arm name ("keyword", "vector", "facts") to that
    arm's results, best-first. Every arm contributes ``w / (k + rank)`` for
    each key, rank being 1-based.

    ``k`` damps the head: with k=60 the gap between rank 1 and rank 2 is
    small, so two arms that merely AGREE on a document beat one arm that is
    very sure about it alone. That is the property we want — the arms have
    uncorrelated failure modes, so consensus is the real signal.

    Keys missing from an arm simply score 0 from it; no arm is required to
    return the same set, or the same number, of results.
    """
    if k < 0:
        raise ValueError("rrf k must be >= 0")
    out: dict[Hashable, float] = {}
    for arm, keys in (ranked_lists or {}).items():
        w = 1.0 if weights is None else float(weights.get(arm, 1.0))
        if w == 0.0:
            continue
        seen: set[Hashable] = set()
        rank = 0
        for key in keys or ():
            if key in seen:       # an arm must not vote twice for one key
                continue
            seen.add(key)
            rank += 1
            out[key] = out.get(key, 0.0) + w / (k + rank)
    return out


# ---------------------------------------------------------------------------
# 2. recency
# ---------------------------------------------------------------------------

def recency_factor(
    age_days: float,
    *,
    half_life_days: float = RECENCY_HALF_LIFE_DAYS,
    mode: str = "boost",
    weight: float = RECENCY_WEIGHT,
) -> float:
    """Multiplier for a memory ``age_days`` old.

    ``half_life_days`` is a true half-life: at exactly that age the decay
    term is 0.5. (The architecture doc wrote this as ``exp(-days/30)``,
    whose half-life is actually 30·ln2 ≈ 20.8 days — the formula and the
    knob labelled "recency half-life: 30 days" disagreed with each other.
    A named half-life is the one that survives being read six months later.)

    Two modes:

    ``boost`` (default)
        ``1 + weight · 2^(-age/half_life)``. Ranges over (1, 1+weight]. Old
        memories keep their full relevance and recent ones are lifted.

    ``decay``
        ``2^(-age/half_life)``, the doc's literal reading. Available for
        A/B, but NOT the default: it multiplies an old memory's score toward
        zero, so a perfect match from three months ago loses to a mediocre
        one from yesterday. For a bot whose whole selling point is
        long-horizon recall, that is the wrong failure. The reason
        "why did the ollama update break embeddings" must still be findable
        in November is the entire point of having a memory layer.

    Future dates (clock skew, a turn written a second ago) clamp to age 0.
    """
    if half_life_days <= 0:
        raise ValueError("half_life_days must be > 0")
    age = max(0.0, float(age_days))
    decay = 2.0 ** (-age / half_life_days)
    if mode == "decay":
        return decay
    if mode == "boost":
        return 1.0 + weight * decay
    raise ValueError(f"unknown recency mode {mode!r}")


def apply_recency(
    scores: Mapping[Hashable, float],
    ages_days: Mapping[Hashable, float],
    *,
    half_life_days: float = RECENCY_HALF_LIFE_DAYS,
    mode: str = "boost",
    weight: float = RECENCY_WEIGHT,
) -> dict[Hashable, float]:
    """Apply :func:`recency_factor` across a score map. Keys with no known
    age are treated as age 0 only in ``boost`` mode (where that is the
    neutral-to-generous choice); in ``decay`` mode an unknown age must not
    silently zero a result, so it is also treated as 0."""
    return {
        key: s * recency_factor(
            float(ages_days.get(key, 0.0)),
            half_life_days=half_life_days, mode=mode, weight=weight)
        for key, s in (scores or {}).items()
    }


# ---------------------------------------------------------------------------
# 3. maximal marginal relevance
# ---------------------------------------------------------------------------

_TOKEN_RX = re.compile(r"[a-z0-9]+")


def token_set(text: str) -> frozenset[str]:
    return frozenset(_TOKEN_RX.findall((text or "").lower()))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    """Similarity fallback for when we have no vectors — which is most of
    the time, since the vector arm only covers turns that were embedded."""
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if not inter:
        return 0.0
    return inter / len(a | b)


def mmr_select(
    keys: Sequence[Hashable],
    scores: Mapping[Hashable, float],
    similarity: Callable[[Hashable, Hashable], float],
    *,
    limit: int,
    lambda_: float = MMR_LAMBDA,
) -> list[Hashable]:
    """Greedy MMR: repeatedly take the candidate maximising

        λ·relevance(d) − (1−λ)·max_{s∈selected} similarity(d, s)

    λ=1 is pure relevance (no diversification); λ=0 is pure novelty.
    The default 0.7 keeps relevance in charge while breaking up runs of
    near-identical turns.

    Relevance is normalised to 0..1 first, because the penalty term is a
    similarity in 0..1 and subtracting one from the other is only meaningful
    on a shared scale — the same category of bug this module was written to
    remove, so it would be embarrassing to reintroduce it here.

    Normalisation is by the MAXIMUM, not min-max. Min-max pins the lowest
    candidate at exactly 0.0, so the least-relevant item can never be
    selected however novel it is — which defeats the point of running MMR at
    all. Min-max also stretches whatever range it is given to the full 0..1,
    and RRF scores are deliberately compressed (1/61 vs 1/63 is a 3% spread),
    so it would inflate a hair's-breadth rank difference into a decisive one
    and let relevance swamp the diversity term. Dividing by the max keeps the
    ratios RRF actually produced.
    """
    if limit <= 0 or not keys:
        return []
    if not 0.0 <= lambda_ <= 1.0:
        raise ValueError("lambda_ must be in [0, 1]")

    pool = [k for k in keys if k in scores]
    if not pool:
        return []
    hi = max(scores[k] for k in pool)
    rel = {k: (scores[k] / hi if hi > 0 else 1.0) for k in pool}

    # Deterministic tie-break: the incoming order (already best-first).
    order = {k: i for i, k in enumerate(pool)}
    selected: list[Hashable] = []
    remaining = list(pool)
    while remaining and len(selected) < limit:
        best, best_val = None, None
        for cand in remaining:
            if selected:
                penalty = max(similarity(cand, s) for s in selected)
            else:
                penalty = 0.0
            val = lambda_ * rel[cand] - (1.0 - lambda_) * penalty
            if best_val is None or val > best_val + 1e-12 or (
                    abs(val - best_val) <= 1e-12 and order[cand] < order[best]):
                best, best_val = cand, val
        selected.append(best)
        remaining.remove(best)
    return selected


# ---------------------------------------------------------------------------
# the whole stage
# ---------------------------------------------------------------------------

@dataclass
class FusionInput:
    """One arm's contribution plus the metadata fusion needs."""
    ranked: Mapping[str, Sequence[Hashable]]
    contents: Mapping[Hashable, str] = field(default_factory=dict)
    ages_days: Mapping[Hashable, float] = field(default_factory=dict)
    vectors: Mapping[Hashable, Sequence[float]] = field(default_factory=dict)


@dataclass
class FusedHit:
    key: Hashable
    score: float
    arms: tuple[str, ...]
    rank: int


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


def fuse(
    inp: FusionInput,
    *,
    limit: int = 5,
    k: int = RRF_K,
    weights: Optional[Mapping[str, float]] = None,
    half_life_days: float = RECENCY_HALF_LIFE_DAYS,
    recency_mode: str = "boost",
    recency_weight: float = RECENCY_WEIGHT,
    lambda_: float = MMR_LAMBDA,
    diversify: bool = True,
) -> list[FusedHit]:
    """Run RRF → recency → MMR and return the final ``limit`` hits.

    Pure and deterministic: same input, same output, no clock and no I/O.
    Ages are passed in rather than computed here precisely so that the
    stage stays testable.
    """
    fused = reciprocal_rank_fusion(inp.ranked, k=k, weights=weights)
    if not fused:
        return []
    fused = apply_recency(
        fused, inp.ages_days, half_life_days=half_life_days,
        mode=recency_mode, weight=recency_weight)

    # which arms voted for each key — useful in logs and worth surfacing
    arms_by_key: dict[Hashable, list[str]] = {}
    for arm, keys in (inp.ranked or {}).items():
        for key in keys or ():
            if key in fused and arm not in arms_by_key.setdefault(key, []):
                arms_by_key[key].append(arm)

    ordered = sorted(fused, key=lambda key: (-fused[key], str(key)))

    if diversify and limit < len(ordered):
        toks = {key: token_set(inp.contents.get(key, "")) for key in ordered}

        def sim(a: Hashable, b: Hashable) -> float:
            va, vb = inp.vectors.get(a), inp.vectors.get(b)
            if va and vb:
                return _cosine(va, vb)
            return jaccard(toks[a], toks[b])

        # Diversify over a bounded candidate pool: MMR is O(n²·limit) and the
        # tail of the RRF list is noise anyway.
        pool = ordered[: max(limit * 6, 24)]
        chosen = mmr_select(pool, fused, sim, limit=limit, lambda_=lambda_)
    else:
        chosen = ordered[:limit]

    return [
        FusedHit(key=key, score=fused[key],
                 arms=tuple(arms_by_key.get(key, ())), rank=i + 1)
        for i, key in enumerate(chosen)
    ]


def explain(hits: Iterable[FusedHit]) -> str:
    """One-line-per-hit debug rendering, for logs and the eval harness."""
    return "\n".join(
        f"{h.rank}. score={h.score:.5f} arms={'+'.join(h.arms) or '-'} {h.key!r}"
        for h in hits
    )

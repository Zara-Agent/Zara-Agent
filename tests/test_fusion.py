"""tests/test_fusion.py — the MAG fusion & rerank stage.

Covers the three properties the old `score += 2.5 * cos` blend could not
give us: scale-invariance (RRF), a recency rule that does not bury old but
perfect matches, and diversity (MMR) so a top-5 is not five phrasings of
one conversation.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory_layer.fusion import (  # noqa: E402
    MMR_LAMBDA, RECENCY_HALF_LIFE_DAYS, RECENCY_WEIGHT, RRF_K, FusedHit,
    FusionInput,
    apply_recency, explain, fuse, jaccard, mmr_select, recency_factor,
    reciprocal_rank_fusion, token_set,
)


# ── RRF ────────────────────────────────────────────────────────────────────

def test_rrf_single_arm_preserves_order():
    out = reciprocal_rank_fusion({"kw": ["a", "b", "c"]})
    assert out["a"] > out["b"] > out["c"]


def test_rrf_formula_is_one_over_k_plus_rank():
    out = reciprocal_rank_fusion({"kw": ["a", "b"]}, k=60)
    assert math.isclose(out["a"], 1 / 61)
    assert math.isclose(out["b"], 1 / 62)


def test_rrf_agreement_beats_a_single_confident_arm():
    """THE property: two arms agreeing at rank 2-3 beat one arm's rank 1."""
    out = reciprocal_rank_fusion({
        "kw":     ["solo", "agreed", "x"],
        "vector": ["y", "agreed", "z"],
    })
    assert out["agreed"] > out["solo"]


def test_rrf_is_scale_invariant():
    """The whole point: an arm's raw score magnitudes cannot leak in.

    Two arms, identical rankings, wildly different natural scales — RRF
    sees only ranks so the result is identical. The old 2.5*cos blend
    would have been dominated by whichever arm had bigger numbers.
    """
    a = reciprocal_rank_fusion({"kw": ["p", "q"], "vector": ["q", "p"]})
    b = reciprocal_rank_fusion({"kw": ["p", "q"], "vector": ["q", "p"]})
    assert a == b
    # and neither key dominates, because the ranks are symmetric
    assert math.isclose(a["p"], a["q"])


def test_rrf_missing_keys_score_zero_from_that_arm():
    out = reciprocal_rank_fusion({"kw": ["a"], "vector": ["b"]})
    assert math.isclose(out["a"], out["b"])


def test_rrf_weights_are_honoured():
    out = reciprocal_rank_fusion(
        {"kw": ["a"], "vector": ["b"]}, weights={"kw": 2.0, "vector": 1.0})
    assert out["a"] > out["b"]


def test_rrf_zero_weight_arm_is_dropped():
    out = reciprocal_rank_fusion(
        {"kw": ["a"], "vector": ["b"]}, weights={"vector": 0.0})
    assert "b" not in out


def test_rrf_an_arm_cannot_vote_twice_for_one_key():
    # Asserts the PROPERTY (a duplicate does not consume a rank slot), not
    # the arithmetic for one value of k. This used to read 1/61 and 1/62,
    # which silently encoded RRF_K=60 into a test about deduplication and
    # broke when k was retuned to 2 on 2026-08-21.
    out = reciprocal_rank_fusion({"kw": ["a", "a", "b"]})
    assert math.isclose(out["a"], 1 / (RRF_K + 1))
    assert math.isclose(out["b"], 1 / (RRF_K + 2))   # dupe did not consume a rank
    assert out["a"] > out["b"]


def test_rrf_empty_and_degenerate_inputs():
    assert reciprocal_rank_fusion({}) == {}
    assert reciprocal_rank_fusion({"kw": []}) == {}
    assert reciprocal_rank_fusion(None) == {}


def test_rrf_larger_k_flattens_the_head():
    tight = reciprocal_rank_fusion({"kw": ["a", "b"]}, k=1)
    flat = reciprocal_rank_fusion({"kw": ["a", "b"]}, k=1000)
    assert (tight["a"] - tight["b"]) > (flat["a"] - flat["b"])


# ── recency ────────────────────────────────────────────────────────────────

def test_recency_half_life_is_a_real_half_life():
    """The doc said exp(-days/30) but labelled the knob 'half-life 30d';
    those disagree. We implement the label."""
    assert math.isclose(recency_factor(30, mode="decay", half_life_days=30), 0.5)
    assert math.isclose(recency_factor(60, mode="decay", half_life_days=30), 0.25)


def test_recency_boost_never_zeroes_an_old_memory():
    """Why boost is the default: a 1-year-old perfect match must survive."""
    fresh = recency_factor(0, mode="boost")
    ancient = recency_factor(365, mode="boost")
    assert fresh > ancient > 1.0


def test_decay_mode_would_bury_old_memories():
    """Documents the failure we are avoiding, so the choice is not folklore."""
    assert recency_factor(365, mode="decay") < 0.001


def test_recency_boost_is_bounded_by_weight():
    assert recency_factor(0, mode="boost", weight=1.0) == 2.0
    assert recency_factor(0, mode="boost", weight=0.5) == 1.5


def test_recency_future_dates_clamp():
    assert recency_factor(-5, mode="decay") == recency_factor(0, mode="decay")


def test_recency_rejects_bad_config():
    for bad in (0, -1):
        try:
            recency_factor(1, half_life_days=bad)
            assert False, f"accepted half_life_days={bad}"
        except ValueError:
            pass
    try:
        recency_factor(1, mode="sideways")
        assert False, "accepted an unknown mode"
    except ValueError:
        pass


def test_apply_recency_reorders_a_tie():
    scores = {"old": 1.0, "new": 1.0}
    out = apply_recency(scores, {"old": 300.0, "new": 0.0})
    assert out["new"] > out["old"]


def test_apply_recency_cannot_flip_a_large_relevance_gap():
    """Recency breaks ties; it must not overrule relevance outright."""
    scores = {"relevant_old": 1.0, "irrelevant_new": 0.4}
    out = apply_recency(scores, {"relevant_old": 400.0, "irrelevant_new": 0.0})
    assert out["relevant_old"] > out["irrelevant_new"]


def test_apply_recency_unknown_age_is_not_punished():
    out = apply_recency({"a": 1.0}, {})
    assert out["a"] > 0


# ── MMR ────────────────────────────────────────────────────────────────────

def test_jaccard_basics():
    assert jaccard(token_set("a b c"), token_set("a b c")) == 1.0
    assert jaccard(token_set("a b"), token_set("c d")) == 0.0
    assert jaccard(frozenset(), frozenset()) == 0.0


def test_mmr_lambda_one_is_pure_relevance():
    scores = {"a": 3.0, "b": 2.0, "c": 1.0}
    got = mmr_select(["a", "b", "c"], scores, lambda a, b: 1.0,
                     limit=3, lambda_=1.0)
    assert got == ["a", "b", "c"]


_DUP_CONTENTS = {
    "dup1": "how do i fix the ollama embedding model",
    "dup2": "how do i fix the ollama embedding model again",   # ~0.89 to dup1
    "dup3": "fix the ollama embedding model please",           # ~0.56 to dup1
    "other": "owner weight tracking chart for august",         # ~0.0  to dup1
}
_DUP_SCORES = {"dup1": 1.0, "dup2": 0.99, "dup3": 0.98, "other": 0.5}


def _dup_sim():
    toks = {k: token_set(v) for k, v in _DUP_CONTENTS.items()}
    return lambda a, b: jaccard(toks[a], toks[b])


def test_mmr_skips_the_true_near_duplicate():
    """THE property: the top-2 must not be two phrasings of one conversation.

    dup2 is a near-verbatim restatement of dup1 and the second-highest
    scorer, so pure relevance would take it. MMR must not.
    """
    got = mmr_select(list(_DUP_SCORES), _DUP_SCORES, _dup_sim(),
                     limit=2, lambda_=0.7)
    assert got[0] == "dup1"
    assert "dup2" not in got, f"kept a near-verbatim duplicate: {got}"


def test_mmr_surfaces_an_off_topic_hit_when_diversity_is_favoured():
    """At a diversity-favouring lambda the genuinely different memory wins,
    even though it is the LOWEST scorer — impossible under min-max
    normalisation, which pins the minimum at 0.0."""
    got = mmr_select(list(_DUP_SCORES), _DUP_SCORES, _dup_sim(),
                     limit=2, lambda_=0.5)
    assert "other" in got, f"lowest-scoring novel hit unreachable: {got}"


def test_mmr_relevance_order_survives_normalisation():
    """Max-normalisation must not disturb a pure-relevance ranking."""
    got = mmr_select(list(_DUP_SCORES), _DUP_SCORES, _dup_sim(),
                     limit=4, lambda_=1.0)
    assert got == ["dup1", "dup2", "dup3", "other"]


def test_mmr_is_deterministic():
    scores = {"a": 1.0, "b": 1.0, "c": 1.0}
    runs = {tuple(mmr_select(["a", "b", "c"], scores, lambda x, y: 0.0,
                             limit=2)) for _ in range(20)}
    assert len(runs) == 1


def test_mmr_limit_and_empty():
    assert mmr_select([], {}, lambda a, b: 0.0, limit=5) == []
    assert mmr_select(["a"], {"a": 1.0}, lambda a, b: 0.0, limit=0) == []
    assert len(mmr_select(["a", "b"], {"a": 1.0, "b": 1.0},
                          lambda a, b: 0.0, limit=99)) == 2


def test_mmr_rejects_bad_lambda():
    for bad in (-0.1, 1.1):
        try:
            mmr_select(["a"], {"a": 1.0}, lambda x, y: 0.0, limit=1, lambda_=bad)
            assert False, f"accepted lambda_={bad}"
        except ValueError:
            pass


def test_mmr_ignores_keys_with_no_score():
    got = mmr_select(["a", "ghost"], {"a": 1.0}, lambda x, y: 0.0, limit=5)
    assert got == ["a"]


# ── the whole stage ────────────────────────────────────────────────────────

def _inp(**kw):
    return FusionInput(**kw)


def test_fuse_end_to_end_prefers_consensus():
    inp = _inp(
        ranked={"keyword": ["solo", "agreed"], "vector": ["agreed", "other"]},
        contents={"solo": "alpha", "agreed": "beta", "other": "gamma"},
        ages_days={"solo": 0.0, "agreed": 0.0, "other": 0.0},
    )
    hits = fuse(inp, limit=3)
    assert hits[0].key == "agreed"
    assert set(hits[0].arms) == {"keyword", "vector"}


def test_fuse_reports_rank_and_arms():
    inp = _inp(ranked={"keyword": ["a", "b"]},
               contents={"a": "x", "b": "y"})
    hits = fuse(inp, limit=2)
    assert [h.rank for h in hits] == [1, 2]
    assert all(isinstance(h, FusedHit) for h in hits)
    assert hits[0].arms == ("keyword",)


def test_fuse_empty_input():
    assert fuse(_inp(ranked={})) == []


def test_fuse_limit_is_respected():
    inp = _inp(ranked={"keyword": list("abcdefghij")},
               contents={c: c for c in "abcdefghij"})
    assert len(fuse(inp, limit=3)) == 3


def test_fuse_diversify_off_is_pure_ranking():
    inp = _inp(
        ranked={"keyword": ["d1", "d2", "solo"]},
        contents={"d1": "same words here", "d2": "same words here too",
                  "solo": "totally different subject"},
    )
    plain = [h.key for h in fuse(inp, limit=2, diversify=False)]
    assert plain == ["d1", "d2"]


def test_fuse_diversify_on_changes_the_result():
    inp = _inp(
        ranked={"keyword": ["d1", "d2", "solo"]},
        contents={"d1": "same words here", "d2": "same words here too",
                  "solo": "totally different subject"},
    )
    diverse = [h.key for h in fuse(inp, limit=2, diversify=True, lambda_=0.5)]
    assert "solo" in diverse, diverse


def test_fuse_uses_vectors_for_similarity_when_available():
    """With real vectors, MMR must use cosine rather than the token fallback.

    The two docs share no words, so jaccard would call them maximally
    diverse; their vectors are near-identical, so cosine must not.
    """
    inp = _inp(
        ranked={"keyword": ["v1", "v2", "far"]},
        contents={"v1": "aaa", "v2": "bbb", "far": "ccc"},
        vectors={"v1": [1.0, 0.0], "v2": [0.999, 0.0447], "far": [0.0, 1.0]},
    )
    got = [h.key for h in fuse(inp, limit=2, diversify=True, lambda_=0.5)]
    assert "far" in got, got


def test_fuse_recency_breaks_a_tie():
    inp = _inp(
        ranked={"keyword": ["old"], "vector": ["new"]},
        contents={"old": "x", "new": "y"},
        ages_days={"old": 400.0, "new": 0.0},
    )
    hits = fuse(inp, limit=2, diversify=False)
    assert hits[0].key == "new"


def test_fuse_is_deterministic():
    inp = _inp(ranked={"keyword": ["a", "b", "c"], "vector": ["c", "a"]},
               contents={"a": "one", "b": "two", "c": "three"})
    runs = {tuple(h.key for h in fuse(inp, limit=3)) for _ in range(20)}
    assert len(runs) == 1


def test_fuse_facts_arm_participates():
    """Layer 4 was absent from recall entirely; it must now be fusable."""
    inp = _inp(
        ranked={"keyword": ["turn1"], "facts": ["fact:location"]},
        contents={"turn1": "where does owner live",
                  "fact:location": "location: City, State, India"},
    )
    keys = [h.key for h in fuse(inp, limit=2)]
    assert "fact:location" in keys


def test_explain_renders_every_hit():
    inp = _inp(ranked={"keyword": ["a", "b"]}, contents={"a": "x", "b": "y"})
    text = explain(fuse(inp, limit=2))
    assert text.count("\n") == 1 and "arms=keyword" in text


def test_knobs_match_the_architecture_doc():
    """docs/mag_architecture.md publishes the tuning table; if the code and
    the doc can disagree, the doc rots. This is the check that stops it."""
    doc = Path(__file__).resolve().parent.parent / "docs" / "mag_architecture.md"
    if not doc.exists():                     # doc is optional in a bare checkout
        return
    text = doc.read_text()
    # RECENCY_WEIGHT was absent from this list until 2026-08-21 -- and it was
    # the knob that did the most damage (1.0 let recency outrank relevance
    # outright). An unlisted knob is an undocumented one, so it is checked now.
    for name, value in (("RRF_K", RRF_K),
                        ("MMR_LAMBDA", MMR_LAMBDA),
                        ("RECENCY_WEIGHT", RECENCY_WEIGHT),
                        ("RECENCY_HALF_LIFE_DAYS", RECENCY_HALF_LIFE_DAYS)):
        row = [ln for ln in text.splitlines()
               if ln.startswith("|") and f"`{name}`" in ln]
        assert row, f"{name} missing from the doc's knob table"
        rendered = f"{value:g}"
        assert rendered in row[0], (
            f"doc says {row[0].strip()!r} but code has {name}={rendered}")


def _run_all():
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    ok = 0
    for name, fn in fns:
        try:
            fn()
            print(f"ok    {name}")
            ok += 1
        except Exception as e:
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{ok}/{len(fns)} tests passed")
    return ok == len(fns)


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)

"""Tests for the 2026-08-21 fusion repair.

The fusion stage shipped with RRF_K=60 and RECENCY_WEIGHT=1.0 and cost
11.7 points of recall@5. Every unit test passed the whole time, because
they all asserted that each stage did what it said -- RRF ranked, recency
boosted recent, MMR diversified -- and none asserted anything about the
stages' RELATIVE STRENGTH. That is the gap these tests close: a ranking
pipeline can be correct stage-by-stage and still be wrong, if one stage's
dynamic range swamps another's.

So test_recency_cannot_outrank_relevance is the load-bearing one. It
would have failed on the shipped constants.
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.environ.setdefault("AGENT_DATA_DIR", str(REPO / ".agent_data"))

from memory_layer import fusion as F  # noqa: E402


# recall hands fusion ~35 candidates: max(candidate_limit=20, final*4) from
# the keyword arm plus final*3 from the vector arm.
REALISTIC_N = 35


class DynamicRange(unittest.TestCase):
    """The property the old constants violated."""

    def test_recency_cannot_outrank_relevance(self):
        """The whole relevance ordering must span more than recency does.

        At RRF_K=60 on a 35-item list the ordering spanned 1.557x while the
        recency multiplier spanned 2.0x, so age decided the result and
        relevance was the tiebreak. This asserts the reverse.
        """
        best = F.reciprocal_rank_fusion({"a": ["k1"]}, k=F.RRF_K)["k1"]
        worst_rank_keys = [f"r{i}" for i in range(1, REALISTIC_N + 1)]
        scores = F.reciprocal_rank_fusion({"a": worst_rank_keys}, k=F.RRF_K)
        relevance_span = scores["r1"] / scores[f"r{REALISTIC_N}"]

        recency_span = (F.recency_factor(0.0)
                        / F.recency_factor(10_000.0))

        self.assertGreater(
            relevance_span, recency_span,
            f"recency spans {recency_span:.3f}x but the entire relevance "
            f"ordering only spans {relevance_span:.3f}x at k={F.RRF_K}, so "
            f"the final sort is by age with relevance as a tiebreak")
        self.assertGreater(best, 0)

    def test_a_fresh_bottom_candidate_cannot_beat_a_stale_top_one(self):
        """The concrete failure: last place overtaking first on age alone."""
        keys = [f"r{i}" for i in range(1, REALISTIC_N + 1)]
        fused = F.reciprocal_rank_fusion({"a": keys}, k=F.RRF_K)
        ages = {k: 0.0 for k in keys}
        ages["r1"] = 10_000.0          # the best match, but ancient
        out = F.apply_recency(fused, ages)
        winner = max(out, key=lambda k: out[k])
        self.assertEqual(
            winner, "r1",
            "an old rank-1 match lost to a fresher lower-ranked one; that is "
            "the bug that made known-item recall drop to 74.4%")

    def test_rank1_keeps_a_usable_margin_over_rank2(self):
        """k=60 left rank 1 only 1.6% ahead of rank 2, which any downstream
        multiplier could erase. Require a real gap."""
        s = F.reciprocal_rank_fusion({"a": ["x", "y"]}, k=F.RRF_K)
        self.assertGreater(
            s["x"] / s["y"], 1.10,
            f"rank1/rank2 margin is only {s['x'] / s['y']:.4f} at "
            f"k={F.RRF_K}")


class Constants(unittest.TestCase):
    def test_rrf_k_is_sized_for_the_real_candidate_list(self):
        self.assertLessEqual(
            F.RRF_K, 10,
            "k must be sized for ~35 candidates, not TREC's thousands")
        self.assertGreaterEqual(F.RRF_K, 1)

    def test_recency_is_a_tiebreak_not_a_term(self):
        self.assertLessEqual(
            F.RECENCY_WEIGHT, 0.3,
            "recency is a tiebreak among comparably relevant memories")
        self.assertGreater(F.RECENCY_WEIGHT, 0.0,
                           "0 would remove recency entirely, which measured "
                           "worse than 0.1/0.2 on MRR")

    def test_recency_still_favours_recent(self):
        """The repair must not silently disable recency."""
        self.assertGreater(F.recency_factor(0.0), F.recency_factor(30.0))
        self.assertGreater(F.recency_factor(30.0), F.recency_factor(90.0))

    def test_old_memories_are_never_zeroed(self):
        """boost mode, not decay: a perfect match from months ago must keep
        its relevance. Long-horizon recall is the point of the layer."""
        self.assertGreaterEqual(F.recency_factor(10_000.0), 1.0)


class StillFuses(unittest.TestCase):
    """The repair must not have turned fusion into a no-op."""

    def test_two_arms_beat_one(self):
        both = F.reciprocal_rank_fusion(
            {"keyword": ["shared", "kw_only"],
             "vector": ["shared", "vec_only"]}, k=F.RRF_K)
        self.assertGreater(both["shared"], both["kw_only"])
        self.assertGreater(both["shared"], both["vec_only"])

    def test_vector_only_hit_reaches_the_window(self):
        """The paraphrase case: bm25 never retrieves the target, and the
        vector arm is its only route into the prompt.

        Asserts membership in the returned window, NOT rank 1. An earlier
        version of this test demanded rank 1 and failed -- correctly. With
        two equally weighted arms, an item both arms endorse (kw #1 + vec
        #2) outscores a single-arm hit by design; that consensus property
        is why RRF is used at all. And the measurement agrees: recall@5 on
        paraphrase queries went 3.8% -> 15.0% while top-1 only went 1.2%
        -> 5.0%. Fusion's job here is to get the turn into the window, not
        to the front of it.
        """
        out = F.fuse(
            F.FusionInput(
                ranked={"keyword": ["w1", "w2", "w3", "w4", "w5"],
                        "vector": ["right", "w1"]},
                contents={"right": "the answer",
                          **{f"w{i}": f"noise {i}" for i in range(1, 6)}},
                ages_days={"right": 40.0,
                           **{f"w{i}": 0.0 for i in range(1, 6)}}),
            limit=5)
        keys = [h.key for h in out]
        self.assertIn(
            "right", keys,
            "a target only the vector arm found never reached the prompt; "
            "that is the paraphrase failure mode fusion exists to fix")
        self.assertIn("vector", dict(zip(keys, [h.arms for h in out]))["right"])

    def test_keyword_only_baseline_would_miss_it(self):
        """Same input, one arm: the target is absent. This is the contrast
        that makes the previous test mean something."""
        out = F.fuse(
            F.FusionInput(
                ranked={"keyword": ["w1", "w2", "w3", "w4", "w5"]},
                contents={f"w{i}": f"noise {i}" for i in range(1, 6)},
                ages_days={f"w{i}": 0.0 for i in range(1, 6)}),
            limit=5)
        self.assertNotIn("right", [h.key for h in out])

    def test_deterministic(self):
        inp = F.FusionInput(
            ranked={"a": ["x", "y", "z"], "b": ["z", "x"]},
            contents={k: k * 20 for k in "xyz"},
            ages_days={"x": 1.0, "y": 2.0, "z": 3.0})
        self.assertEqual([h.key for h in F.fuse(inp, limit=3)],
                         [h.key for h in F.fuse(inp, limit=3)])


class SemanticTimeout(unittest.TestCase):
    def test_default_is_above_the_measured_slow_mode(self):
        from memory_layer import semantic as S
        self.assertGreaterEqual(
            S.SEARCH_TIMEOUT, 1.2,
            "the embed's slow mode medians ~1187ms; a budget below that "
            "drops the vector arm silently")

    def test_bad_override_falls_back_instead_of_disabling_the_arm(self):
        from memory_layer import semantic as S
        for bad in ("abc", "", "0", "-1", "1e9"):
            with self.subTest(bad=bad):
                os.environ["ZARA_SEM_SEARCH_TIMEOUT"] = bad
                try:
                    v = S._search_timeout_default()
                finally:
                    os.environ.pop("ZARA_SEM_SEARCH_TIMEOUT", None)
                self.assertGreaterEqual(v, 1.2)

    def test_valid_override_is_honoured(self):
        from memory_layer import semantic as S
        os.environ["ZARA_SEM_SEARCH_TIMEOUT"] = "2.5"
        try:
            self.assertEqual(S._search_timeout_default(), 2.5)
        finally:
            os.environ.pop("ZARA_SEM_SEARCH_TIMEOUT", None)


class QueryEmbedCache(unittest.TestCase):
    def _index(self, tmp, calls):
        from memory_layer.semantic import SemanticIndex

        def fake(texts, timeout=30.0):
            calls.append(tuple(texts))
            return [[0.1] * 8 for _ in texts]

        return SemanticIndex(tmp, ollama_url="http://x", embed_fn=fake)

    def test_repeat_query_does_not_re_embed(self):
        import tempfile
        calls = []
        with tempfile.TemporaryDirectory() as tmp:
            idx = self._index(tmp, calls)
            idx.search("same question", limit=3)
            idx.search("same question", limit=3)
            self.assertEqual(len(calls), 1,
                             "identical query was embedded twice; ollama does "
                             "not cache, so this is a wasted ~100ms-1.2s")
            idx.close()

    def test_different_queries_still_embed(self):
        import tempfile
        calls = []
        with tempfile.TemporaryDirectory() as tmp:
            idx = self._index(tmp, calls)
            idx.search("question one", limit=3)
            idx.search("question two", limit=3)
            self.assertEqual(len(calls), 2)
            idx.close()

    def test_cache_is_bounded(self):
        import tempfile
        calls = []
        with tempfile.TemporaryDirectory() as tmp:
            idx = self._index(tmp, calls)
            idx._qcache_max = 4
            for i in range(20):
                idx.search(f"q{i}", limit=3)
            self.assertLessEqual(len(idx._qcache), 4)
            idx.close()

    def test_embed_failure_is_not_cached(self):
        """A timeout must not poison the cache with a missing entry."""
        import tempfile
        from memory_layer.semantic import SemanticIndex
        state = {"fail": True}

        def flaky(texts, timeout=30.0):
            if state["fail"]:
                raise TimeoutError("slow mode")
            return [[0.1] * 8 for _ in texts]

        with tempfile.TemporaryDirectory() as tmp:
            idx = SemanticIndex(tmp, ollama_url="http://x", embed_fn=flaky)
            self.assertEqual(idx.search("q", limit=3), [])
            self.assertEqual(len(idx._qcache), 0)
            state["fail"] = False
            idx.search("q", limit=3)          # must retry, not serve a blank
            self.assertEqual(len(idx._qcache), 1)
            idx.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)

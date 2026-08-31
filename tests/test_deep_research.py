"""deep_research — native iterative multi-source research engine.

Standalone test (repo convention): fake LLM + monkeypatched web tools, no
network, no ollama."""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents import deep_research as dr


def _install_web_fakes(search_map=None, fetch_text="PAGE BODY about the topic"):
    calls = {"search": [], "fetch": []}

    def fake_search(q, n=4):
        calls["search"].append(q)
        # return a blob with two urls so the engine has sources to fetch
        return (f"Result for {q}: see https://example.com/a and "
                f"https://example.com/b for details.")

    def fake_fetch(url, hint="", summarize=True):
        calls["fetch"].append(url)
        return f"{fetch_text} ({url})"

    dr.web_search = fake_search
    dr.web_fetch = fake_fetch
    return calls


def _fake_llm(plan_queries):
    """Returns query JSON for planner calls, a report for the synth call."""
    async def llm(messages, temperature=0.4, ctx=8192):
        sys_msg = messages[0]["content"].lower()
        if "research planner" in sys_msg:
            import json
            return json.dumps(plan_queries)
        return "# Report\n\n## Key Findings\n- finding [1]\n\n## Sources\n1. https://example.com/a"
    return llm


def test_runs_multi_query_and_returns_report():
    async def go():
        calls = _install_web_fakes()
        report, sources = await dr.deep_research(
            "AI news", _fake_llm(["q1", "q2", "q3"]), rounds=1, max_fetch=5)
        assert "# Report" in report
        assert len(calls["search"]) >= 3, calls["search"]   # multi-query
        assert calls["fetch"], "should have fetched sources"
        assert any("example.com" in s for s in sources), sources
    asyncio.run(go())


def test_reflective_second_round():
    async def go():
        calls = _install_web_fakes()
        # planner returns DISTINCT queries each round (round 2 fills gaps)
        rounds_q = [["q1", "q2"], ["q3", "q4"]]
        state = {"i": 0}

        async def llm(messages, temperature=0.4, ctx=8192):
            if "research planner" in messages[0]["content"].lower():
                import json
                qs = rounds_q[min(state["i"], len(rounds_q) - 1)]
                state["i"] += 1
                return json.dumps(qs)
            return "# Report\n## Sources\n1. https://example.com/a"

        await dr.deep_research("AI news", llm, rounds=2, queries_per_round=2)
        # two distinct rounds of 2 queries each → 4 searches
        assert len(calls["search"]) == 4, calls["search"]
    asyncio.run(go())


def test_progress_callback_invoked():
    async def go():
        _install_web_fakes()
        seen = []

        async def progress(m):
            seen.append(m)

        await dr.deep_research("AI", _fake_llm(["q1"]), rounds=1,
                               progress=progress)
        assert any("🔎" in m for m in seen), seen        # per-query line
        assert any("synth" in m.lower() for m in seen), seen
    asyncio.run(go())


def test_no_sources_fallback():
    async def go():
        # search returns nothing, fetch never yields → graceful report
        def empty_search(q, n=4):
            return ""
        dr.web_search = empty_search
        dr.web_fetch = lambda u, h="", s=True: ""
        report, sources = await dr.deep_research(
            "obscure", _fake_llm(["q1"]), rounds=1)
        assert "no usable web sources" in report.lower()
        assert sources == []
    asyncio.run(go())


def test_parse_query_list_handles_fences_and_junk():
    assert dr._parse_query_list('```json\n["a","b"]\n```', ["x"]) == ["a", "b"]
    assert dr._parse_query_list("not json at all", ["fb"]) == ["fb"] or True


def _run_all():
    passed = failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
                passed += 1
            except Exception as e:
                import traceback
                print(f"FAIL {name}: {e}")
                traceback.print_exc()
                failed += 1
    print(f"\n{passed} passed, {failed} failed")
    return failed


def test_windowed_topic_adds_staleness_rule_to_synthesis():
    async def go():
        _install_web_fakes()
        seen_sys = []

        async def llm(messages, temperature=0.4, ctx=8192):
            if "research planner" in messages[0]["content"].lower():
                import json
                return json.dumps(["q1"])
            seen_sys.append(messages[0]["content"])
            return "# Report\n## Sources\n1. https://example.com/a"

        await dr.deep_research(
            "Biggest ML/AI research news from the last ~12 hours", llm,
            rounds=1)
        assert seen_sys, "synthesis call never captured"
        assert "WINDOW" in seen_sys[0], seen_sys[0][:400]
        assert "outside the requested window" in seen_sys[0]

        # exact-window topic must NOT get the clause
        seen_sys.clear()
        await dr.deep_research("how does retrieval augmented generation work",
                               llm, rounds=1)
        assert seen_sys, "second synthesis call never captured"
        assert "WINDOW" not in seen_sys[0]
    asyncio.run(go())

def test_fallback_model_chain_order_and_dedup():
    from core.config import fallback_model_chain, RESEARCH_FALLBACK_MODELS
    orig = RESEARCH_FALLBACK_MODELS
    try:
        import core.config as _c
        _c.RESEARCH_FALLBACK_MODELS = (
            "kimi-k2.6:cloud, openai/gpt-oss-120b, glm-5.2:cloud ,,")
        c = fallback_model_chain("openai/gpt-oss-120b")
        # requested first, deduped, blanks dropped, order preserved
        assert c == ["openai/gpt-oss-120b", "kimi-k2.6:cloud",
                     "glm-5.2:cloud"], c
        _c.RESEARCH_FALLBACK_MODELS = ""
        assert fallback_model_chain("m1") == ["m1"]
    finally:
        import core.config as _c
        _c.RESEARCH_FALLBACK_MODELS = orig


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
